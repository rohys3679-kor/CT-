"""
췌장암 조기 판별 전체 파이프라인

데이터 흐름:
  CT 입력 → [1단계] Cascade U-Net 분할 (췌장 → 종양)
           → [2단계] 3D 크기 계산 + T-Staging + 조기 판정
           → [3단계] CNN+LSTM+SliceAttention 분류 + MC Dropout 불확실성
           → PredictionResult 구조체 반환
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

# 패키지 경로 설정 (직접 실행 시)
sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.unet import CascadeSegmentor, build_segmentor
from models.cnn_lstm_model import CNNLSTMClassifier, build_model
from utils.tumor_metrics import (
    compute_max_diameter_3d,
    compute_volume_cm3,
    get_t_stage,
    is_early_suspicious,
    get_tumor_bbox_3d,
    build_clinical_report,
)


@dataclass
class PredictionResult:
    """파이프라인 최종 출력 구조체"""
    pancreas_mask: np.ndarray          # (N, H, W) 이진 마스크
    tumor_mask: np.ndarray             # (N, H, W) 이진 마스크
    has_tumor: bool
    tumor_diameter_cm: float
    tumor_volume_cm3: float
    t_stage: str                       # T1 / T2 / T3 / T4 / '-'
    early_suspicious: bool
    classification: str                # Normal / Benign / Malignant
    confidence: float
    uncertainty: float
    class_probabilities: dict = field(default_factory=dict)
    tumor_bbox: Optional[Tuple] = None  # (z_min,z_max,y_min,y_max,x_min,x_max)
    slice_attention: Optional[np.ndarray] = None  # (N,) 슬라이스별 어텐션 가중치

    def report(self) -> str:
        return build_clinical_report(
            self.has_tumor, self.tumor_diameter_cm, self.tumor_volume_cm3,
            self.t_stage, self.early_suspicious, self.classification,
            self.confidence, self.uncertainty, self.class_probabilities,
        )


class PancreasCancerPipeline:
    """
    췌장암 조기 판별 전체 파이프라인

    사용 예:
        pipeline = PancreasCancerPipeline(seg_ckpt='seg_best.pth', cls_ckpt='cls_best.pth')
        result = pipeline.predict(volume, voxel_spacing=(3.0, 0.8, 0.8))
        print(result.report())
    """

    CLASS_NAMES = ['Normal', 'Benign', 'Malignant']

    def __init__(
        self,
        seg_ckpt: Optional[str] = None,
        cls_ckpt: Optional[str] = None,
        device: Optional[str] = None,
        seg_threshold: float = 0.5,
        mc_samples: int = 20,
        num_slices: int = 32,
        image_size: Tuple[int, int] = (224, 224),
    ):
        self.device       = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.seg_threshold = seg_threshold
        self.mc_samples   = mc_samples
        self.num_slices   = num_slices
        self.image_size   = image_size

        self.seg_model = self._load_seg(seg_ckpt)
        self.cls_model = self._load_cls(cls_ckpt)

    # ── 모델 로드 ──────────────────────────────────────────────

    def _load_seg(self, ckpt_path: Optional[str]) -> CascadeSegmentor:
        model = build_segmentor().to(self.device)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=self.device)
            model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        return model

    def _load_cls(self, ckpt_path: Optional[str]) -> CNNLSTMClassifier:
        model = build_model().to(self.device)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=self.device)
            model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        return model

    # ── 전처리 유틸 ───────────────────────────────────────────

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """단일 슬라이스 리사이즈 + [0,1] 정규화"""
        from PIL import Image
        arr = np.clip(img, img.min(), img.max()).astype(np.float32)
        pil = Image.fromarray(
            (arr * 255 / arr.max()).astype(np.uint8) if arr.max() > 1 else (arr * 255).astype(np.uint8)
        )
        pil = pil.resize(self.image_size, Image.BILINEAR)
        out = np.array(pil, dtype=np.float32)
        rng = out.max() - out.min()
        return (out - out.min()) / rng if rng > 0 else out

    def _adjust_slices(self, slices: list) -> list:
        """슬라이스 수를 num_slices로 균등 조정"""
        n = len(slices)
        if n == self.num_slices:
            return slices
        if n > self.num_slices:
            idx = np.linspace(0, n - 1, self.num_slices, dtype=int)
            return [slices[i] for i in idx]
        return (slices * ((self.num_slices // n) + 1))[:self.num_slices]

    # ── 1단계: 분할 ───────────────────────────────────────────

    @torch.no_grad()
    def _segment(self, slices: list) -> Tuple[np.ndarray, np.ndarray]:
        """슬라이스별 췌장/종양 Cascade 분할"""
        pan_masks, tum_masks = [], []
        for img in slices:
            t = torch.from_numpy(img[np.newaxis, np.newaxis]).float().to(self.device)
            pan_logit, tum_logit = self.seg_model(t, threshold=self.seg_threshold)
            pan_masks.append((torch.sigmoid(pan_logit) > self.seg_threshold).squeeze().cpu().numpy())
            tum_masks.append((torch.sigmoid(tum_logit) > self.seg_threshold).squeeze().cpu().numpy())
        return np.stack(pan_masks), np.stack(tum_masks)

    # ── 3단계: 분류 + 불확실성 ───────────────────────────────

    def _classify(self, slices: list) -> Tuple[str, float, float, dict, np.ndarray]:
        """MC Dropout 기반 분류 및 불확실성 추정, 슬라이스 어텐션 가중치 반환"""
        volume = np.stack([s[np.newaxis] for s in slices], axis=0)           # (S, 1, H, W)
        tensor = torch.from_numpy(volume[np.newaxis]).float().to(self.device)  # (1, S, 1, H, W)

        # 어텐션 가중치는 eval 모드에서 단독으로 수집
        with torch.no_grad():
            _, attn_w = self.cls_model.forward_with_attention(tensor)
        attn_weights = attn_w.squeeze(0).cpu().numpy()  # (S,)

        # MC Dropout 불확실성 추정
        mean_p, uncertainty, _ = self.cls_model.predict_with_uncertainty(tensor, n_samples=self.mc_samples)
        mean_p = mean_p[0].cpu().numpy()               # (3,)
        unc    = uncertainty[0].item()

        pred_idx = int(mean_p.argmax())
        cls_probs = {cls: float(p) for cls, p in zip(self.CLASS_NAMES, mean_p)}

        return self.CLASS_NAMES[pred_idx], float(mean_p[pred_idx]), unc, cls_probs, attn_weights

    # ── 메인 예측 ─────────────────────────────────────────────

    def predict(
        self,
        volume: np.ndarray,
        voxel_spacing: Tuple[float, float, float] = (3.0, 0.8, 0.8),
    ) -> PredictionResult:
        """
        volume       : (N, H, W) 그레이스케일 CT 볼륨
        voxel_spacing: (z_mm, y_mm, x_mm) — DICOM 메타데이터에서 추출
        """
        # 전처리
        raw = [volume[i] for i in range(len(volume))]
        slices = [self._preprocess(s) for s in self._adjust_slices(raw)]

        # 1단계: 분할
        pan_mask, tum_mask = self._segment(slices)

        # 2단계: 크기 계산 및 T-staging
        has_tumor = bool(tum_mask.any())
        if has_tumor:
            diameter   = compute_max_diameter_3d(tum_mask, voxel_spacing)
            vol_cm3    = compute_volume_cm3(tum_mask, voxel_spacing)
            t_stage    = get_t_stage(diameter)
            early      = is_early_suspicious(diameter)
            bbox       = get_tumor_bbox_3d(tum_mask)
        else:
            diameter, vol_cm3, t_stage, early, bbox = 0.0, 0.0, '-', False, None

        # 3단계: 분류 + 불확실성 + 어텐션 가중치
        cls_name, confidence, uncertainty, cls_probs, attn_w = self._classify(slices)

        return PredictionResult(
            pancreas_mask      = pan_mask,
            tumor_mask         = tum_mask,
            has_tumor          = has_tumor,
            tumor_diameter_cm  = diameter,
            tumor_volume_cm3   = vol_cm3,
            t_stage            = t_stage,
            early_suspicious   = early,
            classification     = cls_name,
            confidence         = confidence,
            uncertainty        = uncertainty,
            class_probabilities= cls_probs,
            tumor_bbox         = bbox,
            slice_attention    = attn_w,
        )
