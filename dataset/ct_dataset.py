# -*- coding: utf-8 -*-
"""
CT 슬라이스 데이터셋
환자별 폴더 구조를 읽어 (슬라이스 시퀀스, 레이블) 쌍을 반환

[HU 윈도잉 3채널 전략 - 2cm 미만 병변 탐지 핵심]
CT 원시값을 Hounsfield Unit(HU)으로 변환 후, 3가지 윈도우를 채널로 구성:
  채널 0 - Soft Tissue (center=40, width=400): 복부 연부 조직 전반
  채널 1 - Pancreas   (center=40, width=300): 췌장 특화, 소병변 대비 강조
  채널 2 - Wide/Vessel(center=60, width=600): 혈관·주변 구조 파악

→ 3채널 입력으로 ImageNet 사전학습 가중치를 그대로 활용 가능

디렉토리 구조:
    data/
    ├── Normal/
    │   └── patient_001/
    │       ├── slice_001.dcm (또는 .png/.jpg)
    │       └── ...
    ├── Benign/
    └── Malignant/
"""

from pathlib import Path
from typing import Optional, Callable, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image

try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False

# 췌장 CT 전용 윈도우 프리셋 (center_HU, width_HU)
WINDOW_PRESETS: dict = {
    'soft_tissue': (40,  400),  # 복부 연부 조직
    'pancreas':    (40,  300),  # 췌장 특화 — 2cm 미만 병변 대비 최적
    'vessel':      (60,  600),  # 혈관 및 주변 구조
}


# ── HU 변환 및 윈도잉 유틸 ──────────────────────────────────

def dicom_to_hu(pixel_array: np.ndarray, slope: float = 1.0, intercept: float = -1024.0) -> np.ndarray:
    """DICOM 픽셀값 → Hounsfield Unit 변환"""
    return pixel_array.astype(np.float32) * slope + intercept


def apply_windowing(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """HU 배열에 윈도잉 적용 후 [0, 1] 정규화"""
    lo = center - width / 2.0
    hi = center + width / 2.0
    return (np.clip(hu, lo, hi) - lo) / (hi - lo)


def multi_window(hu: np.ndarray) -> np.ndarray:
    """
    3가지 윈도우를 채널로 스택하여 (3, H, W) 배열 반환
    ResNet18 ImageNet 사전학습 가중치와 호환되는 3채널 입력 생성
    """
    channels = [apply_windowing(hu, c, w) for c, w in WINDOW_PRESETS.values()]
    return np.stack(channels, axis=0).astype(np.float32)  # (3, H, W)


# ── 데이터셋 ────────────────────────────────────────────────

class CTSliceDataset(Dataset):
    """환자별 CT 슬라이스 시퀀스 데이터셋 (HU 윈도잉 3채널 지원)"""

    LABEL_MAP = {'Normal': 0, 'Benign': 1, 'Malignant': 2}

    def __init__(
        self,
        data_dir: str,
        num_slices: int = 32,
        image_size: Tuple[int, int] = (224, 224),
        use_hu_windowing: bool = True,   # DICOM HU 윈도잉 사용 여부
        transform: Optional[Callable] = None,
    ):
        self.data_dir        = Path(data_dir)
        self.num_slices      = num_slices
        self.image_size      = image_size
        self.use_hu_windowing = use_hu_windowing
        self.transform       = transform
        self.samples         = self._scan_samples()

    def _scan_samples(self) -> list:
        samples = []
        for cls_name, label in self.LABEL_MAP.items():
            cls_dir = self.data_dir / cls_name
            if not cls_dir.exists():
                continue
            for patient_dir in sorted(cls_dir.iterdir()):
                if patient_dir.is_dir():
                    samples.append((patient_dir, label))
        return samples

    def _load_slice_dicom(self, path: Path) -> np.ndarray:
        """DICOM 파일 → HU 배열 반환"""
        if not DICOM_AVAILABLE:
            raise ImportError('pip install pydicom')
        ds  = pydicom.dcmread(str(path))
        raw = ds.pixel_array.astype(np.float32)
        if self.use_hu_windowing:
            slope     = float(getattr(ds, 'RescaleSlope',     1.0))
            intercept = float(getattr(ds, 'RescaleIntercept', -1024.0))
            return dicom_to_hu(raw, slope, intercept)
        return raw

    def _load_slices(self, patient_dir: Path) -> list:
        """환자 폴더에서 슬라이스 로드 (DICOM → HU / PNG·JPG → float)"""
        dcm_files = sorted(patient_dir.glob('*.dcm'))
        if dcm_files:
            return [self._load_slice_dicom(f) for f in dcm_files]

        img_files = sorted(patient_dir.glob('*.png')) + sorted(patient_dir.glob('*.jpg'))
        return [np.array(Image.open(f).convert('L'), dtype=np.float32) for f in img_files]

    def _adjust_slice_count(self, slices: list) -> list:
        """슬라이스 수를 num_slices로 균등 조정"""
        n = len(slices)
        if n == self.num_slices:
            return slices
        if n > self.num_slices:
            idx = np.linspace(0, n - 1, self.num_slices, dtype=int)
            return [slices[i] for i in idx]
        return (slices * ((self.num_slices // n) + 1))[:self.num_slices]

    def _to_tensor_slice(self, img: np.ndarray) -> np.ndarray:
        """
        단일 슬라이스 → (3, H, W) float32
        - DICOM(HU값): 3채널 다중 윈도잉 적용
        - 일반 이미지: 정규화 후 3채널로 복제
        """
        # 리사이즈
        is_hu = img.min() < -1.0  # HU값은 보통 음수 포함
        if is_hu and self.use_hu_windowing:
            arr_3ch = multi_window(img)  # (3, H_orig, W_orig)
            # 채널별 리사이즈
            resized = []
            for c in range(3):
                ch = Image.fromarray((arr_3ch[c] * 255).astype(np.uint8))
                ch = ch.resize(self.image_size, Image.BILINEAR)
                resized.append(np.array(ch, dtype=np.float32) / 255.0)
            return np.stack(resized, axis=0)  # (3, H, W)
        else:
            # 일반 이미지: 정규화 후 3채널 복제
            pil = Image.fromarray(
                img.astype(np.uint8) if img.max() > 1.0 else (img * 255).astype(np.uint8)
            )
            pil = pil.resize(self.image_size, Image.BILINEAR)
            arr = np.array(pil, dtype=np.float32)
            rng = arr.max() - arr.min()
            arr = (arr - arr.min()) / rng if rng > 0 else arr
            return np.stack([arr, arr, arr], axis=0)  # (3, H, W)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        patient_dir, label = self.samples[idx]

        slices = self._adjust_slice_count(self._load_slices(patient_dir))

        # (num_slices, 3, H, W) 텐서
        volume = np.stack([self._to_tensor_slice(s) for s in slices], axis=0)
        tensor = torch.from_numpy(volume).float()

        if self.transform:
            tensor = self.transform(tensor)

        return tensor, label

    def get_class_weights(self) -> torch.Tensor:
        """클래스 불균형 보정 가중치"""
        labels = [lbl for _, lbl in self.samples]
        counts = np.bincount(labels, minlength=3).astype(float)
        return torch.tensor(1.0 / (counts + 1e-6), dtype=torch.float32)


def build_dataloader(
    data_dir: str,
    batch_size: int = 4,
    num_slices: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    use_hu_windowing: bool = True,
    shuffle: bool = True,
    balance: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    """데이터로더 생성 (클래스 불균형 보정 + HU 윈도잉 옵션)"""
    dataset = CTSliceDataset(
        data_dir, num_slices=num_slices,
        image_size=image_size, use_hu_windowing=use_hu_windowing,
    )
    sampler = None
    if balance and shuffle:
        labels = [lbl for _, lbl in dataset.samples]
        w = dataset.get_class_weights()
        sampler = WeightedRandomSampler(
            [w[lbl].item() for lbl in labels],
            num_samples=len(labels), replacement=True,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    # HU 윈도잉 함수 단독 테스트
    dummy_hu = np.random.uniform(-200, 300, (512, 512)).astype(np.float32)
    result   = multi_window(dummy_hu)
    print(f'다중 윈도우 출력 shape: {result.shape}')   # → (3, 512, 512)
    print(f'값 범위: [{result.min():.3f}, {result.max():.3f}]')

    # 윈도우 프리셋 확인
    print('\n[윈도우 프리셋]')
    for name, (c, w) in WINDOW_PRESETS.items():
        print(f'  {name:<12}: center={c:>4} HU, width={w:>4} HU  →  [{c - w/2:.0f} ~ {c + w/2:.0f} HU]')
