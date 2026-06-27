# -*- coding: utf-8 -*-
"""
PanTS 데이터셋
- NIfTI 직접 로딩 모드 (느림, 캐시 없을 때)
- NumPy 캐시 로딩 모드 (빠름, preprocess_pants.py 실행 후)

레이블: tumor? 컬럼 (0=Normal, 1=Tumor)
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image

# 상위 패키지에서 HU 윈도잉 함수 재사용
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from dataset.ct_dataset import multi_window


class PanTSDataset(Dataset):
    """
    PanTS NIfTI CT 데이터셋

    레이블: 0 = Normal (종양 없음), 1 = Tumor (종양 있음)
    입력 텐서: (num_slices, 3, H, W) — HU 다중 윈도우 3채널
    """

    CLASS_NAMES = ['Normal', 'Tumor']

    def __init__(
        self,
        data_dir: str,
        metadata_path: str,
        split: str = 'train',
        num_slices: int = 32,
        image_size: Tuple[int, int] = (224, 224),
        cache_dir: Optional[str] = None,
        max_patients: Optional[int] = None,
        augment: bool = False,   # 학습 시 True로 설정
    ):
        self.split      = split
        self.num_slices = num_slices
        self.image_size = image_size
        self.cache_dir  = Path(cache_dir) if cache_dir else None
        self.augmentor  = None
        if augment:
            from utils.augmentation import CTVolumeAugment
            self.augmentor = CTVolumeAugment()

        suffix = 'Tr' if split == 'train' else 'Te'
        self.image_dir = Path(data_dir) / f'Image{suffix}'

        self.meta   = self._load_metadata(metadata_path)
        self.samples = self._scan_samples(max_patients)

        mode = '캐시(고속)' if self._has_cache() else 'NIfTI(일반)'
        aug  = '증강 ON' if augment else '증강 OFF'
        print(f'[PanTSDataset:{split}] {len(self.samples)}명 | 모드: {mode} | {aug}')

    # ── 메타데이터 로드 ──────────────────────────────────────

    def _load_metadata(self, metadata_path: str) -> dict:
        import openpyxl
        wb = openpyxl.load_workbook(metadata_path, read_only=True)
        ws = wb.active
        headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
        meta = {}
        for row in ws.iter_rows(min_row=2, values_only=True):
            d = dict(zip(headers, row))
            pid = d.get('PanTS ID')
            if pid:
                meta[pid] = d
        wb.close()
        return meta

    def _scan_samples(self, max_patients: Optional[int]) -> list:
        samples = []
        dirs = sorted(self.image_dir.iterdir())
        if max_patients:
            dirs = dirs[:max_patients]

        for patient_dir in dirs:
            if not patient_dir.is_dir():
                continue
            pid = patient_dir.name
            info = self.meta.get(pid)
            if info is None:
                continue
            tumor = info.get('tumor?')
            if tumor is None:
                continue
            label   = 0 if int(tumor) == 0 else 1
            nii_path = patient_dir / 'ct.nii.gz'
            if nii_path.exists():
                samples.append((nii_path, label))

        return samples

    # ── NIfTI 로드 ───────────────────────────────────────────

    def _load_volume(self, nii_path: Path) -> Tuple[np.ndarray, tuple]:
        """ct.nii.gz → (H, W, Z) float32 array + voxel spacing"""
        import nibabel as nib
        img     = nib.load(str(nii_path))
        volume  = img.get_fdata(dtype=np.float32)   # (X, Y, Z)
        spacing = img.header.get_zooms()[:3]         # (x_mm, y_mm, z_mm)
        return volume, spacing

    # ── 슬라이스 샘플링 ─────────────────────────────────────

    def _sample_slices(self, volume: np.ndarray) -> list:
        """Z축 기준 균등 간격 샘플링 → num_slices장"""
        z = volume.shape[2]
        idx = np.linspace(0, z - 1, self.num_slices, dtype=int)
        return [volume[:, :, i] for i in idx]

    # ── HU 전처리 ────────────────────────────────────────────

    def _preprocess(self, slice_2d: np.ndarray) -> np.ndarray:
        """단일 슬라이스 → HU 윈도잉 3채널 (3, H, W) [0,1] 정규화"""
        arr_3ch = multi_window(slice_2d)  # (3, orig_H, orig_W)
        result  = []
        for c in range(3):
            ch = Image.fromarray((arr_3ch[c] * 255).astype(np.uint8))
            ch = ch.resize(self.image_size, Image.BILINEAR)
            result.append(np.array(ch, dtype=np.float32) / 255.0)
        return np.stack(result, axis=0)  # (3, H, W)

    # ── Dataset 인터페이스 ───────────────────────────────────

    def _has_cache(self) -> bool:
        if not self.cache_dir:
            return False
        if not self.samples:
            return False
        pid = self.samples[0][0].parent.name
        return (self.cache_dir / f'{pid}.npy').exists()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        nii_path, label = self.samples[idx]
        pid = nii_path.parent.name

        # 캐시 모드: .npy 직접 로딩 (10배 빠름)
        if self.cache_dir:
            cache_path = self.cache_dir / f'{pid}.npy'
            if cache_path.exists():
                arr = np.load(str(cache_path), mmap_mode='r').astype(np.float32) / 255.0
                tensor = torch.from_numpy(arr).float()
                if self.augmentor is not None:
                    tensor = self.augmentor(tensor)
                return tensor, label

        # 폴백: NIfTI 직접 로딩
        volume, _ = self._load_volume(nii_path)
        slices    = self._sample_slices(volume)
        processed = np.stack([self._preprocess(s) for s in slices], axis=0)
        tensor    = torch.from_numpy(processed).float()
        if self.augmentor is not None:
            tensor = self.augmentor(tensor)
        return tensor, label

    def get_class_weights(self) -> torch.Tensor:
        """클래스 불균형 보정 가중치 (Normal 8824 : Tumor 1077 비율 조정)"""
        labels = [lbl for _, lbl in self.samples]
        counts = np.bincount(labels, minlength=2).astype(float)
        return torch.tensor(1.0 / (counts + 1e-6), dtype=torch.float32)


def build_pants_dataloader(
    data_dir: str,
    metadata_path: str,
    split: str = 'train',
    batch_size: int = 2,
    num_slices: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    max_patients: Optional[int] = None,
    balance: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """PanTS 데이터로더 생성 (클래스 불균형 보정 포함)"""
    dataset = PanTSDataset(
        data_dir, metadata_path,
        split=split, num_slices=num_slices,
        image_size=image_size, max_patients=max_patients,
    )

    sampler = None
    shuffle = True
    if balance and split == 'train':
        labels = [lbl for _, lbl in dataset.samples]
        w = dataset.get_class_weights()
        sampler = WeightedRandomSampler(
            [w[lbl].item() for lbl in labels],
            num_samples=len(labels), replacement=True,
        )
        shuffle = False

    print(f'[{split}] 총 {len(dataset)}명 | '
          f'Normal: {sum(1 for _,l in dataset.samples if l==0)} | '
          f'Tumor: {sum(1 for _,l in dataset.samples if l==1)}')

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
