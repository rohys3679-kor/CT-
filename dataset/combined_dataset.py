# -*- coding: utf-8 -*-
"""
PanTS + MSD Task07 통합 데이터셋

train_ready.csv (PanTS) + tumor_size_audit_msd.csv (MSD) 를 하나로 합쳐
(tensor, label, diameter_mm) 3-튜플을 반환한다.

클래스: 0 = Normal, 1 = Tumor
diameter_mm: Normal이면 0.0, Tumor이면 실측 직경(mm)

사용법:
    from dataset.combined_dataset import CombinedPancreasDataset, AugmentedSubset
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.augmentation import CTVolumeAugment


class CombinedPancreasDataset(Dataset):
    """
    PanTS + MSD Task07 통합 데이터셋

    samples: [(cache_path, label, diameter_mm, is_small), ...]
    __getitem__: (tensor, label, diameter_mm) 반환
    """

    CLASS_NAMES = ['Normal', 'Tumor']

    def __init__(
        self,
        pants_csv: str,
        msd_csv: str,
        msd_cache_dir: str,
        augment: bool = False,
    ):
        pants_df = pd.read_csv(pants_csv)
        msd_df   = pd.read_csv(msd_csv)

        # PanTS: train_ready.csv — cache_path 컬럼 이미 존재
        pants_rows = pd.DataFrame({
            'cache_path':  pants_df['cache_path'],
            'label':       pants_df['label_tumor'].astype(int),
            'diameter_mm': pants_df['diameter_mm'].fillna(0.0),
            'is_small':    pants_df['is_small'].fillna(False).astype(bool),
        })

        # MSD: status==OK인 케이스만, cache_path 생성
        msd_ok = msd_df[msd_df['status'] == 'OK'].copy()
        msd_cache = Path(msd_cache_dir)
        msd_ok['cache_path'] = msd_ok['case_id'].apply(
            lambda x: str(msd_cache / f'{x}.npy')
        )
        msd_ok = msd_ok[msd_ok['cache_path'].apply(lambda p: Path(p).exists())]
        msd_rows = pd.DataFrame({
            'cache_path':  msd_ok['cache_path'],
            'label':       msd_ok['label'].astype(int),
            'diameter_mm': msd_ok['diameter_mm'].fillna(0.0),
            'is_small':    msd_ok['is_small'].fillna(False).astype(bool),
        })

        combined = pd.concat([pants_rows, msd_rows], ignore_index=True)

        self._cache_paths: list[str]  = combined['cache_path'].tolist()
        self._labels:      list[int]  = combined['label'].tolist()
        self._diameters:   list[float] = combined['diameter_mm'].tolist()
        self._is_small:    list[bool] = combined['is_small'].tolist()
        self.augmentor = CTVolumeAugment() if augment else None

        n_normal = self._labels.count(0)
        n_tumor  = self._labels.count(1)
        n_small  = sum(self._is_small)
        n_pants  = len(pants_rows)
        n_msd    = len(msd_rows)
        print(f'[CombinedPancreasDataset] 총 {len(self._labels)}명 | 증강: {"ON" if augment else "OFF"}')
        print(f'  PanTS {n_pants}명 + MSD {n_msd}명')
        print(f'  Normal {n_normal} / Tumor {n_tumor} (≤2cm {n_small}개) | 비율 {n_normal/max(n_tumor,1):.1f}:1')

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float]:
        arr = np.load(self._cache_paths[idx], mmap_mode='r').astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).float()
        if self.augmentor is not None:
            tensor = self.augmentor(tensor)
        return tensor, self._labels[idx], self._diameters[idx]

    @property
    def labels(self) -> list[int]:
        return self._labels

    @property
    def is_small(self) -> list[bool]:
        return self._is_small


class AugmentedSubset(Dataset):
    """
    train/val split 후 학습셋에만 증강을 붙이는 래퍼

    Subset 대신 사용: dataset[indices] + 선택적 augmentor
    labels / is_small 프로퍼티로 WeightedSampler에 필요한 정보 제공
    """

    def __init__(
        self,
        dataset: CombinedPancreasDataset,
        indices: list[int],
        augmentor=None,
    ):
        self.dataset   = dataset
        self.indices   = list(indices)
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float]:
        tensor, label, diameter = self.dataset[self.indices[idx]]
        if self.augmentor is not None:
            tensor = self.augmentor(tensor)
        return tensor, label, diameter

    @property
    def labels(self) -> list[int]:
        return [self.dataset._labels[i] for i in self.indices]

    @property
    def is_small(self) -> list[bool]:
        return [self.dataset._is_small[i] for i in self.indices]
