# -*- coding: utf-8 -*-
"""
Copy-Paste Augmentation for Tumor class

캐시 포맷 (32, 3, 160, 160) uint8 기준으로 동작한다.
세그멘테이션 마스크 없이 슬라이스 단위로 종양 영역을 이식한다.

방식:
  정상 기저 볼륨의 중앙 슬라이스 구간을 종양 도너 볼륨의 슬라이스로 교체.
  레이블은 Tumor(1)로 설정.

사용법:
    from utils.copy_paste_aug import generate_synthetic_tumors

    synthetic = generate_synthetic_tumors(normal_samples, tumor_samples, multiplier=2)
    # [(base_path, donor_path, label=1), ...]
"""

import random
from pathlib import Path


def generate_synthetic_tumors(
    normal_samples: list[tuple[Path, int]],
    tumor_samples: list[tuple[Path, int]],
    multiplier: int = 2,
    seed: int = 42,
) -> list[tuple[Path, Path, int]]:
    """
    합성 Tumor 케이스 목록 생성.

    반환값: [(normal_path, tumor_path, label=1), ...]
    실제 로딩은 Dataset.__getitem__ 에서 수행.
    """
    rng = random.Random(seed)
    normal_paths = [p for p, _ in normal_samples]
    tumor_paths  = [p for p, _ in tumor_samples]

    synthetic = []
    n_generate = len(tumor_samples) * multiplier
    for _ in range(n_generate):
        base_path  = rng.choice(normal_paths)
        donor_path = rng.choice(tumor_paths)
        synthetic.append((base_path, donor_path, 1))
    return synthetic


def apply_copy_paste(
    base_arr,    # (32, 3, H, W) float32 [0,1]
    donor_arr,   # (32, 3, H, W) float32 [0,1]
    paste_slices: int | None = None,
    rng: random.Random | None = None,
):
    """
    base 볼륨의 중앙 구간에 donor 볼륨 슬라이스를 이식한다.

    paste_slices: 이식할 슬라이스 수 (None이면 8~16 랜덤)
    반환: 합성 볼륨 (32, 3, H, W) float32
    """
    import numpy as np

    if rng is None:
        rng = random.Random()

    n_slices = base_arr.shape[0]
    if paste_slices is None:
        paste_slices = rng.randint(8, 16)

    # 췌장이 주로 위치하는 중앙 구간 내에서 시작 위치 결정
    margin = n_slices // 6          # 앞뒤 ~5슬라이스 제외
    max_start = n_slices - margin - paste_slices
    if max_start <= margin:
        start = 0
    else:
        start = rng.randint(margin, max_start)

    result = base_arr.copy()
    result[start:start + paste_slices] = donor_arr[start:start + paste_slices]
    return result
