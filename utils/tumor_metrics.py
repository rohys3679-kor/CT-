"""
종양 크기 측정 및 T-staging 유틸리티
- 3D 마스크에서 복셀 간격을 반영한 실제 mm 기반 최대 직경 계산
- AJCC 8판 기준 T-staging (T1~T4)
- 조기 의심(Early Suspicious) 판정 (직경 2cm 미만)
"""

from typing import Optional, Tuple

import numpy as np


def compute_max_diameter_3d(
    mask_3d: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    n_samples: int = 500,
) -> float:
    """
    3D 이진 마스크에서 종양 최대 직경(cm)을 계산

    voxel_spacing: (z_mm, y_mm, x_mm) — DICOM SliceThickness, PixelSpacing
    n_samples: 대용량 마스크 효율화용 무작위 샘플 수
    """
    coords = np.argwhere(mask_3d > 0).astype(np.float32)
    if len(coords) == 0:
        return 0.0

    # 복셀 좌표 → 실제 mm 좌표
    coords_mm = coords * np.array(voxel_spacing, dtype=np.float32)

    # 포인트가 많을 경우 무작위 샘플링으로 O(N²) 완화
    if len(coords_mm) > n_samples:
        idx = np.random.choice(len(coords_mm), n_samples, replace=False)
        coords_mm = coords_mm[idx]

    # 모든 점 쌍 중 최대 유클리드 거리 계산
    max_dist_mm = 0.0
    for i in range(len(coords_mm)):
        diffs = coords_mm[i + 1:] - coords_mm[i]
        dists = np.linalg.norm(diffs, axis=1)
        if len(dists):
            max_dist_mm = max(max_dist_mm, dists.max())

    return max_dist_mm / 10.0  # mm → cm


def compute_volume_cm3(
    mask_3d: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """종양 부피(cm³) 계산"""
    voxel_vol_mm3 = float(np.prod(voxel_spacing))
    return float(mask_3d.sum()) * voxel_vol_mm3 / 1000.0  # mm³ → cm³


def get_t_stage(diameter_cm: float, vascular_involvement: bool = False) -> str:
    """
    AJCC 8판 췌장암 T-staging
    T1: ≤2cm (췌장 내 국한)
    T2: >2cm ~ ≤4cm
    T3: >4cm 또는 췌장 외 침범
    T4: 복강동맥/상장간막동맥 등 주요 혈관 침범
    """
    if vascular_involvement:
        return 'T4'
    if diameter_cm <= 2.0:
        return 'T1'
    if diameter_cm <= 4.0:
        return 'T2'
    return 'T3'


def is_early_suspicious(diameter_cm: float) -> bool:
    """직경 2cm 미만 종양 → 조기 발견 의심"""
    return 0.0 < diameter_cm < 2.0


def get_tumor_bbox_3d(mask_3d: np.ndarray) -> Optional[Tuple[int, ...]]:
    """
    3D 바운딩 박스 반환
    반환: (z_min, z_max, y_min, y_max, x_min, x_max) 또는 None
    """
    coords = np.argwhere(mask_3d > 0)
    if len(coords) == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return (int(mins[0]), int(maxs[0]),
            int(mins[1]), int(maxs[1]),
            int(mins[2]), int(maxs[2]))


def build_clinical_report(
    has_tumor: bool,
    diameter_cm: float,
    volume_cm3: float,
    t_stage: str,
    early_suspicious: bool,
    classification: str,
    confidence: float,
    uncertainty: float,
    class_probabilities: dict,
) -> str:
    """판별 결과를 임상 리포트 문자열로 포맷"""
    lines = [
        '=' * 50,
        '  췌장암 조기 판별 시스템 — 진단 리포트',
        '=' * 50,
        f'  종양 검출 여부   : {"있음" if has_tumor else "없음"}',
    ]
    if has_tumor:
        lines += [
            f'  최대 직경       : {diameter_cm:.2f} cm',
            f'  종양 부피       : {volume_cm3:.2f} cm³',
            f'  T-Staging       : {t_stage}',
            f'  조기 의심 여부  : {"예 (Early Suspicious)" if early_suspicious else "아니오"}',
        ]
    lines += [
        '',
        f'  최종 분류       : {classification}',
        f'  신뢰도          : {confidence * 100:.1f}%',
        f'  예측 불확실성   : {uncertainty:.4f}',
        '',
        '  클래스별 확률:',
    ]
    for cls, prob in class_probabilities.items():
        lines.append(f'    {cls:<12}: {prob * 100:.1f}%')
    lines.append('=' * 50)
    return '\n'.join(lines)
