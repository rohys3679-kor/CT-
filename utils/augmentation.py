# -*- coding: utf-8 -*-
"""
CT 볼륨 데이터 증강 모듈
- 모든 슬라이스에 동일한 공간 변환 적용 (3D 일관성 유지)
- 의료 CT에 적합한 증강만 사용 (과도한 변형 제외)
"""

import random
import torch
import torchvision.transforms.functional as TF


class CTVolumeAugment:
    """
    CT 볼륨 (S, 3, H, W) 에 적용하는 데이터 증강

    공간 변환 (모든 슬라이스 동일하게):
      - 좌우 반전 (해부학적으로 허용)
      - 소각도 회전 (±10°)

    강도 변환 (미세 조정):
      - 밝기/대비 변동 (HU 윈도잉 후 오차 보정 효과)
      - 가우시안 노이즈 (CT 기기 노이즈 모사)
    """

    def __init__(
        self,
        p_hflip: float = 0.5,    # 좌우 반전 확률
        p_rotate: float = 0.3,   # 회전 확률
        max_angle: float = 10.0, # 최대 회전 각도
        p_brightness: float = 0.4,
        brightness_range: float = 0.08,
        p_noise: float = 0.3,
        noise_std: float = 0.02,
    ):
        self.p_hflip        = p_hflip
        self.p_rotate       = p_rotate
        self.max_angle      = max_angle
        self.p_brightness   = p_brightness
        self.brightness_range = brightness_range
        self.p_noise        = p_noise
        self.noise_std      = noise_std

    def __call__(self, volume: torch.Tensor) -> torch.Tensor:
        """
        volume: (S, 3, H, W) float32 [0, 1]
        반환:   (S, 3, H, W) float32 [0, 1]
        """
        # ── 공간 변환: 슬라이스 전체에 동일 적용 ──────────

        # 좌우 반전
        if random.random() < self.p_hflip:
            volume = torch.flip(volume, dims=[3])

        # 소각도 회전 (torchvision이 (..., H, W) 지원)
        if random.random() < self.p_rotate:
            angle = random.uniform(-self.max_angle, self.max_angle)
            volume = TF.rotate(volume, angle=angle)

        # ── 강도 변환 ──────────────────────────────────────

        # 밝기 조정
        if random.random() < self.p_brightness:
            delta = random.uniform(-self.brightness_range, self.brightness_range)
            volume = torch.clamp(volume + delta, 0.0, 1.0)

        # 가우시안 노이즈 추가
        if random.random() < self.p_noise:
            noise = torch.randn_like(volume) * self.noise_std
            volume = torch.clamp(volume + noise, 0.0, 1.0)

        return volume
