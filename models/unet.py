# -*- coding: utf-8 -*-
"""
Attention U-Net: CT 영상에서 췌장 및 종양 분할
- AttentionGate : 종양 관련 영역에 집중하는 어텐션 모듈 (Schlemper et al., 2019)
- AttentionUNet : 분할 메인 모델
- CascadeSegmentor : 췌장 → 종양 2단계 캐스케이드 분할
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """연속 2개의 Conv-BN-ReLU 블록"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """
    어텐션 게이트
    디코더의 gating signal(g)을 이용해 인코더 skip connection(x)의
    종양 관련 중요 영역을 강조하고 배경 노이즈를 억제
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.W_g(g) + self.W_x(x)))
        return x * alpha  # 공간적 어텐션 가중 적용


class Down(nn.Module):
    """MaxPool + DoubleConv 인코더 블록"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """업샘플링 + 어텐션 게이트 + DoubleConv 디코더 블록"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.attn = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=skip_ch // 2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # 홀수 해상도 대비 크기 불일치 보정
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        skip = self.attn(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


class AttentionUNet(nn.Module):
    """
    Attention U-Net: CT 슬라이스 분할 모델
    입력: (B, in_ch, H, W)
    출력: (B, out_ch, H, W)  ← 로짓(logit), BCEWithLogitsLoss 사용 권장
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base_ch: int = 64):
        super().__init__()
        b = base_ch
        # 인코더
        self.inc   = DoubleConv(in_ch, b)
        self.down1 = Down(b,      b * 2)
        self.down2 = Down(b * 2,  b * 4)
        self.down3 = Down(b * 4,  b * 8)
        self.down4 = Down(b * 8,  b * 16)
        # 디코더 (어텐션 게이트 포함)
        self.up1   = Up(b * 16, b * 8,  b * 8)
        self.up2   = Up(b * 8,  b * 4,  b * 4)
        self.up3   = Up(b * 4,  b * 2,  b * 2)
        self.up4   = Up(b * 2,  b,      b)
        self.outc  = nn.Conv2d(b, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


class CascadeSegmentor(nn.Module):
    """
    2단계 캐스케이드 분할:
      1단계: 췌장 전체 영역 분할 (배경 억제)
      2단계: 췌장 ROI 내 종양 정밀 분할
    단일 모델 대비 종양 분할 정확도를 향상시킴
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 32):
        super().__init__()
        # in_ch=3: HU 다중 윈도우 3채널 입력 (권장)
        self.pancreas_net = AttentionUNet(in_ch=in_ch, out_ch=1, base_ch=base_ch)
        self.tumor_net    = AttentionUNet(in_ch=in_ch, out_ch=1, base_ch=base_ch)

    def forward(
        self, x: torch.Tensor, threshold: float = 0.5
    ):
        """
        x: (B, 3, H, W) HU 다중 윈도우 CT 슬라이스
        반환: (췌장 로짓, 종양 로짓)
        """
        pancreas_logit = self.pancreas_net(x)
        # 췌장 마스크로 ROI 마스킹 → 종양 분할 시 배경 오탐 방지
        pancreas_mask  = (torch.sigmoid(pancreas_logit) > threshold).float()
        tumor_logit    = self.tumor_net(x * pancreas_mask)
        return pancreas_logit, tumor_logit


def build_segmentor(in_ch: int = 3, base_ch: int = 32) -> CascadeSegmentor:
    """분할 모델 생성 헬퍼 (in_ch=3: HU 3채널 다중 윈도우 기본값)"""
    return CascadeSegmentor(in_ch=in_ch, base_ch=base_ch)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    model = build_segmentor(in_ch=3)
    # 3채널 HU 다중 윈도우 입력
    dummy = torch.randn(2, 3, 256, 256)
    pan_logit, tum_logit = model(dummy)
    print(f'췌장 분할 출력: {pan_logit.shape}')  # → (2, 1, 256, 256)
    print(f'종양 분할 출력: {tum_logit.shape}')   # → (2, 1, 256, 256)
