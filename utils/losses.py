# -*- coding: utf-8 -*-
"""
Focal Loss: 클래스 불균형 문제에 특화된 손실 함수
- 쉬운 샘플(Normal)의 가중치를 낮추고, 어려운 샘플(Tumor)에 집중
- CrossEntropy 대비 Tumor 탐지율 향상에 효과적
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017)

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma: focusing 파라미터 (클수록 어려운 샘플에 더 집중, 보통 2.0)
    alpha: 클래스별 가중치 (클래스 불균형 보정)
    """

    def __init__(
        self,
        alpha: torch.Tensor = None,  # 클래스별 가중치 (None이면 균등)
        gamma: float = 2.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # CE 손실 계산 (reduction='none' → 샘플별 손실 유지)
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')

        # p_t: 정답 클래스에 대한 예측 확률
        p_t = torch.exp(-ce_loss)

        # Focal 가중치 적용: 확률 높은(쉬운) 샘플 억제
        focal_loss = (1.0 - p_t) ** self.gamma * ce_loss

        return focal_loss.mean()


class SizeAwareFocalLoss(nn.Module):
    """
    순수 FocalLoss — 크기 가중치 제거 (Sampler와 중복 방지)

    diameter 인자는 train_one_epoch 인터페이스 호환용으로만 유지.
    빈도 조절은 WeightedRandomSampler가 담당.
    """

    def __init__(self, gamma: float = 2.0, small_weight: float = 1.0, mid_weight: float = 1.0):
        super().__init__()
        self.gamma = gamma

    def forward(
        self,
        logits:    torch.Tensor,
        targets:   torch.Tensor,
        diameters: torch.Tensor = None,  # 미사용 (호환 유지)
    ) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=1)
        prob = log_prob.exp()
        labels_long = targets.long()
        p_t = prob[range(len(labels_long)), labels_long]
        focal_weight = (1 - p_t) ** self.gamma
        loss = -focal_weight * log_prob[range(len(labels_long)), labels_long]
        return loss.mean()
