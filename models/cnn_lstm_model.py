# -*- coding: utf-8 -*-
"""
췌장암 조기 판별 분류 모델: CNN + Bidirectional LSTM + Slice Attention
- CNN : 각 CT 슬라이스에서 공간적 특징 추출 (ResNet18 백본)
- BiLSTM : 슬라이스 순서 정보를 반영한 환자 단위 학습
- SliceAttention : 진단에 중요한 슬라이스에 가중치 집중 (해석 가능성 향상)
- MC Dropout : 다중 추론으로 예측 불확실성 추정
- 출력: Normal(0) / Benign(1) / Malignant(2) 3분류
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CNNFeatureExtractor(nn.Module):
    """
    ResNet18 기반 CT 슬라이스 특징 추출기
    in_ch=3: HU 다중 윈도우 채널 (ImageNet 사전학습 가중치 완전 활용)
    in_ch=1: 그레이스케일 단일 채널 (첫 conv 레이어 자동 교체)
    """

    def __init__(self, feature_dim: int = 512, in_ch: int = 3, pretrained: bool = True):
        super().__init__()

        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        # 3채널이 아닌 경우에만 첫 conv 레이어 교체
        if in_ch != 3:
            backbone.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 마지막 FC 레이어 제거 → 특징 벡터만 추출
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        resnet_out_dim = 512

        self.projection = (
            nn.Linear(resnet_out_dim, feature_dim)
            if feature_dim != resnet_out_dim
            else nn.Identity()
        )
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, in_ch, H, W)
        feat = self.backbone(x)             # (N, 512, 1, 1)
        feat = feat.view(feat.size(0), -1)  # (N, 512)
        return self.projection(feat)         # (N, feature_dim)


class SliceAttention(nn.Module):
    """
    LSTM 출력 시퀀스에 대한 소프트 어텐션
    진단에 중요한 슬라이스(종양이 뚜렷한 위치)에 높은 가중치 부여
    가중치 자체가 해석 도구가 됨 (어느 슬라이스가 판단 근거인지 시각화 가능)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out: torch.Tensor):
        """
        lstm_out: (B, S, D)
        반환: context (B, D), weights (B, S)
        """
        scores  = self.attn(lstm_out).squeeze(-1)        # (B, S)
        weights = torch.softmax(scores, dim=1)            # (B, S)
        context = (weights.unsqueeze(-1) * lstm_out).sum(dim=1)  # (B, D)
        return context, weights


class CNNLSTMClassifier(nn.Module):
    """
    CNN + BiLSTM + SliceAttention 췌장암 판별 모델

    입력: (batch, num_slices, 3, H, W)  ← HU 3채널 다중 윈도우 기본값
    출력: (batch, 3)  →  Normal / Benign / Malignant
    """

    CLASS_NAMES = ['Normal', 'Benign', 'Malignant']

    def __init__(
        self,
        num_classes: int = 3,
        feature_dim: int = 512,
        in_ch: int = 3,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 2,
        dropout: float = 0.5,
        pretrained: bool = True,
    ):
        super().__init__()

        self.cnn = CNNFeatureExtractor(feature_dim=feature_dim, in_ch=in_ch, pretrained=pretrained)

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=True,
        )

        lstm_out_dim = lstm_hidden_dim * 2  # 양방향

        # 어텐션 집계
        self.slice_attn = SliceAttention(hidden_dim=lstm_out_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor):
        """
        x: (B, S, 1, H, W)
        반환: logits (B, 3)
        """
        B, S, C, H, W = x.shape

        # 모든 슬라이스를 한 번에 CNN 통과
        features = self.cnn(x.view(B * S, C, H, W))     # (B*S, feature_dim)
        features = features.view(B, S, -1)               # (B, S, feature_dim)

        # BiLSTM으로 슬라이스 순서 학습
        lstm_out, _ = self.lstm(features)                # (B, S, hidden*2)

        # 어텐션 집계: 중요 슬라이스에 가중치
        context, _ = self.slice_attn(lstm_out)  # (B, hidden*2), (B, S)

        return self.classifier(context)                  # (B, 3)

    def forward_with_attention(self, x: torch.Tensor):
        """
        어텐션 가중치를 함께 반환 (시각화용)
        반환: (logits, attn_weights)  → (B, 3), (B, S)
        """
        B, S, C, H, W = x.shape
        features = self.cnn(x.view(B * S, C, H, W)).view(B, S, -1)
        lstm_out, _ = self.lstm(features)
        context, attn_weights = self.slice_attn(lstm_out)
        return self.classifier(context), attn_weights

    def predict_with_uncertainty(
        self, x: torch.Tensor, n_samples: int = 20
    ):
        """
        MC Dropout 기반 불확실성 추정
        드롭아웃을 켠 상태로 n_samples회 추론하여 예측 분산을 불확실성으로 사용
        반환: (mean_probs, uncertainty, class_names)
        """
        self.train()  # Dropout 활성화
        probs_list = []
        with torch.no_grad():
            for _ in range(n_samples):
                logits = self.forward(x)
                probs_list.append(torch.softmax(logits, dim=1))
        self.eval()

        probs = torch.stack(probs_list, dim=0)       # (n_samples, B, 3)
        mean_probs  = probs.mean(dim=0)              # (B, 3)
        uncertainty = probs.std(dim=0).mean(dim=1)   # (B,) 클래스 평균 표준편차
        return mean_probs, uncertainty, self.CLASS_NAMES


def build_model(
    feature_dim: int = 512,
    in_ch: int = 3,
    lstm_hidden_dim: int = 256,
    lstm_num_layers: int = 2,
    dropout: float = 0.5,
    pretrained: bool = True,
) -> CNNLSTMClassifier:
    """분류 모델 생성 헬퍼 (in_ch=3: HU 3채널 다중 윈도우 기본값)"""
    return CNNLSTMClassifier(
        num_classes=3,
        feature_dim=feature_dim,
        in_ch=in_ch,
        lstm_hidden_dim=lstm_hidden_dim,
        lstm_num_layers=lstm_num_layers,
        dropout=dropout,
        pretrained=pretrained,
    )


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    model = build_model(in_ch=3)
    model.eval()

    # 3채널 HU 다중 윈도우 입력 (batch=2, slices=32, ch=3, 224x224)
    dummy = torch.randn(2, 32, 3, 224, 224)
    logits = model(dummy)
    print(f'출력 shape: {logits.shape}')  # → (2, 3)

    # 불확실성 추정 테스트
    mean_p, unc, cls_names = model.predict_with_uncertainty(dummy, n_samples=10)
    print(f'평균 확률: {mean_p[0].tolist()}')
    print(f'불확실성: {unc[0].item():.4f}')
    print(f'클래스: {cls_names}')
