"""
CNN + LSTM 췌장암 판별 모델 학습 스크립트

사용법:
    python src/models/train.py \
        --data_dir data/ \
        --epochs 50 \
        --batch_size 4 \
        --num_slices 32
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from cnn_lstm_model import build_model

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from dataset.ct_dataset import build_dataloader


CLASS_NAMES = ['Normal', 'Benign', 'Malignant']


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for volumes, labels in loader:
        volumes = volumes.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(volumes)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    # 클래스별 정확도 집계
    class_correct = [0] * 3
    class_total = [0] * 3

    for volumes, labels in loader:
        volumes = volumes.to(device)
        labels = labels.to(device)

        logits = model(volumes)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        for cls in range(3):
            mask = labels == cls
            class_correct[cls] += (preds[mask] == labels[mask]).sum().item()
            class_total[cls] += mask.sum().item()

    per_class = {
        CLASS_NAMES[i]: (class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0)
        for i in range(3)
    }
    return total_loss / total, correct / total, per_class


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'학습 장치: {device}')

    # 데이터 로더
    train_loader = build_dataloader(
        args.train_dir, batch_size=args.batch_size,
        num_slices=args.num_slices, shuffle=True, balance=True,
        num_workers=args.num_workers,
    )
    val_loader = build_dataloader(
        args.val_dir, batch_size=args.batch_size,
        num_slices=args.num_slices, shuffle=False, balance=False,
        num_workers=args.num_workers,
    )
    print(f'학습 샘플: {len(train_loader.dataset)}개 | 검증 샘플: {len(val_loader.dataset)}개')

    # 모델 및 옵티마이저
    model = build_model(
        feature_dim=args.feature_dim,
        lstm_hidden_dim=args.lstm_hidden,
        lstm_num_layers=args.lstm_layers,
        dropout=args.dropout,
        pretrained=True,
    ).to(device)

    # 클래스 불균형 보정 손실
    class_weights = train_loader.dataset.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, per_class = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f'[에폭 {epoch:03d}/{args.epochs}] '
            f'학습 손실: {train_loss:.4f} | 학습 정확도: {train_acc:.4f} | '
            f'검증 손실: {val_loss:.4f} | 검증 정확도: {val_acc:.4f} | '
            f'소요: {elapsed:.1f}s'
        )
        print(f'  클래스별 검증 정확도: ' + ' | '.join(f'{k}: {v:.4f}' for k, v in per_class.items()))

        # 최고 검증 정확도 모델 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'args': vars(args),
            }, ckpt_path)
            print(f'  최고 모델 저장 → {ckpt_path} (검증 정확도: {best_val_acc:.4f})')

    print(f'\n학습 완료. 최종 최고 검증 정확도: {best_val_acc:.4f}')


def parse_args():
    parser = argparse.ArgumentParser(description='췌장암 판별 CNN+LSTM 학습')
    parser.add_argument('--train_dir', type=str, default='data/train', help='학습 데이터 경로')
    parser.add_argument('--val_dir',   type=str, default='data/val',   help='검증 데이터 경로')
    parser.add_argument('--save_dir',  type=str, default='src/results/checkpoints', help='체크포인트 저장 경로')
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--batch_size', type=int,   default=4)
    parser.add_argument('--num_slices', type=int,   default=32,  help='환자당 슬라이스 수')
    parser.add_argument('--feature_dim',type=int,   default=512, help='CNN 특징 벡터 차원')
    parser.add_argument('--lstm_hidden',type=int,   default=256, help='LSTM 히든 차원')
    parser.add_argument('--lstm_layers',type=int,   default=2,   help='LSTM 레이어 수')
    parser.add_argument('--dropout',    type=float, default=0.5)
    parser.add_argument('--lr',         type=float, default=1e-4, help='학습률')
    parser.add_argument('--num_workers',type=int,   default=4)
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
