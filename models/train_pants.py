# -*- coding: utf-8 -*-
"""
PanTS + MSD 통합 학습 스크립트 — SizeAware 버전

개선 사항:
  1. SizeAwareFocalLoss — ≤2cm 소종양에 3x 손실 가중치
  2. 크기별 WeightedSampler — 소종양 12x, 일반 Tumor 4x 오버샘플링
  3. 직경 정보(diameter_mm)를 배치에 포함해 손실에 전달

사용법:
    python src/models/train_pants.py
"""

import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.amp import GradScaler, autocast
from torch.utils.data import WeightedRandomSampler, DataLoader
from sklearn.model_selection import train_test_split

from dataset.combined_dataset import CombinedPancreasDataset, AugmentedSubset
from models.cnn_lstm_model import CNNLSTMClassifier
from utils.losses import SizeAwareFocalLoss
from utils.augmentation import CTVolumeAugment

# ── 경로 설정 ─────────────────────────────────────────────
PANTS_CSV     = 'src/results/train_ready.csv'
MSD_CSV       = 'src/results/tumor_size_audit_msd.csv'
MSD_CACHE_DIR = 'D:/MSD/Task07_Pancreas/Task07_Pancreas/cache'
SAVE_DIR      = 'src/results/checkpoints'

# ── 하이퍼파라미터 ────────────────────────────────────────
NUM_CLASSES        = 2
NUM_SLICES         = 32
IMAGE_SIZE         = (160, 160)
BATCH_SIZE         = 4
EPOCHS             = 50
LR                 = 1e-4
VAL_RATIO          = 0.15
NUM_WORKERS        = 2
USE_AMP            = True

FOCAL_GAMMA        = 2.0    # 2.5 → 2.0 (Sampler와 중복 제거)

NORMAL_W           = 1.0    # Normal 샘플 가중치
TUMOR_W            = 3.0    # 일반 Tumor 가중치 (4.0 → 3.0)
SMALL_TUMOR_W      = 6.0    # ≤2cm Tumor 가중치 (12.0 → 6.0)

USE_AUGMENT        = True
DECISION_THRESHOLD = 0.35
RESUME_FROM        = None
EARLY_STOP_PAT     = 7
LR                 = 3e-5   # 1e-4 → 3e-5


# ── 크기별 WeightedSampler ────────────────────────────────

def make_size_aware_sampler(dataset) -> WeightedRandomSampler:
    """
    ≤2cm Tumor → 12.0 (4.0 × 3배)
    일반 Tumor  →  4.0
    Normal      →  1.0
    """
    weights = []
    for label, small in zip(dataset.labels, dataset.is_small):
        if label == 0:
            weights.append(NORMAL_W)
        elif small:
            weights.append(SMALL_TUMOR_W)
        else:
            weights.append(TUMOR_W)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )


# ── Early Stopping ────────────────────────────────────────

class EarlyStopping:
    """Tumor Recall 기준, min_delta 이상 개선 시에만 best 인정"""

    def __init__(self, patience: int = 5, min_delta: float = 0.005):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = 0.0
        self.counter   = 0

    def step(self, tumor_recall: float) -> bool:
        if tumor_recall > self.best + self.min_delta:
            self.best    = tumor_recall
            self.counter = 0
            return False
        self.counter += 1
        print(f'  [EarlyStopping] 개선 없음 {self.counter}/{self.patience} '
              f'(최고 {self.best:.4f}, 현재 {tumor_recall:.4f})')
        return self.counter >= self.patience


# ── 학습 / 평가 ───────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for step, (volumes, labels, diameters) in enumerate(loader, 1):
        volumes   = volumes.to(device, non_blocking=True)
        labels    = labels.to(device, non_blocking=True)
        diameters = diameters.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast('cuda', enabled=USE_AMP):
            logits = model(volumes)
            loss   = criterion(logits, labels, diameters)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

        if step % 100 == 0:
            print(f'    step {step}/{len(loader)} | loss: {loss.item():.4f}')

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    cc = [0, 0]
    ct = [0, 0]

    for volumes, labels, diameters in loader:
        volumes   = volumes.to(device, non_blocking=True)
        labels    = labels.to(device, non_blocking=True)
        diameters = diameters.to(device, non_blocking=True)

        with autocast('cuda', enabled=USE_AMP):
            logits = model(volumes)
            loss   = criterion(logits, labels, diameters)

        preds = logits.argmax(1)
        total_loss += loss.item() * labels.size(0)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        for cls in range(2):
            mask = labels == cls
            cc[cls] += (preds[mask] == labels[mask]).sum().item()
            ct[cls] += mask.sum().item()

    per_class = {
        'Normal': cc[0] / max(ct[0], 1),
        'Tumor':  cc[1] / max(ct[1], 1),
    }
    return total_loss / total, correct / total, per_class


# ── 메인 ──────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'학습 장치 : {device}')
    print(f'AMP 사용  : {USE_AMP and device.type == "cuda"}')
    print(f'FocalLoss: gamma={FOCAL_GAMMA} (크기 가중치 제거 — Sampler만 사용)')
    print(f'샘플 가중치: Normal={NORMAL_W} / Tumor={TUMOR_W} / ≤2cm={SMALL_TUMOR_W}')
    print(f'배치: {BATCH_SIZE} | 이미지: {IMAGE_SIZE} | 슬라이스: {NUM_SLICES}')
    print(f'에폭: {EPOCHS} | LR: {LR}')
    print()

    print('데이터셋 로드 중...')
    full_dataset = CombinedPancreasDataset(
        pants_csv=PANTS_CSV,
        msd_csv=MSD_CSV,
        msd_cache_dir=MSD_CACHE_DIR,
        augment=False,  # augmentation은 AugmentedSubset에서
    )

    labels_all = full_dataset.labels
    train_idx, val_idx = train_test_split(
        range(len(full_dataset)),
        test_size=VAL_RATIO,
        stratify=labels_all,
        random_state=42,
    )

    augmentor = CTVolumeAugment() if USE_AUGMENT else None
    train_dataset = AugmentedSubset(full_dataset, train_idx, augmentor=augmentor)
    val_dataset   = AugmentedSubset(full_dataset, val_idx,   augmentor=None)

    sampler = make_size_aware_sampler(train_dataset)

    n_normal = train_dataset.labels.count(0)
    n_tumor  = train_dataset.labels.count(1)
    n_small  = sum(train_dataset.is_small)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(NUM_WORKERS > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda'),
    )

    print(f'학습: Normal {n_normal} / Tumor {n_tumor} (≤2cm {n_small}개)')
    print(f'  → 샘플 가중치: Normal={NORMAL_W} / Tumor={TUMOR_W} / ≤2cm={SMALL_TUMOR_W}')
    print(f'검증: {len(val_idx)}명 (실제 케이스만)')
    print()

    model = CNNLSTMClassifier(
        num_classes=NUM_CLASSES,
        feature_dim=512,
        in_ch=3,
        lstm_hidden_dim=256,
        lstm_num_layers=2,
        dropout=0.5,
        pretrained=True,
    ).to(device)

    criterion = SizeAwareFocalLoss(gamma=FOCAL_GAMMA)
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-6,
    )
    scaler    = GradScaler('cuda', enabled=USE_AMP and device.type == 'cuda')

    # ── 체크포인트 로딩 ───────────────────────────────────
    start_epoch       = 1
    best_tumor_recall = 0.0
    best_balanced_acc = 0.0
    if RESUME_FROM:
        ckpt_path = Path(RESUME_FROM)
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            start_epoch       = ckpt.get('epoch', 0) + 1
            best_tumor_recall = ckpt.get('per_class', {}).get('Tumor', 0.0)
            print(f'  체크포인트 로드: 에폭 {start_epoch - 1} '
                  f'(Tumor recall {best_tumor_recall:.4f})')
        else:
            print(f'  [경고] 체크포인트 없음({RESUME_FROM}) — 처음부터 학습')
    else:
        print('  처음부터 학습 (RESUME_FROM=None)')
    print()

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    early_stopping = EarlyStopping(patience=EARLY_STOP_PAT, min_delta=0.005)

    for epoch in range(start_epoch, start_epoch + EPOCHS):
        t0 = time.time()
        print(f'[에폭 {epoch}/{EPOCHS}]')

        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va_loss, va_acc, per_cls = evaluate(model, val_loader, criterion, device)

        tumor_recall  = per_cls['Tumor']
        normal_recall = per_cls['Normal']
        balanced_acc  = (normal_recall + tumor_recall) / 2
        elapsed = time.time() - t0
        print(f'  학습  손실: {tr_loss:.4f} | 정확도: {tr_acc:.4f}')
        print(f'  검증  손실: {va_loss:.4f} | 정확도: {va_acc:.4f} | '
              f'Normal: {normal_recall:.4f} | Tumor: {tumor_recall:.4f} | '
              f'균형: {balanced_acc:.4f}')
        print(f'  소요: {elapsed:.1f}초 ({elapsed/60:.1f}분)')
        print()

        scheduler.step(balanced_acc)

        def _ckpt(extra=None):
            d = {
                'epoch':              epoch,
                'model_state_dict':   model.state_dict(),
                'val_acc':            va_acc,
                'balanced_acc':       balanced_acc,
                'tumor_recall':       tumor_recall,
                'per_class':          per_cls,
                'num_classes':        NUM_CLASSES,
                'image_size':         IMAGE_SIZE,
                'num_slices':         NUM_SLICES,
                'decision_threshold': DECISION_THRESHOLD,
            }
            if extra:
                d.update(extra)
            return d

        # 균형 정확도 최고 모델
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            torch.save(_ckpt(), save_dir / 'best_balanced.pth')
            print(f'  ★ [균형] 최고 모델 저장 '
                  f'(균형: {balanced_acc:.4f} | Tumor: {tumor_recall:.4f} | Normal: {normal_recall:.4f})\n')

        # Tumor Recall 특화 모델 (Normal 기준 70%로 완화)
        if tumor_recall > best_tumor_recall and normal_recall >= 0.70:
            best_tumor_recall = tumor_recall
            torch.save(_ckpt(), save_dir / 'best_tumor.pth')
            print(f'  ★ [Tumor특화] 최고 모델 저장 '
                  f'(Tumor: {tumor_recall:.4f} | Normal: {normal_recall:.4f} | 균형: {balanced_acc:.4f})\n')

        if early_stopping.step(tumor_recall):
            print(f'  Early Stopping — Tumor Recall {EARLY_STOP_PAT}에폭 연속 미개선. 학습 종료.')
            break

        relative_epoch = epoch - start_epoch + 1
        if relative_epoch % 5 == 0:
            target_tumor  = 0.87
            target_normal = 0.80
            print('─' * 55)
            print(f'  ■ 중간 요약 (에폭 {epoch})')
            normal_recall = per_cls['Normal']
            tumor_str  = '달성 ✓' if tumor_recall  >= target_tumor  else f'gap {(target_tumor  - tumor_recall) *100:+.1f}%'
            normal_str = '달성 ✓' if normal_recall >= target_normal else f'gap {(target_normal - normal_recall)*100:+.1f}%'
            print(f'  Tumor  Recall : {tumor_recall*100:.1f}%  (목표 87%,  {tumor_str})')
            print(f'  Normal Recall : {normal_recall*100:.1f}%  (목표 80%,  {normal_str})')
            print(f'  균형 정확도   : {balanced_acc*100:.1f}%  (목표 85%)')
            print(f'  최고 Tumor Recall 저장값: {best_tumor_recall*100:.1f}%')
            print('─' * 55)
            print()

    print(f'학습 완료.')
    print(f'  최고 균형 정확도: {best_balanced_acc:.4f} → {SAVE_DIR}/best_balanced.pth')
    print(f'  최고 Tumor Recall: {best_tumor_recall:.4f} → {SAVE_DIR}/best_tumor.pth')
    print(f'  추론 임계값: {DECISION_THRESHOLD}')


if __name__ == '__main__':
    main()
