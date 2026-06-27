# -*- coding: utf-8 -*-
"""
체크포인트 검증셋 평가 스크립트

학습에 사용된 동일한 train/val split으로 검증셋 성능을 측정한다.
Accuracy, Precision, Recall, F1, Confusion Matrix 출력.

사용법:
    python src/inference/evaluate_checkpoint.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
)

from dataset.combined_dataset import CombinedPancreasDataset
from models.cnn_lstm_model import CNNLSTMClassifier

# ── 설정 (train_pants.py와 동일하게) ─────────────────────────
CKPT_PATH     = 'src/results/checkpoints/pants_best_model.pth'
PANTS_CACHE   = 'D:/PanTS 데이터/PanTs/data/cache'
PANTS_META    = 'D:/PanTS 데이터/PanTs/data/metadata.xlsx'
MSD_CACHE     = 'D:/MSD/Task07_Pancreas/Task07_Pancreas/cache'
MSD_META      = 'D:/MSD/Task07_Pancreas/Task07_Pancreas/metadata_msd.csv'
VAL_RATIO     = 0.15
BATCH_SIZE    = 8
NUM_SLICES    = 32
IMAGE_SIZE    = (160, 160)
NUM_WORKERS   = 0


def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── 체크포인트 로딩 ───────────────────────────────────────
    ckpt = torch.load(CKPT_PATH, map_location=device)
    saved_epoch    = ckpt.get('epoch', '?')
    saved_balanced = ckpt.get('balanced_acc', 0)
    saved_per_cls  = ckpt.get('per_class', {})

    print('=' * 55)
    print('  체크포인트 평가')
    print(f'  파일  : {CKPT_PATH}')
    print(f'  에폭  : {saved_epoch}')
    print(f'  저장 시 균형 정확도: {saved_balanced:.4f}')
    print(f'  저장 시 Normal: {saved_per_cls.get("Normal", 0):.4f} | '
          f'Tumor: {saved_per_cls.get("Tumor", 0):.4f}')
    print('=' * 55)
    print()

    # ── 데이터셋 (augment=False) ──────────────────────────────
    print('데이터셋 로드 중...')
    full_dataset = CombinedPancreasDataset(
        pants_cache_dir=PANTS_CACHE,
        pants_meta_path=PANTS_META,
        msd_cache_dir=MSD_CACHE,
        msd_meta_path=MSD_META,
        num_slices=NUM_SLICES,
        image_size=IMAGE_SIZE,
        augment=False,   # 평가 시 증강 없음
    )

    labels_all = full_dataset.labels
    _, val_idx = train_test_split(
        range(len(full_dataset)),
        test_size=VAL_RATIO,
        stratify=labels_all,
        random_state=42,
    )

    val_dataset = Subset(full_dataset, val_idx)
    val_loader  = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=(device.type == 'cuda'),
    )

    n_val_normal = sum(1 for i in val_idx if labels_all[i] == 0)
    n_val_tumor  = sum(1 for i in val_idx if labels_all[i] == 1)
    print(f'검증셋: {len(val_idx)}명 (Normal {n_val_normal} / Tumor {n_val_tumor})\n')

    # ── 모델 로딩 ─────────────────────────────────────────────
    model = CNNLSTMClassifier(
        num_classes=2, feature_dim=512, in_ch=3,
        lstm_hidden_dim=256, lstm_num_layers=2,
        dropout=0.5, pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # ── 추론 ──────────────────────────────────────────────────
    all_labels  = []
    all_preds   = []
    all_probs   = []

    with torch.no_grad():
        for volumes, labels in val_loader:
            volumes = volumes.to(device)
            logits  = model(volumes)
            probs   = torch.softmax(logits, dim=1)
            preds   = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())   # Tumor 확률

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    # ── 결과 출력 ─────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    normal_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
    tumor_acc  = tp / (tp + fn) if (tp + fn) > 0 else 0
    balanced   = (normal_acc + tumor_acc) / 2
    overall    = (tn + tp) / len(all_labels)

    try:
        auc = roc_auc_score(all_labels, all_probs)
        ap  = average_precision_score(all_labels, all_probs)
    except Exception:
        auc = ap = float('nan')

    print('■ 혼동 행렬')
    print(f'               예측 Normal  예측 Tumor')
    print(f'  실제 Normal :    {tn:>6}      {fp:>6}')
    print(f'  실제 Tumor  :    {fn:>6}      {tp:>6}')
    print()
    print('■ 클래스별 정확도')
    print(f'  Normal  : {normal_acc*100:.1f}%  ({tn}/{tn+fp})')
    print(f'  Tumor   : {tumor_acc*100:.1f}%  ({tp}/{tp+fn})')
    print(f'  균형    : {balanced*100:.1f}%')
    print(f'  전체    : {overall*100:.1f}%')
    print()
    print('■ 추가 지표')
    print(f'  AUROC   : {auc:.4f}')
    print(f'  AP      : {ap:.4f}')
    print()
    print('■ Classification Report')
    print(classification_report(
        all_labels, all_preds,
        target_names=['Normal', 'Tumor'], digits=4,
    ))

    # ── 임계값 스윕 ───────────────────────────────────────────
    print('■ 임계값별 Tumor Recall / Precision / F1')
    print(f'  {"임계값":>6} | {"Tumor Recall":>12} | {"Tumor Prec":>10} | {"Tumor F1":>8} | {"Normal Recall":>13} | {"균형Acc":>8}')
    print('  ' + '-' * 72)
    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    for t in thresholds:
        pred = (all_probs >= t).astype(int)
        cm_t  = confusion_matrix(all_labels, pred)
        tn_t, fp_t, fn_t, tp_t = cm_t.ravel()
        t_recall = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        t_prec   = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        t_f1     = 2 * t_prec * t_recall / (t_prec + t_recall) if (t_prec + t_recall) > 0 else 0
        n_recall = tn_t / (tn_t + fp_t) if (tn_t + fp_t) > 0 else 0
        bal      = (t_recall + n_recall) / 2
        marker   = ' ◀' if 0.85 <= t_recall <= 0.95 else ''
        print(f'  {t:>6.2f} | {t_recall*100:>11.1f}% | {t_prec*100:>9.1f}% | {t_f1*100:>7.1f}% | {n_recall*100:>12.1f}% | {bal*100:>7.1f}%{marker}')


if __name__ == '__main__':
    evaluate()
