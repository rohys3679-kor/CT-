# -*- coding: utf-8 -*-
"""
학습 확정 CSV 생성 스크립트

tumor_size_audit.csv에서 EMPTY_MASK Tumor 케이스를 제외하고
캐시 파일 존재 여부를 검증하여 train_ready.csv 생성.

사용법:
    python src/preprocessing/make_train_csv.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd

df = pd.read_csv('src/results/tumor_size_audit.csv')

# EMPTY_MASK Tumor 제외
clean = df[~((df['label_tumor'] == 1) & (df['status'] == 'EMPTY_MASK'))].copy()

# 캐시 경로 추가
cache_dir = Path('D:/PanTS 데이터/PanTs/data/cache')
clean['cache_path'] = clean['case_id'].apply(
    lambda x: str(cache_dir / f'{x}.npy')
)

# 캐시 실제 존재 여부 확인
clean['cache_exists'] = clean['cache_path'].apply(lambda p: Path(p).exists())
missing = (~clean['cache_exists']).sum()
if missing > 0:
    print(f"캐시 누락: {missing}개")
    missing_ids = clean[~clean['cache_exists']]['case_id'].tolist()
    for cid in missing_ids[:10]:
        print(f"  - {cid}")
    if missing > 10:
        print(f"  ... 외 {missing - 10}개")

final = clean[clean['cache_exists']].reset_index(drop=True)

out_path = Path('src/results/train_ready.csv')
out_path.parent.mkdir(parents=True, exist_ok=True)
final.to_csv(str(out_path), index=False, encoding='utf-8-sig')

n_normal = (final['label_tumor'] == 0).sum()
n_tumor  = (final['label_tumor'] == 1).sum()
n_small  = final['is_small'].sum()

print(f'학습 확정 CSV 저장 완료: {out_path}')
print(f'  Normal : {n_normal}개')
print(f'  Tumor  : {n_tumor}개')
print(f'  ≤2cm   : {n_small}개')
print(f'  비율   : 1 : {n_normal / n_tumor:.1f}')
