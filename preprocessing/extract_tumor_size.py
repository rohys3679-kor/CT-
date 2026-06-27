# -*- coding: utf-8 -*-
"""
PanTS Tumor 크기 라벨 추출 스크립트

LabelTr/{case_id}/segmentations/pancreatic_lesion.nii.gz 에서
종양 최대 직경(mm)을 계산하고 CSV로 저장.

실제 PanTS 경로 구조:
  ImageTr/{case_id}/ct.nii.gz
  LabelTr/{case_id}/segmentations/pancreatic_lesion.nii.gz
  LabelTr/{case_id}/combined_labels.nii.gz

사용법:
    python src/preprocessing/extract_tumor_size.py
"""

import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.stdout.reconfigure(encoding='utf-8')

import nibabel as nib
import numpy as np
import pandas as pd

DATA_DIR    = Path('D:/PanTS 데이터/PanTs/data')
LABEL_DIR   = DATA_DIR / 'LabelTr'
OUT_CSV     = Path('src/results/tumor_size_audit.csv')
MAX_WORKERS = 4


def get_tumor_diameter_mm(mask_path: Path) -> tuple[float, str]:
    """bounding box 대각선으로 최대 직경(mm) 계산. (diameter, status) 반환"""
    mask = nib.load(str(mask_path))
    data = mask.get_fdata(dtype=np.float32)
    voxel_spacing = np.array(mask.header.get_zooms()[:3])

    tumor_voxels = np.argwhere(data > 0)
    if len(tumor_voxels) == 0:
        return 0.0, 'EMPTY_MASK'

    coords_mm = tumor_voxels * voxel_spacing
    diameter = float(np.linalg.norm(
        coords_mm.max(axis=0) - coords_mm.min(axis=0)
    ))
    return diameter, 'OK'


def process_case(case_dir: Path) -> dict:
    case_id   = case_dir.name
    mask_path = case_dir / 'segmentations' / 'pancreatic_lesion.nii.gz'

    result = {
        'case_id':     case_id,
        'mask_exists': False,
        'diameter_mm': 0.0,
        'is_small':    False,
        'status':      'NO_MASK'
    }

    if not mask_path.exists():
        return result

    result['mask_exists'] = True
    try:
        diameter, status = get_tumor_diameter_mm(mask_path)
        result['diameter_mm'] = round(diameter, 1)
        result['is_small']    = (0 < diameter <= 20.0)
        result['status']      = status
    except Exception as e:
        result['status'] = f'ERR: {e}'

    return result


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(LABEL_DIR.iterdir())
    total = len(case_dirs)
    print(f'PanTS LabelTr 케이스: {total}개\n')

    records, done = [], 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_case, d): d for d in case_dirs}
        for future in as_completed(futures):
            records.append(future.result())
            done += 1
            if done % 500 == 0 or done == total:
                elapsed = time.time() - t0
                remain  = (total - done) / max(done / elapsed, 1)
                print(f'  [{done}/{total}] 남은시간 {remain/60:.1f}분')

    df = pd.DataFrame(records).sort_values('case_id').reset_index(drop=True)

    # metadata 연계
    meta = pd.read_excel(DATA_DIR / 'metadata.xlsx')
    meta = meta.rename(columns={'PanTS ID': 'case_id', 'tumor?': 'label_tumor'})
    df = df.merge(meta[['case_id', 'label_tumor']], on='case_id', how='left')

    # 요약
    has_tumor = (df['diameter_mm'] > 0).sum()
    is_small  = df['is_small'].sum()
    print(f'\n{"="*50}')
    print(f'  종양 검출     : {has_tumor}개')
    print(f'  소종양 ≤2cm   : {is_small}개')
    print(f'  오류          : {(~df["status"].isin(["OK","EMPTY_MASK","NO_MASK"])).sum()}개')
    if has_tumor > 0:
        sizes = df[df['diameter_mm'] > 0]['diameter_mm']
        print(f'  직경 분포     : 중앙값 {sizes.median():.1f}mm | '
              f'최소 {sizes.min():.1f}mm | 최대 {sizes.max():.1f}mm')
    print(f'{"="*50}')

    df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    print(f'  저장 완료: {OUT_CSV}')


if __name__ == '__main__':
    main()
