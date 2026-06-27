# -*- coding: utf-8 -*-
"""
MSD Task07 Pancreas → NumPy 전처리 캐시 생성 스크립트

PanTS 파이프라인과 동일한 포맷 (32, 3, 160, 160) uint8 로 저장한다.

레이블 규칙:
  label 2 (tumor) 존재  → Tumor   (class 1)
  label 1만 존재        → Normal  (class 0, 췌장 있으나 종양 없음)

슬라이스 전략:
  label > 0 인 z 범위(췌장 영역)를 찾아 그 안에서 32슬라이스를 균등 샘플링.
  전체 볼륨이 아닌 췌장 관심 영역에 집중하여 분류 성능 향상.

사용법:
    # 1) 다운로드 (최초 1회, ~11GB)
    pip install gdown
    gdown "https://drive.google.com/uc?id=1YZQFSonulXuagMIfbJkZeTFJ6qEUuUxL" -o D:/MSD/Task07_Pancreas.tar
    tar -xf D:/MSD/Task07_Pancreas.tar -C D:/MSD/

    # 2) 전처리 실행
    python src/preprocessing/preprocess_msd_task07.py
"""

import sys
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from dataset.ct_dataset import multi_window

# ── 경로 설정 ────────────────────────────────────────────────
MSD_DIR   = Path('D:/MSD/Task07_Pancreas/Task07_Pancreas')
CACHE_DIR = MSD_DIR / 'cache'
META_CSV  = MSD_DIR / 'metadata_msd.csv'

NUM_SLICES  = 32
IMAGE_SIZE  = (160, 160)
MAX_WORKERS = 4
MARGIN_Z    = 10   # 췌장 영역 상하 여유 슬라이스 수
# ────────────────────────────────────────────────────────────


def find_pancreas_range(label_vol: np.ndarray) -> tuple[int, int]:
    """label > 0 인 z 슬라이스 범위를 반환. 없으면 전체 범위."""
    z_has_pancreas = np.any(label_vol > 0, axis=(0, 1))
    indices = np.where(z_has_pancreas)[0]
    if len(indices) == 0:
        return 0, label_vol.shape[2] - 1
    z_min = max(0, int(indices[0])  - MARGIN_Z)
    z_max = min(label_vol.shape[2] - 1, int(indices[-1]) + MARGIN_Z)
    return z_min, z_max


def has_tumor(label_vol: np.ndarray) -> bool:
    """label 2(tumor)가 하나라도 있으면 True"""
    return bool(np.any(label_vol == 2))


def process_case(ct_path: Path, label_path: Path,
                 cache_dir: Path) -> dict | None:
    """
    CT + label → NumPy 캐시 저장 후 메타데이터 반환.
    label이 없으면 (imagesTs) None 반환.
    """
    case_id = ct_path.name.replace('.nii.gz', '')
    out_path = cache_dir / f'{case_id}.npy'

    result = {'case_id': case_id, 'status': 'OK', 'label': -1}

    if out_path.exists():
        # 기존 캐시가 있으면 레이블만 재계산
        if label_path and label_path.exists():
            import nibabel as nib
            lbl_vol = nib.load(str(label_path)).get_fdata(dtype=np.float32)
            result['label'] = 1 if has_tumor(lbl_vol) else 0
        result['status'] = 'SKIP'
        return result

    try:
        import nibabel as nib

        ct_img  = nib.load(str(ct_path))
        ct_vol  = ct_img.get_fdata(dtype=np.float32)   # (X, Y, Z)

        # 레이블 로딩 및 클래스 결정
        if label_path and label_path.exists():
            lbl_vol = nib.load(str(label_path)).get_fdata(dtype=np.float32)
            cls = 1 if has_tumor(lbl_vol) else 0
            z_min, z_max = find_pancreas_range(lbl_vol)
        else:
            lbl_vol = None
            cls = -1   # 테스트셋 (레이블 없음)
            z_min, z_max = 0, ct_vol.shape[2] - 1

        # 췌장 영역 내 균등 샘플링
        z_range = max(z_max - z_min + 1, NUM_SLICES)
        indices = np.linspace(z_min, z_max, NUM_SLICES, dtype=int)
        indices = np.clip(indices, 0, ct_vol.shape[2] - 1)

        slices_out = []
        for idx in indices:
            hu_slice = ct_vol[:, :, idx]
            arr_3ch  = multi_window(hu_slice)   # (3, H, W) float32 [0, 1]
            channels = []
            for c in range(3):
                ch = Image.fromarray((arr_3ch[c] * 255).astype(np.uint8))
                ch = ch.resize(IMAGE_SIZE, Image.BILINEAR)
                channels.append(np.array(ch, dtype=np.uint8))
            slices_out.append(np.stack(channels, axis=0))   # (3, H, W)

        volume_arr = np.stack(slices_out, axis=0)           # (32, 3, H, W)
        np.save(str(out_path), volume_arr)

        result['label']  = cls
        result['z_min']  = int(z_min)
        result['z_max']  = int(z_max)
        result['z_total'] = int(ct_vol.shape[2])

    except Exception as e:
        result['status'] = f'ERR: {e}'

    return result


def main():
    import pandas as pd

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not MSD_DIR.exists():
        print(f'[오류] MSD 경로가 없습니다: {MSD_DIR}')
        print('먼저 데이터를 다운로드하세요:')
        print('  gdown "https://drive.google.com/uc?id=1YZQFSonulXuagMIfbJkZeTFJ6qEUuUxL" -o D:/MSD/Task07_Pancreas.tar')
        print('  tar -xf D:/MSD/Task07_Pancreas.tar -C D:/MSD/')
        return

    # dataset.json에서 파일 목록 로딩
    ds_json = MSD_DIR / 'dataset.json'
    with open(ds_json, encoding='utf-8') as f:
        ds_info = json.load(f)

    images_tr = sorted((MSD_DIR / 'imagesTr').glob('*.nii.gz'))
    images_ts = sorted((MSD_DIR / 'imagesTs').glob('*.nii.gz'))

    # 학습셋: CT + 레이블 쌍
    tr_pairs = [
        (p, MSD_DIR / 'labelsTr' / p.name)
        for p in images_tr
    ]
    # 테스트셋: 레이블 없음
    ts_pairs = [(p, None) for p in images_ts]

    all_pairs = tr_pairs + ts_pairs
    total = len(all_pairs)

    print('=' * 55)
    print('  MSD Task07 Pancreas 전처리')
    print(f'  학습: {len(tr_pairs)}개 | 테스트: {len(ts_pairs)}개')
    print(f'  캐시: {CACHE_DIR}')
    print(f'  슬라이스: {NUM_SLICES}장 | 크기: {IMAGE_SIZE}')
    print('=' * 55)
    print()

    records = []
    done = skipped = errors = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_case, ct, lbl, CACHE_DIR): (ct, lbl)
            for ct, lbl in all_pairs
        }
        for future in as_completed(futures):
            res = future.result()
            done += 1
            if res['status'] == 'SKIP':
                skipped += 1
            elif res['status'].startswith('ERR'):
                errors += 1
                print(f'  [오류] {res["case_id"]}: {res["status"]}')
            if res:
                records.append(res)

            if done % 20 == 0 or done == total:
                elapsed = time.time() - t0
                rate    = done / max(elapsed, 1)
                remain  = (total - done) / rate if rate > 0 else 0
                print(f'  [{done}/{total}] 완료 {done-skipped-errors}개 | '
                      f'스킵 {skipped}개 | 오류 {errors}개 | '
                      f'남은시간 {remain/60:.1f}분')

    # 레이블 있는 케이스만 메타데이터 저장
    df = pd.DataFrame(records)
    df_labeled = df[df['label'] >= 0].copy()

    n_normal = (df_labeled['label'] == 0).sum()
    n_tumor  = (df_labeled['label'] == 1).sum()

    df_labeled.to_csv(META_CSV, index=False, encoding='utf-8-sig')

    elapsed = time.time() - t0
    print()
    print('=' * 55)
    print(f'  전처리 완료! 소요: {elapsed/60:.1f}분')
    print(f'  Normal: {n_normal}개 | Tumor: {n_tumor}개')
    print(f'  메타데이터: {META_CSV}')
    cache_files = list(CACHE_DIR.glob('*.npy'))
    total_gb = sum(f.stat().st_size for f in cache_files) / 1024**3
    print(f'  캐시: {len(cache_files)}개 | 용량: {total_gb:.1f} GB')
    print('=' * 55)


if __name__ == '__main__':
    main()
