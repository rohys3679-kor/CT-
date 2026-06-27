# -*- coding: utf-8 -*-
"""
PanTS NIfTI → NumPy 전처리 캐시 생성 스크립트 (1회 실행)

NIfTI 로딩 + HU 윈도잉 + 리사이즈를 미리 수행하여
학습 속도를 10배 이상 향상시킵니다.

사용법:
    python src/preprocessing/preprocess_pants.py
"""

import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
import openpyxl

from dataset.ct_dataset import multi_window

# ── 설정 ────────────────────────────────────────────────────
DATA_DIR      = 'D:/PanTS 데이터/PanTs/data'
METADATA_PATH = 'D:/PanTS 데이터/PanTs/data/metadata.xlsx'
CACHE_DIR     = 'D:/PanTS 데이터/PanTs/data/cache'   # 캐시 저장 위치

NUM_SLICES    = 32
IMAGE_SIZE    = (160, 160)   # 224→160으로 축소 (CNN 속도 2배↑, 정확도 거의 동일)
MAX_WORKERS   = 4            # 병렬 처리 스레드 수
# ────────────────────────────────────────────────────────────


def load_metadata(path: str) -> dict:
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(max_row=1))]
    meta = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(headers, row))
        pid = d.get('PanTS ID')
        if pid:
            meta[pid] = d
    wb.close()
    return meta


def process_patient(patient_dir: Path, cache_dir: Path) -> str:
    """환자 1명: NIfTI → (NUM_SLICES, 3, H, W) uint8 ndarray로 캐시"""
    pid = patient_dir.name
    out_path = cache_dir / f'{pid}.npy'

    if out_path.exists():
        return f'SKIP {pid}'

    nii_path = patient_dir / 'ct.nii.gz'
    if not nii_path.exists():
        return f'MISS {pid}'

    try:
        import nibabel as nib
        img    = nib.load(str(nii_path))
        volume = img.get_fdata(dtype=np.float32)   # (X, Y, Z)

        z = volume.shape[2]
        indices = np.linspace(0, z - 1, NUM_SLICES, dtype=int)

        slices_out = []
        for idx in indices:
            hu_slice = volume[:, :, idx]
            arr_3ch  = multi_window(hu_slice)   # (3, H, W) float32 [0,1]
            channels = []
            for c in range(3):
                ch = Image.fromarray((arr_3ch[c] * 255).astype(np.uint8))
                ch = ch.resize(IMAGE_SIZE, Image.BILINEAR)
                channels.append(np.array(ch, dtype=np.uint8))
            slices_out.append(np.stack(channels, axis=0))   # (3, H, W)

        volume_arr = np.stack(slices_out, axis=0)  # (S, 3, H, W) uint8
        np.save(str(out_path), volume_arr)
        return f'OK   {pid}'

    except Exception as e:
        return f'ERR  {pid}: {e}'


def main():
    cache_dir = Path(CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(METADATA_PATH)
    print(f'전체 환자: {len(meta)}명')
    print(f'캐시 디렉토리: {cache_dir}')
    print(f'이미지 크기: {IMAGE_SIZE}, 슬라이스: {NUM_SLICES}장')
    print(f'병렬 스레드: {MAX_WORKERS}개')
    print()

    # Train + Test 모두 처리
    all_dirs = []
    for split in ['ImageTr', 'ImageTe']:
        split_dir = Path(DATA_DIR) / split
        if split_dir.exists():
            all_dirs.extend(sorted(split_dir.iterdir()))

    total   = len(all_dirs)
    done    = 0
    skipped = 0
    errors  = 0
    t0      = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_patient, d, cache_dir): d for d in all_dirs}

        for future in as_completed(futures):
            result = future.result()
            done  += 1
            if result.startswith('SKIP'):
                skipped += 1
            elif result.startswith('ERR'):
                errors  += 1
                print(result)

            if done % 100 == 0 or done == total:
                elapsed = time.time() - t0
                rate    = done / elapsed
                remain  = (total - done) / rate if rate > 0 else 0
                print(f'[{done}/{total}] 완료 {done-skipped-errors}개 | '
                      f'스킵 {skipped}개 | 오류 {errors}개 | '
                      f'속도 {rate:.1f}명/초 | 남은시간 {remain/60:.1f}분')

    elapsed = time.time() - t0
    print()
    print(f'전처리 완료! 총 소요: {elapsed/60:.1f}분')

    # 캐시 용량 확인
    cache_files = list(cache_dir.glob('*.npy'))
    total_mb    = sum(f.stat().st_size for f in cache_files) / 1024 / 1024
    print(f'캐시 파일: {len(cache_files)}개 | 총 용량: {total_mb/1024:.1f} GB')


if __name__ == '__main__':
    main()
