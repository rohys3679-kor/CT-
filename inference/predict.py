"""
췌장암 판별 추론 스크립트 (단일 환자 CT → 리포트 + 시각화)

사용법:
    python src/inference/predict.py \
        --dicom_dir  data/patient_001/ \
        --seg_ckpt   src/results/checkpoints/seg_best.pth \
        --cls_ckpt   src/results/checkpoints/cls_best.pth \
        --output_dir src/results/reports/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # GUI 없는 환경 대응
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.pipeline import PancreasCancerPipeline, PredictionResult


# ── DICOM 로드 ───────────────────────────────────────────────

def load_dicom_series(dicom_dir: str):
    """
    DICOM 시리즈 폴더를 읽어 (volume, voxel_spacing) 반환
    volume: (N, H, W) float32 ndarray
    voxel_spacing: (z_mm, y_mm, x_mm)
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError('DICOM 지원을 위해 설치하세요: pip install pydicom')

    dcm_files = sorted(Path(dicom_dir).glob('*.dcm'))
    if not dcm_files:
        raise FileNotFoundError(f'DICOM 파일이 없습니다: {dicom_dir}')

    slices = [pydicom.dcmread(str(f)) for f in dcm_files]
    # SliceLocation 기준 정렬
    slices.sort(key=lambda s: float(getattr(s, 'SliceLocation', 0)))

    volume = np.stack([s.pixel_array.astype(np.float32) for s in slices])

    ds = slices[0]
    z_mm = float(getattr(ds, 'SliceThickness', 3.0))
    try:
        y_mm, x_mm = [float(v) for v in ds.PixelSpacing]
    except Exception:
        y_mm, x_mm = 0.8, 0.8
    voxel_spacing = (z_mm, y_mm, x_mm)

    return volume, voxel_spacing


# ── 시각화 ───────────────────────────────────────────────────

def _overlay(ax, img: np.ndarray, mask: np.ndarray, color: str, alpha: float = 0.4):
    """CT 슬라이스 위에 마스크 오버레이"""
    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    if mask.any():
        colored = np.zeros((*img.shape, 4))
        colored[mask > 0] = (*matplotlib.colors.to_rgb(color), alpha)
        ax.imshow(colored)


def visualize_results(
    volume: np.ndarray,
    result: PredictionResult,
    save_path: str,
    n_display: int = 6,
):
    """
    CT + 분할 오버레이 + 어텐션 가중치 + 분류 결과를 하나의 그림으로 저장
    """
    from PIL import Image

    # 표시할 슬라이스 인덱스 선택 (어텐션 가중치 상위 슬라이스 우선)
    n_slices = len(result.pancreas_mask)
    if result.slice_attention is not None:
        top_idx = np.argsort(result.slice_attention)[::-1][:n_display]
        top_idx = sorted(top_idx)
    else:
        top_idx = np.linspace(0, n_slices - 1, n_display, dtype=int).tolist()

    # 원본 볼륨 → 전처리 (표시용)
    def prep(img):
        pil = Image.fromarray(img.astype(np.uint8) if img.max() > 1 else (img * 255).astype(np.uint8))
        pil = pil.resize((224, 224), Image.BILINEAR)
        arr = np.array(pil, dtype=np.float32)
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / rng if rng > 0 else arr

    fig, axes = plt.subplots(2, n_display, figsize=(4 * n_display, 8))
    fig.patch.set_facecolor('#1a1a2e')

    for col, idx in enumerate(top_idx):
        img = prep(volume[idx] if idx < len(volume) else volume[-1])

        # 위 행: 췌장(녹색) + 종양(빨강) 오버레이
        ax_top = axes[0][col]
        _overlay(ax_top, img, result.pancreas_mask[idx], 'lime')
        if result.has_tumor:
            _overlay(ax_top, img, result.tumor_mask[idx], 'red', alpha=0.6)
        attn_val = f'{result.slice_attention[idx]:.3f}' if result.slice_attention is not None else ''
        ax_top.set_title(f'슬라이스 {idx}\n어텐션: {attn_val}', color='white', fontsize=9)
        ax_top.axis('off')

        # 아래 행: 종양 마스크만
        ax_bot = axes[1][col]
        ax_bot.imshow(img, cmap='gray', vmin=0, vmax=1)
        if result.has_tumor:
            _overlay(ax_bot, img, result.tumor_mask[idx], 'yellow', alpha=0.5)
        ax_bot.set_title('종양 영역', color='white', fontsize=9)
        ax_bot.axis('off')

    # 범례
    patches = [
        mpatches.Patch(color='lime',   label='췌장'),
        mpatches.Patch(color='red',    label='종양'),
        mpatches.Patch(color='yellow', label='종양(단독)'),
    ]
    fig.legend(handles=patches, loc='upper right', facecolor='#1a1a2e', labelcolor='white', fontsize=9)

    # 분류 결과 텍스트
    color_map = {'Normal': 'lime', 'Benign': 'yellow', 'Malignant': 'red'}
    cls_color = color_map.get(result.classification, 'white')
    title = (
        f'분류: {result.classification}  (신뢰도: {result.confidence * 100:.1f}%  '
        f'불확실성: {result.uncertainty:.3f})'
    )
    if result.has_tumor:
        title += (
            f'\n직경: {result.tumor_diameter_cm:.2f}cm  '
            f'부피: {result.tumor_volume_cm3:.2f}cm³  '
            f'T-Stage: {result.t_stage}'
        )
        if result.early_suspicious:
            title += '  ★ Early Suspicious'
    fig.suptitle(title, color=cls_color, fontsize=12, fontweight='bold', y=1.01)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f'시각화 저장 완료: {save_path}')


# ── 메인 ─────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='췌장암 조기 판별 추론')
    parser.add_argument('--dicom_dir',  required=True,  help='환자 DICOM 폴더 경로')
    parser.add_argument('--seg_ckpt',   default=None,   help='분할 모델 체크포인트 (.pth)')
    parser.add_argument('--cls_ckpt',   default=None,   help='분류 모델 체크포인트 (.pth)')
    parser.add_argument('--output_dir', default='src/results/reports', help='결과 저장 폴더')
    parser.add_argument('--num_slices', type=int,   default=32)
    parser.add_argument('--mc_samples', type=int,   default=20, help='MC Dropout 샘플 수')
    parser.add_argument('--threshold',  type=float, default=0.5, help='분할 임계값')
    return parser.parse_args()


def main():
    args = parse_args()

    print('CT 데이터 로드 중...')
    volume, voxel_spacing = load_dicom_series(args.dicom_dir)
    print(f'볼륨 shape: {volume.shape}  복셀 간격: {voxel_spacing}')

    pipeline = PancreasCancerPipeline(
        seg_ckpt      = args.seg_ckpt,
        cls_ckpt      = args.cls_ckpt,
        seg_threshold = args.threshold,
        mc_samples    = args.mc_samples,
        num_slices    = args.num_slices,
    )

    print('추론 중...')
    result = pipeline.predict(volume, voxel_spacing=voxel_spacing)

    # 리포트 출력
    print(result.report())

    # 시각화 저장
    patient_id = Path(args.dicom_dir).name
    output_dir = Path(args.output_dir)
    visualize_results(
        volume    = volume,
        result    = result,
        save_path = str(output_dir / f'{patient_id}_result.png'),
    )

    # 리포트 텍스트 저장
    report_path = output_dir / f'{patient_id}_report.txt'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(result.report(), encoding='utf-8')
    print(f'리포트 저장 완료: {report_path}')


if __name__ == '__main__':
    main()
