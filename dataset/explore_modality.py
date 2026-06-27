# -*- coding: utf-8 -*-
"""
췌장암 영상검사 이력 / 모달리티 탐색 스크립트

수집된 API 데이터(pancreatic_vdo_exam.csv)를 바탕으로
검사 이력과 모달리티 분포를 분석하고 시각화한다.

사용법:
    python src/dataset/explore_modality.py
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

sys.stdout.reconfigure(encoding='utf-8')

# ── 경로 ────────────────────────────────────────────────────
DATA_PATH = Path('src/results/api_data/pancreatic_vdo_exam.csv')
OUT_DIR   = Path('src/results/api_data/plots')

# ── 한글 폰트 설정 ───────────────────────────────────────────
def set_korean_font():
    candidates = ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans']
    available  = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            matplotlib.rc('font', family=font)
            break
    matplotlib.rcParams['axes.unicode_minus'] = False

set_korean_font()

MODALITY_ORDER  = ['CT', 'MRI', 'PET/CT', 'PET', 'ERCP', 'EUS', '초음파']
MODALITY_COLORS = {
    'CT'    : '#4C72B0',
    'MRI'   : '#DD8452',
    'PET/CT': '#55A868',
    'PET'   : '#C44E52',
    'ERCP'  : '#8172B2',
    'EUS'   : '#937860',
    '초음파'  : '#DA8BC3',
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
    df['ncsNmvl']      = pd.to_numeric(df['ncsNmvl'],      errors='coerce').fillna(0).astype(int)
    df['ptCntNmvl']    = pd.to_numeric(df['ptCntNmvl'],    errors='coerce').fillna(0).astype(int)
    df['wholPtCntDnmvl'] = pd.to_numeric(df['wholPtCntDnmvl'], errors='coerce').fillna(0).astype(int)
    df['critYr']       = pd.to_numeric(df['critYr'],       errors='coerce')
    df['ptAge']        = pd.to_numeric(df['ptAge'],        errors='coerce')
    df['연령대']        = (df['ptAge'] // 10 * 10).astype('Int64').astype(str) + '대'
    return df


# ── 분석 1: 모달리티별 전체 검사 건수 ─────────────────────────
def plot_modality_total(df: pd.DataFrame, ax: plt.Axes):
    agg = df.groupby('statsTrgtNm')['ncsNmvl'].sum().sort_values(ascending=False)
    colors = [MODALITY_COLORS.get(m, '#999999') for m in agg.index]
    bars = ax.bar(agg.index, agg.values, color=colors, edgecolor='white', linewidth=0.5)
    ax.bar_label(bars, fmt='%,.0f', fontsize=8, padding=3)
    ax.set_title('모달리티별 총 영상검사 건수', fontsize=12, fontweight='bold')
    ax.set_xlabel('영상검사 종류')
    ax.set_ylabel('검사 건수')
    ax.tick_params(axis='x', rotation=30)


# ── 분석 2: 연도별 모달리티 추이 ──────────────────────────────
def plot_modality_trend(df: pd.DataFrame, ax: plt.Axes):
    pivot = (df.groupby(['critYr', 'statsTrgtNm'])['ncsNmvl']
               .sum()
               .unstack(fill_value=0))
    # 주요 모달리티만 표시
    main = [m for m in MODALITY_ORDER if m in pivot.columns]
    for m in main:
        color = MODALITY_COLORS.get(m, '#999999')
        ax.plot(pivot.index, pivot[m], marker='o', markersize=4,
                label=m, color=color, linewidth=2)
    ax.set_title('연도별 모달리티 추이', fontsize=12, fontweight='bold')
    ax.set_xlabel('연도')
    ax.set_ylabel('검사 건수')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(axis='y', alpha=0.3)


# ── 분석 3: 연령대별 모달리티 분포 ───────────────────────────
def plot_age_modality(df: pd.DataFrame, ax: plt.Axes):
    pivot = (df.groupby(['연령대', 'statsTrgtNm'])['ptCntNmvl']
               .sum()
               .unstack(fill_value=0))
    main   = [m for m in MODALITY_ORDER if m in pivot.columns]
    colors = [MODALITY_COLORS.get(m, '#999999') for m in main]
    pivot[main].plot(kind='bar', ax=ax, color=colors,
                     edgecolor='white', linewidth=0.3, width=0.75)
    ax.set_title('연령대별 영상검사 환자 수', fontsize=12, fontweight='bold')
    ax.set_xlabel('연령대')
    ax.set_ylabel('환자 수')
    ax.tick_params(axis='x', rotation=30)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(axis='y', alpha=0.3)


# ── 분석 4: 성별 모달리티 비율 ───────────────────────────────
def plot_sex_modality(df: pd.DataFrame, ax: plt.Axes):
    agg = (df.groupby(['ptSexCd', 'statsTrgtNm'])['ptCntNmvl']
             .sum()
             .unstack(fill_value=0))
    main   = [m for m in MODALITY_ORDER if m in agg.columns]
    colors = [MODALITY_COLORS.get(m, '#999999') for m in main]
    agg[main].plot(kind='bar', ax=ax, color=colors,
                   edgecolor='white', linewidth=0.3, width=0.6)
    ax.set_title('성별 영상검사 환자 수', fontsize=12, fontweight='bold')
    ax.set_xlabel('성별 (F=여성, M=남성)')
    ax.set_ylabel('환자 수')
    ax.tick_params(axis='x', rotation=0)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)


# ── 텍스트 요약 출력 ──────────────────────────────────────────
def print_summary(df: pd.DataFrame):
    print('\n' + '=' * 55)
    print('  영상검사 이력 / 모달리티 탐색 요약')
    print('=' * 55)

    print(f'\n■ 수집 기간  : {int(df["critYr"].min())} ~ {int(df["critYr"].max())}년')
    print(f'■ 총 레코드  : {len(df):,}건')
    print(f'■ 환자 연령  : {int(df["ptAge"].min())} ~ {int(df["ptAge"].max())}세')

    print('\n■ 모달리티별 검사 건수 (상위 순)')
    mod_sum = df.groupby('statsTrgtNm')['ncsNmvl'].sum().sort_values(ascending=False)
    total   = mod_sum.sum()
    for mod, cnt in mod_sum.items():
        print(f'   {mod:<10}: {cnt:>6,}건  ({cnt/total*100:.1f}%)')

    print('\n■ 연도별 총 검사 건수')
    yr_sum = df.groupby('critYr')['ncsNmvl'].sum()
    for yr, cnt in yr_sum.items():
        bar = '█' * int(cnt / yr_sum.max() * 30)
        print(f'   {int(yr)}: {bar:<30} {cnt:,}')

    print('\n■ 성별 환자 수')
    sex_sum = df.groupby('ptSexCd')['ptCntNmvl'].sum()
    for sex, cnt in sex_sum.items():
        label = '여성' if sex == 'F' else '남성'
        print(f'   {label}: {cnt:,}명')

    print()


# ── 메인 ─────────────────────────────────────────────────────
def main():
    if not DATA_PATH.exists():
        print(f'[오류] 데이터 파일이 없습니다: {DATA_PATH}')
        print('먼저 fetch_pancreatic_api.py를 실행하세요.')
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    print_summary(df)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('췌장암 영상검사 이력 / 모달리티 탐색\n(국립암센터, 공공데이터포털)',
                 fontsize=14, fontweight='bold', y=1.01)

    plot_modality_total(df, axes[0, 0])
    plot_modality_trend(df, axes[0, 1])
    plot_age_modality  (df, axes[1, 0])
    plot_sex_modality  (df, axes[1, 1])

    plt.tight_layout()
    out_path = OUT_DIR / 'modality_exploration.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'■ 시각화 저장: {out_path}')

    plt.show()


if __name__ == '__main__':
    main()
