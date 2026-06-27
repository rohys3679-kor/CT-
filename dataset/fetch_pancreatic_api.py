# -*- coding: utf-8 -*-
"""
공공데이터포털 췌장암 영상검사 API 데이터 수집 스크립트

API: 췌장암 15년 추적 데이터 - 영상검사종류별 현황 (vdoExamByType)
출처: https://www.data.go.kr (B551172/Pancreatic15)

사용법:
    python src/preprocessing/fetch_pancreatic_api.py --key 서비스키
    python src/preprocessing/fetch_pancreatic_api.py --key 서비스키 --from-year 2005 --to-year 2023
"""

import sys
import argparse
import time
from pathlib import Path

import requests
import pandas as pd
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')

# ── 설정 ─────────────────────────────────────────────────────
BASE_URL   = 'http://apis.data.go.kr/B551172/Pancreatic15/vdoExamByType'
SAVE_DIR   = Path('src/results/api_data')
SAVE_FILE  = SAVE_DIR / 'pancreatic_vdo_exam.csv'

# 수집 대상 기관 목록 (빈 리스트면 전체)
CENTER_LIST = [
    '국립암센터',
    '서울대학교병원',
    '삼성서울병원',
    '서울아산병원',
    '연세대학교세브란스병원',
]


# ── XML 파싱 ─────────────────────────────────────────────────
def parse_xml_response(content: bytes) -> list[dict]:
    """XML 응답을 파싱하여 레코드 리스트로 반환"""
    root = ET.fromstring(content)

    # 이 API의 성공 코드는 '200' (NORMAL SERVICE)
    result_code = root.findtext('.//resultCode', '')
    result_msg  = root.findtext('.//resultMsg', '')
    if result_code and result_msg and 'NORMAL' not in result_msg.upper():
        raise RuntimeError(f'API 오류 [{result_code}]: {result_msg}')

    # XML 구조: <items><items>...</items></items> (이중 중첩)
    records = []
    for item in root.findall('.//items/items'):
        record = {child.tag: (child.text or '').strip() for child in item}
        records.append(record)
    return records


# ── 단일 페이지 요청 ──────────────────────────────────────────
def fetch_page(service_key: str, page: int, rows: int,
               center: str, from_year: int, to_year: int,
               retries: int = 5) -> tuple[list[dict], int]:
    """한 페이지 데이터를 가져오고 (레코드 리스트, 전체 건수) 반환. 502 등 오류 시 재시도."""
    params = {
        'serviceKey': service_key,
        'type'      : 'xml',
        'pageNo'    : str(page),
        'numOfRows' : str(rows),
        'fromYear'  : str(from_year),
        'toYear'    : str(to_year),
    }
    if center:
        params['centerNm'] = center

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            records     = parse_xml_response(resp.content)
            root        = ET.fromstring(resp.content)
            total_count = int(root.findtext('.//totalCount', '0') or '0')
            return records, total_count
        except requests.HTTPError as e:
            if attempt < retries:
                wait = 2 ** attempt
                print(f'    재시도 {attempt}/{retries} ({wait}초 후)... [{e}]')
                time.sleep(wait)
            else:
                raise


# ── 전체 페이지 수집 ──────────────────────────────────────────
def fetch_all(service_key: str, center: str,
              from_year: int, to_year: int,
              rows_per_page: int = 100) -> list[dict]:
    """페이지네이션을 처리하며 전체 데이터 수집"""
    all_records = []
    page = 1

    while True:
        try:
            records, total = fetch_page(
                service_key, page, rows_per_page,
                center, from_year, to_year,
            )
        except Exception as e:
            print(f'  [오류] 페이지 {page}: {e}')
            break

        all_records.extend(records)
        fetched = len(all_records)

        print(f'  페이지 {page} | {fetched}/{total}건 수집')

        if fetched >= total or not records:
            break

        page += 1
        time.sleep(0.3)  # API 과부하 방지

    return all_records


# ── 메인 ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='췌장암 영상검사 API 데이터 수집')
    parser.add_argument('--key',       required=True,  help='공공데이터포털 서비스키')
    parser.add_argument('--from-year', type=int, default=2005, help='시작 연도 (기본: 2005)')
    parser.add_argument('--to-year',   type=int, default=2023, help='종료 연도 (기본: 2023)')
    parser.add_argument('--rows',      type=int, default=100,  help='페이지당 행 수 (기본: 100)')
    parser.add_argument('--center',    default='',             help='특정 기관명 (미입력 시 전체)')
    args = parser.parse_args()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print('=' * 55)
    print('  췌장암 영상검사 API 데이터 수집')
    print(f'  기간: {args.from_year} ~ {args.to_year}')
    print(f'  기관: {args.center or "전체"}')
    print('=' * 55)

    # 기관 목록 결정
    targets = [args.center] if args.center else CENTER_LIST or ['']

    all_data = []
    for center in targets:
        label = center or '전체'
        print(f'\n[{label}] 수집 중...')
        records = fetch_all(args.key, center, args.from_year, args.to_year, args.rows)
        for r in records:
            r.setdefault('centerNm', center)
        all_data.extend(records)
        print(f'  → {len(records)}건 완료')

    if not all_data:
        print('\n수집된 데이터가 없습니다. 서비스키와 파라미터를 확인하세요.')
        sys.exit(1)

    # DataFrame 저장
    df = pd.DataFrame(all_data)
    df.to_csv(SAVE_FILE, index=False, encoding='utf-8-sig')

    print(f'\n{"=" * 55}')
    print(f'  수집 완료: 총 {len(df)}건')
    print(f'  저장 경로: {SAVE_FILE}')
    print(f'  컬럼 목록: {list(df.columns)}')
    print('=' * 55)

    # 간단 미리보기
    print('\n[데이터 미리보기]')
    print(df.head(5).to_string(index=False))


if __name__ == '__main__':
    main()
