"""빠진 과거 재무제표를 최근 분기부터 거꾸로 받습니다 (OpenDART fnlttSinglAcntAll).

사용 예:
    python dart_backfill.py                       # 2024년 2분기부터 2016년 1분기까지 거꾸로
    python dart_backfill.py --from 2023Q2         # 2023년 2분기부터 이어서

호출 방식은 dart_valuation.py 와 같습니다: 호출 간격 0.15초 이상, 받은 응답은 캐시에 저장, 회사 8곳을 동시에,
하루 상한(기본 19,000건)에 닿으면 멈춥니다. 다음 날 같은 명령을 다시 실행하면 캐시에 있는 것은 건너뛰고 이어서 받습니다.

결과: data/raw/dart/backfill/financials_<분기>.csv  (분기 하나를 끝까지 받았을 때만 저장)
받는 동안에는 기존 financials_pit.csv 와 valuation_daily.csv 를 건드리지 않습니다.

받은 분기를 정리본에 합치기 (OpenDART 를 호출하지 않고 캐시만 읽습니다):
    python dart_backfill.py --merge
    - financials_pit.csv  : 기존 내용 + 새로 받은 분기 (+ 받다 만 분기 가운데 캐시에 있는 회사)
    - valuation_daily.csv : 재무 자료가 있는 가장 이른 분기의 두 달 뒤부터 다시 계산
    - 고치기 전 파일은 data/raw/dart/backfill/backup_<날짜>/ 에 복사해 둡니다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date

import pandas as pd

import dart_valuation as dv
from dart_common import CACHE_DIR, DART_DIR, DEFAULT_MAX_CALLS_PER_DAY, DartClient, kst_today

OUT_DIR = DART_DIR / "backfill"
UNIVERSE_START, UNIVERSE_END = date(2022, 1, 1), date(2026, 11, 30)  # 이 기간에 거래된 종목까지 대상에 넣습니다 (상장폐지 종목 포함)
# 최근 분기부터 거꾸로. 2024년 3분기 이후는 이미 받아 두었습니다. 시세 자료가 2016년부터 있어 2016년 1분기까지 내려갑니다.
QUARTERS = ["2024Q2", "2024Q1"] + [f"{y}Q{q}" for y in range(2023, 2015, -1) for q in (4, 3, 2, 1)]


def quarter_window(label: str) -> tuple[date, date]:
    """'2024Q2' 같은 이름을 그 분기의 첫날과 마지막 날로 바꿉니다."""
    year, q = int(label[:4]), int(label[5])
    return date(year, 3 * q - 2, 1), dv.month_end(year, 3 * q)


def reports_ending_in(lo: date, hi: date):
    """기간 말이 lo~hi 에 드는 (사업연도, 보고서코드)만 돌려주는 함수를 만듭니다 (결산월이 12월이 아닌 회사도 맞게 고릅니다)."""

    def pick(acc_mt: int, _start: date, _end: date) -> list[tuple[int, str]]:
        return sorted((y, c) for y in range(lo.year - 1, hi.year + 1) for c in dv.REPORTS if lo <= dv.period_end(y, c, acc_mt) <= hi)

    return pick


class CacheOnlyClient:
    """캐시에 있는 응답만 돌려주는 가짜 클라이언트. OpenDART 를 호출하지 않습니다 (없으면 빈 응답)."""

    calls_today = 0

    def get_json(self, endpoint: str, params: dict[str, str], cache_empty: bool = True) -> dict:
        key = "_".join(f"{v}" for _, v in sorted(params.items()))  # DartClient.get_json 과 같은 파일 이름 규칙
        cache_file = CACHE_DIR / endpoint.replace(".json", "") / f"{key}.json"
        return json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}


BASE_COLS = ["bsns_year", "reprt_code", "fs_div", "rcept_no", "rcept_dt", "equity_owners", "currency", "ni_cum", "ni_cum_prev",
             "stock_code", "corp_code", "period_end"]


def merge(end: date | None = None) -> int:
    """새로 받은 분기를 financials_pit.csv 에 합치고 valuation_daily.csv 를 다시 계산합니다. 네트워크를 쓰지 않습니다.

    end 를 주면 PER·PBR 을 그 날짜까지 만듭니다(기본: UNIVERSE_END). dart_update.py 가 받은 최근 보고서(financials_update_*.csv)도 함께 넣습니다.
    """
    end = end or UNIVERSE_END
    done = [q for q in QUARTERS if (OUT_DIR / f"financials_{q}.csv").exists()]
    if not done:
        print("합칠 분기가 없습니다.")
        return 1
    frames = [pd.read_csv(dv.FIN_FILE, dtype=str)[BASE_COLS]] + [pd.read_csv(OUT_DIR / f"financials_{q}.csv", dtype=str)[BASE_COLS] for q in done]
    # 받다 만 다음 분기: 캐시에 있는 회사만 넣습니다. 그 분기의 사업보고서는 바로 뒤 해 분기 보고서의 '최근 4분기 순이익' 계산에 쓰입니다.
    rest = QUARTERS[QUARTERS.index(done[-1]) + 1:]
    partial = None
    if rest:
        lo, hi = quarter_window(rest[0])
        dv.needed_reports = reports_ending_in(lo, hi)
        partial, _ = dv.fetch_financials(CacheOnlyClient(), min(UNIVERSE_START, date(lo.year, 1, 1)), UNIVERSE_END, workers=8)
        if not partial.empty:
            frames.append(partial.astype(str).replace({"None": "", "nan": ""})[BASE_COLS])
    for path in sorted(OUT_DIR.glob("financials_update_*.csv")):  # 최근 날짜까지 이어 받은 보고서
        if path.stat().st_size > 5:
            extra = pd.read_csv(path, dtype=str)
            if len(extra):
                frames.append(extra[BASE_COLS])
    fin = pd.concat(frames, ignore_index=True).drop_duplicates(["stock_code", "bsns_year", "reprt_code"], keep="first")
    fin = dv.add_ttm(fin)

    first_lo, _ = quarter_window(done[-1])
    start = date(first_lo.year + (first_lo.month + 4) // 12, (first_lo.month + 4) % 12 + 1, 1)  # 가장 이른 분기 말의 두 달 뒤 첫날 (공시 기한 45일 뒤)
    backup = OUT_DIR / (f"backup_{kst_today():%Y%m%d}" + ("" if end == UNIVERSE_END else f"_to{end:%Y%m%d}"))
    backup.mkdir(parents=True, exist_ok=True)
    for path in (dv.FIN_FILE, dv.OUT_FILE):
        if path.exists() and not (backup / path.name).exists():
            shutil.copy2(path, backup / path.name)
    px = dv.load_market_cap(start, end)
    fin = dv.mark_unit_suspect(fin, px)
    fin.to_csv(dv.FIN_FILE, index=False, encoding="utf-8-sig")
    n_partial = 0 if partial is None else len(partial)
    print(f"저장: {dv.FIN_FILE} ({len(fin):,}건, 끝까지 받은 분기 {done[-1]}~{done[0]}, 받다 만 {rest[0] if rest else '-'} 에서 {n_partial:,}건, "
          f"단위 오류로 표시한 공시 {int(fin['unit_suspect'].sum())}건)")
    val = dv.build_valuation(px, fin)
    val.to_csv(dv.OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"저장: {dv.OUT_FILE} ({len(val):,}행, {val['BAS_DD'].min()}~{val['BAS_DD'].max()}, "
          f"PER 있음 {val['PER'].notna().mean():.0%}, PBR 있음 {val['PBR'].notna().mean():.0%})")
    print(f"고치기 전 파일: {backup}")
    return 0


def main() -> int:
    """분기를 하나씩 거꾸로 받아 분기별 CSV로 저장합니다."""
    parser = argparse.ArgumentParser(description="빠진 과거 재무제표를 거꾸로 받기")
    parser.add_argument("--from", dest="first", default=QUARTERS[0], choices=QUARTERS, help="이 분기부터 거꾸로 받습니다")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS_PER_DAY, help="오늘 호출 상한")
    parser.add_argument("--workers", type=int, default=8, help="동시에 받는 회사 수 (기본 8)")
    parser.add_argument("--merge", action="store_true", help="받지 않고, 받은 분기를 정리본 CSV에 합칩니다 (호출 없음)")
    args = parser.parse_args()
    if args.merge:
        return merge()

    client = DartClient(args.max_calls)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label in QUARTERS[QUARTERS.index(args.first):]:
        lo, hi = quarter_window(label)
        print(f"[{label}] 기간 말 {lo}~{hi} 보고서 받는 중 (오늘 호출 {client.calls_today:,}건)", flush=True)
        dv.needed_reports = reports_ending_in(lo, hi)  # 이번 분기 보고서만 받도록 바꿔 끼웁니다
        # 2022년보다 앞선 분기는 그 해 첫날부터 거래된 종목까지 대상에 넣습니다 (그 뒤 상장폐지된 회사 포함).
        fin, complete = dv.fetch_financials(client, min(UNIVERSE_START, date(lo.year, 1, 1)), UNIVERSE_END, args.workers)
        if not complete:
            print(f"[{label}] 하루 상한에 닿아 멈췄습니다. 한국 날짜가 바뀐 뒤 `python dart_backfill.py --from {label}` 로 이어서 받으세요.", flush=True)
            return 2
        out = OUT_DIR / f"financials_{label}.csv"
        fin.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[{label}] 저장: {out} ({len(fin):,}건, 오늘 호출 {client.calls_today:,}건)", flush=True)
    print("모든 분기를 받았습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
