"""(a) 종목별 업종코드 매핑: OpenDART 기업개황(company.json)의 induty_code 를 종목에 붙입니다.

사용 예:
    python dart_industry.py

결과: data/raw/dart/industry_map.csv
    stock_code, stock_name, market, corp_code, corp_name, induty_code, corp_cls, acc_mt
    (acc_mt = 결산월. dart_valuation.py 가 이 값을 사용합니다.)
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from dart_common import DART_DIR, DEFAULT_MAX_CALLS_PER_DAY, DartClient, DartLimitReached, load_universe

OUT_FILE = DART_DIR / "industry_map.csv"


def build_industry_map(client: DartClient) -> tuple[pd.DataFrame, bool]:
    """종목 목록을 돌며 기업개황을 받아 업종코드 표를 만듭니다. (표, 끝까지 받았는지) 를 돌려줍니다."""
    universe = load_universe(client)
    rows: list[dict] = []
    complete = True
    for i, rec in enumerate(universe.itertuples(index=False), 1):
        try:
            body = client.get_json("company.json", {"corp_code": rec.corp_code})
        except DartLimitReached as exc:
            print(f"중단: {exc}\n내일 같은 명령을 다시 실행하면 이어서 받습니다.")
            complete = False
            break
        rows.append(
            {
                "stock_code": rec.stock_code,
                "stock_name": rec.stock_name,
                "market": rec.market,
                "corp_code": rec.corp_code,
                "corp_name": body.get("corp_name", rec.corp_name),
                "induty_code": body.get("induty_code", ""),
                "corp_cls": body.get("corp_cls", ""),
                "acc_mt": body.get("acc_mt", ""),
            }
        )
        if i % 200 == 0 or i == len(universe):
            print(f"  {i}/{len(universe)} 종목 처리 (오늘 호출 {client.calls_today:,}건)", flush=True)
    return pd.DataFrame(rows), complete


def main() -> int:
    """업종코드 매핑 CSV를 만듭니다."""
    parser = argparse.ArgumentParser(description="OpenDART 업종코드 매핑")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS_PER_DAY, help="오늘 호출 상한")
    args = parser.parse_args()

    client = DartClient(args.max_calls)
    df, complete = build_industry_map(client)
    if df.empty:
        print("받은 데이터가 없습니다.")
        return 1
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    missing = int((df["induty_code"].fillna("") == "").sum())
    print(f"저장: {OUT_FILE} ({len(df):,}종목, 업종코드 없음 {missing}건)")
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
