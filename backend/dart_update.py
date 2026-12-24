"""OpenDART 재무 자료를 최근 날짜까지 이어 붙입니다 (새로 접수된 정기보고서만 받음).

전체 회사를 다시 훑지 않습니다. 공시 목록(list.json)에서 기간 안에 정기보고서(사업·반기·분기)를 낸 회사를 찾고,
그 회사의 최근 보고서만 받습니다. 그래서 호출이 수십 건으로 끝납니다.

사용 예:
    python dart_update.py --start 20261201 --end 20261211
    python dart_update.py --start 20261201 --end 20261211 --max-calls 19150

결과:
    (DATA_DIR)/raw/dart/backfill/financials_update_<끝 날짜>.csv   새로 받은 보고서
    그 뒤 dart_backfill.merge 로 financials_pit.csv 와 valuation_daily.csv 를 <끝 날짜>까지 다시 만듭니다.

미래 정보 누출 방지 규칙은 그대로입니다: 재무 수치는 공시 접수일 다음 거래일부터 붙습니다.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta

import pandas as pd

import dart_backfill
import dart_valuation as dv
from dart_common import DEFAULT_MAX_CALLS_PER_DAY, DartClient, DartLimitReached

PERIODIC = "A"  # 공시 유형: 정기공시 (사업보고서, 반기보고서, 분기보고서)


def periodic_filers(client: DartClient, start: date, end: date) -> pd.DataFrame:
    """기간 안에 정기보고서를 접수한 회사 목록 (corp_code, report_nm, rcept_dt). 지난 기간이므로 응답을 캐시합니다."""
    rows: list[dict] = []
    page, total = 1, 1
    while page <= total:
        body = client.get_json("list.json", {"bgn_de": f"{start:%Y%m%d}", "end_de": f"{end:%Y%m%d}", "pblntf_ty": PERIODIC,
                                             "page_no": str(page), "page_count": "100"})
        rows += body.get("list", [])
        total = int(body.get("total_page", 1) or 1)
        page += 1
    return pd.DataFrame(rows, columns=["corp_code", "corp_name", "stock_code", "corp_cls", "report_nm", "rcept_no", "rcept_dt"])


def fetch_for(client: DartClient, corp_codes: set[str], start: date, end: date) -> pd.DataFrame:
    """주어진 회사들만, start~end 의 PER·PBR 계산에 필요한 보고서를 받습니다 (dart_valuation.fetch_financials 와 같은 규칙)."""
    universe = pd.read_csv(dv.INDUSTRY_FILE, dtype=str)
    universe = universe[universe["corp_code"].isin(corp_codes)]
    today = date.today()
    rows: list[dict] = []
    for rec in universe.itertuples(index=False):
        acc_mt = int(rec.acc_mt) if str(rec.acc_mt).isdigit() else 12
        for year, code in dv.needed_reports(acc_mt, start, end):
            p_end = dv.period_end(year, code, acc_mt)
            settled = p_end + timedelta(days=150) < today
            for fs_div in ("CFS", "OFS"):
                body = client.get_json("fnlttSinglAcntAll.json", {"corp_code": rec.corp_code, "bsns_year": str(year),
                                                                  "reprt_code": code, "fs_div": fs_div}, cache_empty=settled)
                row = dv.extract_report(body, year, code, fs_div)
                if row:
                    row.update(stock_code=rec.stock_code, corp_code=rec.corp_code, period_end=p_end.strftime("%Y%m%d"))
                    rows.append(row)
                    break
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="새로 접수된 정기보고서만 받아 재무 자료를 최근 날짜까지 잇기")
    parser.add_argument("--start", required=True, help="접수일 시작 YYYYMMDD (지금 자료의 마지막 날 다음 날)")
    parser.add_argument("--end", required=True, help="접수일 끝 YYYYMMDD")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS_PER_DAY, help="오늘 호출 상한")
    args = parser.parse_args()
    start, end = datetime.strptime(args.start, "%Y%m%d").date(), datetime.strptime(args.end, "%Y%m%d").date()
    client = DartClient(args.max_calls)
    before = client.calls_today
    try:
        filers = periodic_filers(client, start, end)
        known = set(pd.read_csv(dv.INDUSTRY_FILE, dtype=str)["corp_code"])
        targets = set(filers["corp_code"]) & known
        print(f"기간 안의 정기공시 {len(filers)}건, 회사 {filers['corp_code'].nunique()}곳 (그중 우리 종목 목록에 있는 회사 {len(targets)}곳)")
        if len(filers):
            print(filers[filers["corp_code"].isin(targets)][["corp_name", "report_nm", "rcept_dt"]].to_string(index=False))
        fin = fetch_for(client, targets, start, end)
    except DartLimitReached as exc:
        print(f"중단: {exc}")
        return 2
    old = pd.read_csv(dv.FIN_FILE, dtype=str)
    key = ["stock_code", "bsns_year", "reprt_code"]
    if not fin.empty:
        fin = fin.astype(str).replace({"None": "", "nan": ""})
        have = set(map(tuple, old[key].to_numpy()))
        new = fin[[tuple(r) not in have for r in fin[key].to_numpy()]]
    else:
        new = fin
    out = dart_backfill.OUT_DIR / f"financials_update_{end:%Y%m%d}.csv"
    dart_backfill.OUT_DIR.mkdir(parents=True, exist_ok=True)
    new.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"받은 보고서 {len(fin)}건 가운데 정리본에 없던 것 {len(new)}건 -> {out} (이번 호출 {client.calls_today - before}건)")
    if len(new):
        print(new[["stock_code", "bsns_year", "reprt_code", "rcept_dt", "period_end"]].to_string(index=False))
    return dart_backfill.merge(end=end)


if __name__ == "__main__":
    sys.exit(main())
