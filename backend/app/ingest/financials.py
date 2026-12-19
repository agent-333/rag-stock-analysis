"""공유 드라이브 'dart_fs*.zip' (KOSPI 상장사 재무제표, OpenDART)의 핵심 계정을 financials 테이블에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.financials
전체 계정(약 224만 행)은 드라이브의 parquet 파일에 그대로 두고, 자주 쓰는 계정 14개만 넣습니다.
여러 번 실행해도 안전합니다 (같은 회사·보고서·계정은 덮어씀).
"""
import io
import zipfile
from datetime import date, timedelta
from typing import Iterable

import psycopg
import pyarrow.compute as pc
import pyarrow.parquet as pq

from app.config import DATA_DIR, DATABASE_URL, require

# (재무제표 종류, 표준 계정 코드) → (우리 이름)
# shortcut: 차입금·매출채권은 회사마다 계정 코드가 갈려 뺌. 필요하면 코드를 여러 개 합쳐 추가
ITEMS = {
    ("IS", "ifrs-full_Revenue"): "revenue",
    ("IS", "dart_OperatingIncomeLoss"): "operating_income",
    ("IS", "ifrs-full_ProfitLoss"): "net_income",
    ("BS", "ifrs-full_Assets"): "assets",
    ("BS", "ifrs-full_Liabilities"): "liabilities",
    ("BS", "ifrs-full_Equity"): "equity",
    ("BS", "ifrs-full_CurrentAssets"): "current_assets",
    ("BS", "ifrs-full_CurrentLiabilities"): "current_liabilities",
    ("BS", "ifrs-full_RetainedEarnings"): "retained_earnings",
    ("BS", "ifrs-full_CashAndCashEquivalents"): "cash",
    ("BS", "ifrs-full_Inventories"): "inventories",
    ("CF", "ifrs-full_CashFlowsFromUsedInOperatingActivities"): "operating_cash_flow",
    ("CF", "ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"): "capex",
}
PERIODS = {"11013": "1Q", "11012": "H1", "11014": "3Q", "11011": "FY"}
FS_COLS = ["common_cd", "name", "bsns_year", "period", "fs_div", "sj_div", "account_id", "currency", "thstrm_amount",
           "thstrm_add_amount", "rcept_no", "first_rcept_dt", "is_later_version", "corp_code"]


def _next_day(s: str) -> date:
    """'20260310' 접수 → 장 마감 뒤 접수도 많아 다음 날부터 알 수 있다고 봄."""
    return date(int(s[:4]), int(s[4:6]), int(s[6:8])) + timedelta(days=1)


def pick(rows: Iterable[dict]) -> dict[tuple, dict]:
    """재무제표 행 → 핵심 계정만. 손익계산서(IS)가 있으면 포괄손익계산서(CIS)보다 먼저 씁니다."""
    out: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r["sj_div"] == "CIS"):
        sj = "IS" if r["sj_div"] == "CIS" else r["sj_div"]
        item = ITEMS.get((sj, r["account_id"]))
        if item is None or r["thstrm_amount"] is None:
            continue
        key = (r["common_cd"], r["bsns_year"], r["period"], item)
        quarter = sj == "IS" and r["period"] != "FY"  # 분기 손익만 '3개월' 값과 '누계' 값이 따로 있음
        total = r["thstrm_add_amount"] if quarter else r["thstrm_amount"]
        if quarter and total is None and r["period"] == "1Q":
            total = r["thstrm_amount"]  # 1분기는 3개월 = 누계
        out.setdefault(key, {
            "stock_code": r["common_cd"], "corp_name": r["name"], "bsns_year": int(r["bsns_year"]), "period": r["period"],
            "item": item, "fs_div": r["fs_div"], "currency": r["currency"], "amount": total,
            "amount_3m": r["thstrm_amount"] if quarter else None, "rcept_no": r["rcept_no"],
            "available_at": _next_day(r["first_rcept_dt"]), "revised": r["is_later_version"]})
    return out


def add_depreciation(out: dict[tuple, dict], da_rows: Iterable[dict], corps: dict[str, tuple[str, str, str]]) -> None:
    """감가상각비(본문에 거의 없어 XBRL 원문에서 따로 뽑은 누계)를 더합니다."""
    for r in da_rows:
        if r["da_final_cum"] is None or r["corp_code"] not in corps:
            continue
        code, name, currency = corps[r["corp_code"]]
        period = PERIODS[r["reprt_code"]]
        base = out.get((code, r["bsns_year"], period, "assets"))
        out[(code, r["bsns_year"], period, "depreciation")] = {
            "stock_code": code, "corp_name": name, "bsns_year": int(r["bsns_year"]), "period": period,
            "item": "depreciation", "fs_div": r["fs_div"], "currency": base["currency"] if base else currency,
            "amount": r["da_final_cum"], "amount_3m": None, "rcept_no": r["rcept_no"],
            "available_at": _next_day(r["first_rcept_dt"]), "revised": bool(base and base["revised"])}


def main() -> None:
    """압축 파일을 읽어 DB 에 넣고 계정별 건수를 보여 줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    zips = sorted(DATA_DIR.glob("dart_fs*.zip"))
    if not zips:
        raise SystemExit("DATA_DIR 안에서 'dart_fs…zip' 을 찾지 못했습니다.")
    with zipfile.ZipFile(zips[-1]) as z:
        fs = pq.read_table(io.BytesIO(z.read("dart_fs/fs_tidy.parquet")), columns=FS_COLS)
        da = pq.read_table(io.BytesIO(z.read("dart_fs/da_final.parquet"))).to_pylist()
    rows = fs.filter(pc.is_in(fs["account_id"], pc.unique(pc.cast([a for _, a in ITEMS], fs["account_id"].type)))).to_pylist()
    out = pick(rows)
    add_depreciation(out, da, {r["corp_code"]: (r["common_cd"], r["name"], r["currency"]) for r in rows})
    cols = list(next(iter(out.values())))
    with psycopg.connect(DATABASE_URL) as conn:
        conn.cursor().executemany(
            f"""insert into financials ({', '.join(cols)}) values ({', '.join(f'%({c})s' for c in cols)})
                on conflict (stock_code, bsns_year, period, item) do update set
                {', '.join(f'{c} = excluded.{c}' for c in cols if c not in ('stock_code', 'bsns_year', 'period', 'item'))}""",
            list(out.values()))
        for item, n, corps in conn.execute("select item, count(*), count(distinct stock_code) from financials group by 1 order by 2 desc"):
            print(f"  {item:20s} {n:6d}건  회사 {corps}곳")
    print(f"완료: {len(out)}건")


if __name__ == "__main__":
    main()
