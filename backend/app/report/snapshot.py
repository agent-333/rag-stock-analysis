"""기준일(as_of)까지 공개된 숫자로 시장 스냅샷을 만듭니다. 숫자는 LLM이 아니라 이 코드가 계산합니다.

시험: cd backend && .venv/bin/python -m app.report.snapshot 2026-11-28
"""
import json
import sys
from datetime import date

import psycopg

from app.config import DATABASE_URL, require

# 화면 이름: series_key
INDICES = {
    "KOSPI": "toss:KOSPI:closePrice",
    "KOSDAQ": "toss:KOSDAQ:closePrice",
    "원/달러": "ecos:usdkrw",
    "국고채 3년": "ecos:ktb_3y",
    "S&P500": "fred:SP500",
    "NASDAQ": "fred:NASDAQ",
    "VIX": "fred:VIX",
    "미 국채 10년": "fred:UST10Y",
    "WTI": "fred:WTI",
}
FLOWS = {  # (시장, 투자자): 순매수 (원)
    (m, who): f"toss:{m}:{key}_net"
    for m in ("KOSPI", "KOSDAQ")
    for who, key in (("외국인", "foreigner"), ("기관", "institution"), ("개인", "individual"))
}
BASE_RATE, CPI = "ecos:base_rate", "ecos:cpi"
# 시황에 의미 있는 공시 종류: 제목에 이 말이 들어가면 셈
KEY_FILINGS = {
    "공급계약": ("공급계약",), "유상증자": ("유상증자",), "자사주 취득": ("자기주식취득결정", "자기주식취득신탁계약체결"),
    "자사주 소각": ("소각결정",), "실적 30% 변동": ("손익구조",), "합병·분할": ("합병", "분할결정"),
    "신규 시설투자": ("신규시설투자",), "최대주주 변경": ("최대주주변경",),
}


def latest_values(keys: list[str], as_of: date, n: int) -> dict[str, list[tuple[date, float]]]:
    """시리즈마다 as_of까지 공개된 최근 n개 값을 최신순으로 돌려줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            """select series_key, date, value from (
                 select series_key, date, value,
                        row_number() over (partition by series_key order by date desc) rn
                 from observations
                 where series_key = any(%s) and date <= %s and available_at <= %s) t
               where rn <= %s order by series_key, date desc""",
            (keys, as_of, as_of, n),
        ).fetchall()
    out: dict[str, list[tuple[date, float]]] = {k: [] for k in keys}
    for key, d, v in rows:
        out[key].append((d, float(v)))
    return out


def index_row(name: str, vals: list[tuple[date, float]]) -> dict | None:
    """최근 2개 값으로 종가·변화·변화율을 계산합니다."""
    if len(vals) < 2:
        return None
    (d, v), (_, prev) = vals[0], vals[1]
    return {"name": name, "date": d.isoformat(), "close": round(v, 2),
            "change": round(v - prev, 2), "change_pct": round((v / prev - 1) * 100, 2)}


def macro_rows(base: list[tuple[date, float]], cpi: list[tuple[date, float]]) -> list[dict]:
    """기준금리(최신값)와 소비자물가 상승률(같은 달 1년 전 대비 %)."""
    rows = []
    if base:
        rows.append({"name": "기준금리", "date": base[0][0].isoformat(), "value": base[0][1], "unit": "%"})
    if len(cpi) >= 13 and cpi[12][0].replace(year=cpi[12][0].year + 1) == cpi[0][0]:
        rows.append({"name": "소비자물가 상승률(전년 같은 달 대비)", "date": cpi[0][0].strftime("%Y-%m"),
                     "value": round((cpi[0][1] / cpi[12][1] - 1) * 100, 1), "unit": "%"})
    return rows


def filing_summary(rows: list[tuple[str, str, str]]) -> dict:
    """하루치 공시 (회사, 시장, 제목) → 주요 공시 종류별 건수와 코스피 예시 최대 8개."""
    counts: dict[str, int] = {}
    examples = []
    for corp, market, title in rows:
        kind = next((k for k, words in KEY_FILINGS.items() if any(w in title for w in words)), None)
        if kind:
            counts[kind] = counts.get(kind, 0) + 1
            ex = f"{corp}: {title}"
            if market == "Y" and len(examples) < 8 and ex not in examples:
                examples.append(ex)
    return {"counts": counts, "kospi_examples": examples}


def latest_filings(as_of: date) -> dict | None:
    """as_of 이전 마지막 공시일의 공시 요약 (DART 목록은 접수 당일 공개)."""
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            """select corp_name, market, report_nm from filings
               where rcept_dt = (select max(rcept_dt) from filings where rcept_dt <= %s)
               order by rcept_no""", (as_of,)).fetchall()
        day = conn.execute("select max(rcept_dt) from filings where rcept_dt <= %s", (as_of,)).fetchone()[0]
    return {"date": day.isoformat(), **filing_summary(rows)} if rows else None


def build_snapshot(as_of: date) -> dict:
    """지수·환율·금리 변화, 시장별 투자자 순매수(억 원, 당일·5일 합), 기준금리·물가, 주요 공시를 모읍니다."""
    vals = latest_values(list(INDICES.values()) + list(FLOWS.values()) + [BASE_RATE], as_of, 5)
    cpi = latest_values([CPI], as_of, 13)[CPI]
    indices = [r for name, key in INDICES.items() if (r := index_row(name, vals[key]))]
    flows = [
        {"market": m, "who": who, "date": vals[key][0][0].isoformat(),
         "net_eok": round(vals[key][0][1] / 1e8), "net_5d_eok": round(sum(v for _, v in vals[key]) / 1e8)}
        for (m, who), key in FLOWS.items() if vals[key]
    ]
    return {"as_of": as_of.isoformat(), "indices": indices, "flows": flows,
            "macro": macro_rows(vals[BASE_RATE], cpi), "filings": latest_filings(as_of)}


if __name__ == "__main__":
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(json.dumps(build_snapshot(d), ensure_ascii=False, indent=2))
