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
FLOWS = {  # KOSPI 투자자별 순매수 (원)
    "외국인": "toss:KOSPI:foreigner_net",
    "기관": "toss:KOSPI:institution_net",
    "개인": "toss:KOSPI:individual_net",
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


def build_snapshot(as_of: date) -> dict:
    """지수·환율·금리 변화와 투자자별 순매수(억 원, 당일·5일 합)를 모읍니다."""
    vals = latest_values(list(INDICES.values()) + list(FLOWS.values()), as_of, 5)
    indices = [r for name, key in INDICES.items() if (r := index_row(name, vals[key]))]
    flows = [
        {"who": who, "date": vals[key][0][0].isoformat(),
         "net_eok": round(vals[key][0][1] / 1e8), "net_5d_eok": round(sum(v for _, v in vals[key]) / 1e8)}
        for who, key in FLOWS.items() if vals[key]
    ]
    return {"as_of": as_of.isoformat(), "indices": indices, "flows": flows}


if __name__ == "__main__":
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(json.dumps(build_snapshot(d), ensure_ascii=False, indent=2))
