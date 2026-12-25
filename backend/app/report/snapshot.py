"""아침 리포트용 시장 스냅샷. 숫자는 LLM이 아니라 이 코드가 계산합니다.

리포트 날짜 T(한국 장이 열리는 날) 아침 8시에 알 수 있는 값만 씁니다 (마감선).
- 한국(지수·수급·환율·금리·물가·공시): 어제 = T 직전 한국 거래일(base_date)까지
- 간밤 미국·글로벌: T 전날까지의 날짜이면서 T까지 공개된 값 (미국 장은 한국 시각 새벽에 끝남)
  T 당일 날짜는 아예 안 보므로, T 오후에 끝나는 아시아 지수(닛케이 등)는 들어올 수 없습니다.
  변화는 어제 한국 장 전에 끝난 마지막 미국 종가 대비 (연휴 뒤엔 여러 날 누적, 미국 휴장이면 행 없음).

시험: cd backend && .venv/bin/python -m app.report.snapshot 2026-11-30
"""
import json
import sys
from datetime import date, timedelta

import psycopg

from app.config import DATABASE_URL, require

# 화면 이름: series_key
KOREA = {
    "KOSPI": "toss:KOSPI:closePrice",
    "KOSDAQ": "toss:KOSDAQ:closePrice",
    "원/달러": "ecos:usdkrw",
    "국고채 3년": "ecos:ktb_3y",
}
OVERNIGHT = {  # 한국 시각 새벽에 끝나는 미국 장 (available_at = 날짜 + 1일)
    "S&P500": "yf:^GSPC:close",
    "NASDAQ": "yf:^IXIC:close",
    "필라델피아 반도체": "yf:^SOX:close",
    "MSCI 한국 ETF(EWY)": "yf:EWY:close",
    "VIX": "fred:VIX",
    "미 국채 10년": "fred:UST10Y",
    "달러 인덱스": "yf:DX-Y.NYB:close",
    "WTI": "fred:WTI",
}
INDICES = {**KOREA, **OVERNIGHT}
# 토스 종가가 없는 날(12/10~ 자료 끊김)은 같은 종가를 KRX 자료로 채움 (겹치는 237일 값 모두 같음, 12/21 확인)
# 그래도 없는 날(KRX 공식 API 는 하루치가 다음 날 나옴)은 Yahoo 값으로
FALLBACK = {KOREA["KOSPI"]: ("krx:KOSPI:코스피:close", "yf:^KS11:close"),
            KOREA["KOSDAQ"]: ("krx:KOSDAQ:코스닥:close", "yf:^KQ11:close"),
            # 미국 지수는 FRED 공식 값으로 (2025~ 겹치는 485일: S&P 모두 같음, 나스닥 6일만 0.1 이내 차이)
            OVERNIGHT["S&P500"]: ("fred:SP500",), OVERNIGHT["NASDAQ"]: ("fred:NASDAQ",),
            OVERNIGHT["VIX"]: ("yf:^VIX:close",)}  # FRED 는 하루이틀 늦음. 금리·유가는 Yahoo 가 다른 지표라 섞지 않음


def _with_fallback(keys: list[str]) -> list[str]:
    return keys + [f for k in keys for f in FALLBACK.get(k, ())]


def merge_fallback(main: list[tuple[date, float]], extra: list[tuple[date, float]], n: int) -> list[tuple[date, float]]:
    """최신순 두 목록을 합침: 같은 날은 main 값, main 에 없는 날만 extra 값. 최신 n개."""
    have = {d for d, _ in main}
    return sorted(main + [r for r in extra if r[0] not in have], reverse=True)[:n]
FLOWS = {  # (시장, 투자자): 순매수 (원)
    (m, who): f"toss:{m}:{key}_net"
    for m in ("KOSPI", "KOSDAQ")
    for who, key in (("외국인", "foreigner"), ("기관", "institution"), ("개인", "individual"))
}
FALLBACK.update({k: (k.replace("toss:", "kis:", 1),) for k in FLOWS.values()})  # 토스(12/09까지) 다음 한투 API
BASE_RATE, CPI = "ecos:base_rate", "ecos:cpi"
FRESH_DAYS = 7  # 이보다 오래된 값은 '어제·간밤' 표에 넣지 않음 (자료가 끊긴 시리즈)
# 시황에 의미 있는 공시 종류: 제목에 이 말이 들어가면 셈
KEY_FILINGS = {
    "공급계약": ("공급계약",), "유상증자": ("유상증자",), "자사주 취득": ("자기주식취득결정", "자기주식취득신탁계약체결"),
    "자사주 소각": ("소각결정",), "실적 30% 변동": ("손익구조",), "합병·분할": ("합병", "분할결정"),
    "신규 시설투자": ("신규시설투자",), "최대주주 변경": ("최대주주변경",),
}


def latest_values(keys: list[str], as_of: date, n: int,
                  available_by: date | None = None) -> dict[str, list[tuple[date, float]]]:
    """시리즈마다 날짜 as_of 이하, available_by(없으면 as_of)까지 공개된 최근 n개 값을 최신순으로."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            """select series_key, date, value from (
                 select series_key, date, value,
                        row_number() over (partition by series_key order by date desc) rn
                 from observations
                 where series_key = any(%s) and date <= %s and available_at <= %s) t
               where rn <= %s order by series_key, date desc""",
            (_with_fallback(keys), as_of, available_by or as_of, n),
        ).fetchall()
    got: dict[str, list[tuple[date, float]]] = {k: [] for k in _with_fallback(keys)}
    for key, d, v in rows:
        got[key].append((d, float(v)))
    out = {}
    for k in keys:
        out[k] = got[k]
        for f in FALLBACK.get(k, ()):  # 앞 순서가 우선
            out[k] = merge_fallback(out[k], got[f], n)
    return out


def prev_trading_day(report_date: date) -> date | None:
    """리포트 날짜 직전 한국 거래일 (KOSPI 종가가 있는 마지막 날)."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute("select max(date) from observations where series_key = any(%s) and date < %s",
                            (_with_fallback([KOREA["KOSPI"]]), report_date)).fetchone()[0]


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


def fresh_rows(names: dict[str, str], vals: dict, ref: date) -> list[dict]:
    """표 행을 만들되 ref 보다 FRESH_DAYS 넘게 묵은 값은 뺍니다."""
    rows = [index_row(name, vals[key]) for name, key in names.items()]
    return [r for r in rows if r and (ref - date.fromisoformat(r["date"])).days <= FRESH_DAYS]


def overnight_row(name: str, vals: list[tuple[date, float]], base: date) -> dict | None:
    """어제(base) 한국 장 마감 뒤 열린 미국 장들의 누적 변화 (vals 는 최신순).

    미국 X일 장은 한국 시각 X+1일 새벽에 끝나므로, X >= base 인 장만 어제 한국 장이 못 본 장입니다.
    비교 기준은 base 전에 끝난 마지막 장 (since). 연휴 뒤엔 여러 날 치가 합쳐지고, 그런 장이 없으면(미국 휴장) 행을 뺍니다.
    """
    after = [v for v in vals if v[0] >= base]
    before = [v for v in vals if v[0] < base]
    if not after or not before:
        return None
    return {**index_row(name, [after[0], before[0]]), "since": before[0][0].isoformat()}


def build_snapshot(report_date: date) -> dict:
    """리포트 날짜 아침 기준: 어제 한국 장(지수·환율·금리, 투자자 순매수 억 원·5일 합, 기준금리·물가, 공시)과 간밤 미국·글로벌."""
    base = prev_trading_day(report_date)
    if base is None:
        return {"report_date": report_date.isoformat(), "base_date": None,
                "korea": [], "flows": [], "overnight": [], "macro": [], "filings": None}
    kr = latest_values(list(KOREA.values()) + list(FLOWS.values()) + [BASE_RATE], base, 5)
    cpi = latest_values([CPI], base, 13)[CPI]
    # 간밤: T 전날까지의 날짜 + T까지 공개 → 미국 장은 들어오고, T 당일 아시아·한국 값은 못 들어옴.
    # 15개: 긴 연휴(추석 등) 뒤에도 비교 기준(어제 전 마지막 장)이 남도록
    us = latest_values(list(OVERNIGHT.values()), report_date - timedelta(days=1), 15, available_by=report_date)
    flows = [
        {"market": m, "who": who, "date": kr[key][0][0].isoformat(),
         "net_eok": round(kr[key][0][1] / 1e8), "net_5d_eok": round(sum(v for _, v in kr[key]) / 1e8)}
        for (m, who), key in FLOWS.items() if kr[key] and kr[key][0][0] == base
    ]
    filings = latest_filings(base)
    if filings and filings["date"] != base.isoformat():
        filings = None  # 공시 건수는 하루치 숫자라 수급처럼 어제 것만 (자료가 늦으면 앞 날짜 공시를 어제 것처럼 보이지 않음)
    overnight = [r for name, key in OVERNIGHT.items() if (r := overnight_row(name, us[key], base))]
    if not any(r["name"] in ("S&P500", "NASDAQ") for r in overnight):
        overnight = []  # 미국 주식시장 휴장: 휴일에도 값이 있는 VIX 만 덩그러니 남지 않게 (FRED 는 S&P 를 하루 늦게 올리기도 해 나스닥도 봄)
    return {"report_date": report_date.isoformat(), "base_date": base.isoformat(),
            "korea": fresh_rows(KOREA, kr, base), "flows": flows,
            "overnight": overnight,
            "macro": macro_rows(kr[BASE_RATE], cpi), "filings": filings}


def has_close(day: date) -> bool:
    """그날 KOSPI 종가가 DB에 있는지 (한국 장이 열렸고 자료도 들어온 날)."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute("select exists(select 1 from observations where series_key = any(%s) and date = %s)",
                            (_with_fallback([KOREA["KOSPI"]]), day)).fetchone()[0]


if __name__ == "__main__":
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(json.dumps(build_snapshot(d), ensure_ascii=False, indent=2))
