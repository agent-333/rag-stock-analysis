"""아침 리포트 그래프 값: 최근 20거래일 동안 '얼마나 변했나'. 숫자는 DB에서 코드가 계산합니다 (Claude 안 씀).

마감선은 표(snapshot)와 같습니다: 한국은 어제(D)까지, 미국·글로벌은 리포트 날짜(T) 아침 전에 끝나고 공개된 값까지.
"""
from datetime import date, timedelta

from app.report.snapshot import FLOWS, FRESH_DAYS, KOREA, OVERNIGHT, latest_values, prev_trading_day

WINDOW = 20  # 거래일
UNITS = {"pct": "%", "bp": "bp", "sum": "조 원", "level": ""}
# (이름, 제목, 계산 방법, {화면 이름: series_key})
CHARTS = [
    ("korea", "한국 지수", "pct", {k: KOREA[k] for k in ("KOSPI", "KOSDAQ")}),
    ("flows", "KOSPI 투자자별 누적 순매수", "sum", {w: k for (m, w), k in FLOWS.items() if m == "KOSPI"}),
    ("us", "미국 지수", "pct", {k: OVERNIGHT[k] for k in ("S&P500", "NASDAQ", "필라델피아 반도체")}),
    ("vix", "VIX (미국 증시 불안 지수)", "level", {"VIX": OVERNIGHT["VIX"]}),
    ("fx", "환율·달러", "pct", {"원/달러": KOREA["원/달러"], "달러 인덱스": OVERNIGHT["달러 인덱스"]}),
    ("rates", "채권 금리", "bp", {"국고채 3년": KOREA["국고채 3년"], "국고채 10년": "ecos:ktb_10y",
                              "미 국채 2년": "fred:DGS2", "미 국채 10년": OVERNIGHT["미 국채 10년"]}),
    ("commodities", "원자재", "pct", {"WTI": OVERNIGHT["WTI"], "금": "yf:GC=F:close", "구리": "yf:HG=F:close"}),
]


def change_points(vals: list[tuple[date, float]], start: date, kind: str) -> list[tuple[date, float]]:
    """start 를 0으로 놓은 변화 (vals 는 오래된 순). start 에 값이 없으면 그 앞 마지막 값이 기준입니다.

    pct = 변화율 %, bp = 금리 변화(0.01%p), sum = start 다음 날부터 더한 금액(조 원), level = 값 그대로.
    """
    after = [(d, v) for d, v in vals if d > start]
    if kind == "sum":
        total, out = 0.0, [(start, 0.0)]
        for d, v in after:
            total += v / 1e12
            out.append((d, round(total, 2)))
        return out
    before = [v for d, v in vals if d <= start]
    if not before:
        return []
    base = before[-1]
    calc = {"pct": lambda v: round((v / base - 1) * 100, 2), "bp": lambda v: round((v - base) * 100, 1),
            "level": lambda v: round(v, 2)}[kind]
    return [(d, calc(v)) for d, v in [(start, base), *after]]


def build_charts(report_date: date) -> dict:
    """그래프 7개의 값과, 예측 그래프에 쓸 KOSPI 종가."""
    base = prev_trading_day(report_date)
    closes = latest_values([KOREA["KOSPI"]], base, WINDOW + 1)[KOREA["KOSPI"]][::-1]
    start = closes[0][0]
    keys = [k for *_, names in CHARTS for k in names.values()]
    us = [k for k in keys if k.startswith(("yf:", "fred:"))]
    n = (report_date - start).days + FRESH_DAYS  # 날마다 값이 있어도 start 앞까지 닿는 개수
    vals = {**latest_values([k for k in keys if k not in us], base, n),
            **latest_values(us, report_date - timedelta(days=1), n, available_by=report_date)}
    charts = []
    for cid, title, kind, names in CHARTS:
        series = [{"name": name, "points": change_points(vals[key][::-1], start, kind)} for name, key in names.items()
                  if vals[key] and (base - vals[key][0][0]).days <= FRESH_DAYS]  # 끊긴 자료는 그리지 않음
        series = [s for s in series if len(s["points"]) > 1]
        if series:
            charts.append({"id": cid, "title": title, "kind": kind, "unit": UNITS[kind], "series": series})
    return {"start": start, "base_date": base, "kospi": closes, "charts": charts}
