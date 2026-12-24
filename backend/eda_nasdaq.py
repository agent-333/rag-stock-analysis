"""미국 시장 자료 7종으로 NASDAQ EDA 페이지를 만듭니다. KOSPI EDA(eda_krx7.py)와 같은 순서와 같은 틀을 씁니다.

실행: python backend/eda_nasdaq.py
결과: docs/eda/nasdaq_eda.html
먼저 us_market.py 가 실행되어 있어야 합니다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from data_paths import BACKEND_DIR
from eda_krx7 import TEMPLATE, fig, low_months, num, signed, stat, tile, vals, ymd
from data_paths import PROCESSED_DIR
from us_market import BREADTH_FILE, DAILY_CSV, FEATURES, SOURCES, add_features, build_daily_table

KOSPI_CSV = PROCESSED_DIR / "kospi_daily_2016_2026.csv"

OUT_HTML = BACKEND_DIR.parent / "docs" / "eda" / "nasdaq_eda.html"
SUBNAV = '''  <span class="name">1 · 미국 시장 자료 7종과 EDA</span>
  <span class="links">
    <a class="plain" href="#nasdaq">NASDAQ</a><a class="plain" href="#indices">다른 지수</a><a class="plain" href="#stocks">종목</a>
    <a class="plain" href="#vix">VIX</a><a class="plain" href="#rates">금리</a><a class="plain" href="#credit">신용·달러</a>
    <a class="plain" href="#commodity">원자재</a><a class="btn-primary" href="#relation">종합</a>
  </span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>출처: Yahoo Finance(지수·선물·종목 일봉), 세인트루이스 연준 FRED(금리·VIX·유가). 팀에서 받은 "4팀 미국데이터"를 그대로 읽었습니다.</li>
    <li>만든 방법: <code>backend/us_market.py</code> 가 하루 단위 표를 만들고, <code>backend/eda_nasdaq.py</code> 가 이 페이지를 만듭니다.</li>
    <li>차트 위에 마우스를 올리면 그날의 값을 볼 수 있습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''


def load_daily() -> pd.DataFrame:
    """하루 단위 표를 읽습니다. 저장된 파일이 없으면 원본에서 만듭니다(시장 폭 제외)."""
    if DAILY_CSV.exists():
        return pd.read_csv(DAILY_CSV, parse_dates=["date"]).set_index("date")
    return add_features(build_daily_table())


def yearly(d: pd.DataFrame, col: str) -> pd.Series:
    """연도별 수익률(%)."""
    return (np.exp(d.groupby(d.index.year)[col].sum()) - 1) * 100


def build() -> tuple[dict, str]:
    """차트 데이터와 본문 HTML 을 만듭니다."""
    d = load_daily()
    r = d["ret"].dropna()
    years = [str(y) for y in sorted(set(d.index.year))]
    last = d.index[-1]
    charts: dict[str, dict] = {}

    # ---------- 1. NASDAQ 종합지수 ----------
    close = d["close"]
    drawdown = close / close.cummax() - 1
    yr = yearly(d, "ret")
    vol20 = d["ret"].rolling(20).std() * np.sqrt(252) * 100
    big = r.abs() > 0.03
    edges = np.arange(-6.0, 6.01, 0.5)
    counts, _ = np.histogram((r * 100).clip(-5.99, 5.99), bins=edges)
    charts["nq_close"] = {"type": "line", "log": True, "ticks": [5000, 7000, 10000, 14000, 20000, 28000], "dec": 0,
                          "series": [{"name": "NASDAQ 종가", "role": "accent", "v": vals(close, 1)}]}
    charts["nq_year"] = {"type": "bar", "cats": years, "v": vals(yr, 1), "dec": 1, "unit": "%", "sign": True}
    charts["nq_hist"] = {"type": "bar", "dense": True, "cats": [f"{e:g}" for e in edges[:-1]], "v": [int(c) for c in counts],
                         "dec": 0, "unit": "일", "tick_every": 4, "tips": [f"{a:+.1f}% ~ {b:+.1f}%" for a, b in zip(edges[:-1], edges[1:])]}
    charts["nq_vol"] = {"type": "line", "dec": 1, "unit": "%", "series": [{"name": "20일 변동성(연 환산)", "role": "accent", "v": vals(vol20, 1)}]}
    big_by_year = big.groupby(big.index.year).sum()
    kospi_note = ""
    if KOSPI_CSV.exists():   # 같은 해의 KOSPI 와 나란히 봅니다
        k = pd.read_csv(KOSPI_CSV, parse_dates=["date"]).set_index("date")["ret"]
        kospi_note = f" 같은 해 KOSPI는 {int((k[k.index.year == last.year].abs() > 0.03).sum())}일이었습니다."
    up_years = int((yr > 0).sum())
    t1 = tile(
        "nasdaq", "dark", "01 · Yahoo Finance", "NASDAQ 종합지수 일별 시세",
        f"{d.index[0].year}년부터 {close.iloc[-1] / close.iloc[0]:.1f}배가 됐고, {len(yr)}개 해 중 {up_years}개 해에 올랐습니다.",
        [stat(f"{num(close.iloc[0])} → {num(close.iloc[-1])}", f"{d.index[0].year}년 첫날 → {last.year}년 {last.month}월 말 종가"),
         stat(num(close.max()), f"최고 종가 ({ymd(close.idxmax())})"),
         stat(signed(drawdown.min() * 100), f"고점 대비 최대 낙폭 ({ymd(drawdown.idxmin())})"),
         stat(f"{int(big.sum())}일", f"하루 3% 넘게 움직인 날 (가장 많은 해 {big_by_year.idxmax()}년 {int(big_by_year.max())}일)")],
        [f"가장 많이 오른 해는 {yr.idxmax()}년({signed(yr.max())}), 가장 많이 내린 해는 {yr.idxmin()}년({signed(yr.min())})입니다.",
         f"하루 수익률은 대부분 ±2% 안에 모여 있지만, 가끔 아주 큰 값이 나옵니다. 하루 최대 하락은 {signed(r.min() * 100)}({ymd(r.idxmin())}), 최대 상승은 {signed(r.max() * 100)}({ymd(r.idxmax())})입니다.",
         f"크게 움직인 다음 날도 크게 움직이는 경향이 있습니다(수익률 크기의 하루 뒤 상관 {r.abs().autocorr(1):.2f}). 방향의 하루 뒤 상관은 {signed(r.autocorr(1), 2, '')}입니다.",
         f"{last.year}년에 하루 3% 넘게 움직인 날은 {int(big_by_year.get(last.year, 0))}일입니다." + kospi_note],
        [fig("nq_close", "NASDAQ 종가", "세로축은 로그 눈금 (같은 비율 변화가 같은 높이)", wide=True),
         fig("nq_year", "연도별 수익률", f"{last.year}년은 {last.month}월 말까지"),
         fig("nq_hist", "하루 수익률 분포", "0.5%p 간격, 양 끝 칸은 ±6% 밖을 포함"),
         fig("nq_vol", "20일 변동성", "하루 수익률 표준편차를 1년 기준으로 환산", wide=True)])

    # ---------- 2. 다른 미국 지수 ----------
    base = lambda s: vals(s / s.iloc[0] * 100, 1)  # noqa: E731
    yr_rut, yr_sox, yr_spx = yearly(d, "rut_ret"), yearly(d, "sox_ret"), yearly(d, "spx_ret")
    gap = yr_rut - yr
    charts["ix_index"] = {"type": "line", "dec": 0, "ref": 100, "series": [
        {"name": "NASDAQ", "role": "accent", "v": base(close)}, {"name": "S&P 500", "role": "ink", "v": base(d["spx_close"])},
        {"name": "러셀 2000", "role": "muted", "v": base(d["rut_close"])}]}
    charts["ix_sox"] = {"type": "line", "dec": 0, "ref": 100, "series": [
        {"name": "필라델피아 반도체", "role": "accent", "v": base(d["sox_close"])}, {"name": "NASDAQ", "role": "ink", "v": base(close)}]}
    charts["ix_gap"] = {"type": "bar", "cats": years, "v": vals(gap, 1), "dec": 1, "unit": "%p", "sign": True}
    corr = {k: d["ret"].corr(d[f"{k}_ret"]) for k in ("spx", "rut", "sox", "dji")}
    ahead = int((gap > 0).sum())
    t2 = tile(
        "indices", "light", "02 · Yahoo Finance", "다른 미국 지수",
        "대형주(S&P 500), 소형주(러셀 2000), 반도체 지수를 NASDAQ과 나란히 봤습니다.",
        [stat(f"{close.iloc[-1] / close.iloc[0]:.1f}배", "NASDAQ (기간 전체)"),
         stat(f"{d['spx_close'].iloc[-1] / d['spx_close'].iloc[0]:.1f}배", "S&P 500"),
         stat(f"{d['rut_close'].iloc[-1] / d['rut_close'].iloc[0]:.1f}배", "러셀 2000 (소형주)"),
         stat(f"{d['sox_close'].iloc[-1] / d['sox_close'].iloc[0]:.1f}배", "필라델피아 반도체")],
        [f"NASDAQ과의 하루 수익률 상관은 S&P 500 {corr['spx']:.2f}, 반도체 {corr['sox']:.2f}, 러셀 2000 {corr['rut']:.2f}, 다우 {corr['dji']:.2f}입니다. 미국 지수끼리는 거의 같이 움직입니다.",
         f"소형주(러셀 2000)가 NASDAQ보다 더 오른 해는 {len(gap)}개 해 중 {ahead}개 해입니다. 가장 크게 뒤처진 해는 {gap.idxmin()}년({signed(gap.min(), 1, '%p')})입니다.",
         f"반도체 지수의 연도별 수익률은 {signed(yr_sox.min())}({yr_sox.idxmin()}년)에서 {signed(yr_sox.max())}({yr_sox.idxmax()}년)까지로, NASDAQ({signed(yr.min())} ~ {signed(yr.max())})보다 폭이 큽니다.",
         "모델에는 소형주 흐름을 담는 러셀 2000 수익률을 넣었습니다."],
        [fig("ix_index", "NASDAQ, S&P 500, 러셀 2000", f"{d.index[0].year}년 첫날 = 100", wide=True),
         fig("ix_sox", "반도체 지수와 NASDAQ", f"{d.index[0].year}년 첫날 = 100"),
         fig("ix_gap", "러셀 2000 − NASDAQ", "연도별 수익률 차이. 0보다 크면 소형주가 더 오름")])

    # ---------- 3. Nasdaq 상장 종목 ----------
    t3 = ""
    if BREADTH_FILE.exists():
        b = pd.read_parquet(BREADTH_FILE)
        adv = d["adv_ratio"] * 100
        adv_ok = adv.dropna()
        ret_ok = d["ret"].reindex(adv_ok.index)
        up_days = ret_ok > 0
        narrow = int((up_days & (adv_ok < 50)).sum())
        charts["st_adv"] = {"type": "line", "dec": 1, "unit": "%", "ref": 50,
                            "series": [{"name": "오른 종목 비율(20일 평균)", "role": "accent", "v": vals(adv.rolling(20, min_periods=5).mean(), 1)}]}
        charts["st_n"] = {"type": "line", "dec": 0, "unit": "개", "series": [{"name": "값이 있는 종목 수", "role": "accent", "v": vals(d["n_stocks"], 0)}]}
        yr_adv = adv_ok.groupby(adv_ok.index.year).mean().reindex([int(y) for y in years])
        charts["st_year"] = {"type": "bar", "cats": years, "v": vals(yr_adv, 1), "dec": 1, "unit": "%"}
        t3 = tile(
            "stocks", "parchment", "03 · Yahoo Finance", "Nasdaq 상장 종목 일별 시세",
            "종목 하나하나가 아니라, 하루에 오른 종목이 몇 %인지로 요약했습니다.",
            [stat(f"{int(b.n_stocks.iloc[-1]):,}개", f"마지막 날 값이 있는 종목 ({ymd(b.index[-1])})"),
             stat(f"{adv_ok.mean():.1f}%", "하루 평균 오른 종목 비율"),
             stat(f"{narrow}일", f"지수는 올랐는데 오른 종목이 절반이 안 된 날 (지수가 오른 {int(up_days.sum()):,}일 중)"),
             stat(f"{ret_ok.corr(adv_ok):.2f}", "오른 종목 비율과 지수 수익률의 상관")],
            [f"종목 자료는 {ymd(b.index[-1])}까지만 있습니다. 그 뒤 {int(adv.isna().sum())}거래일은 비어 있어서 이 변수는 예측 모델에 넣지 않았습니다.",
             f"종목 목록이 2026년 12월 기준 상장 회사입니다. 그 전에 상장폐지된 회사는 빠져 있어서, 과거의 오른 종목 비율은 실제보다 좋게 나옵니다(생존 편향). 종목 수가 {int(b.n_stocks.iloc[0]):,}개에서 {int(b.n_stocks.iloc[-1]):,}개로 늘어나는 것도 이 때문입니다.",
             f"지수가 오른 날의 {narrow / max(int(up_days.sum()), 1) * 100:.0f}%는 오른 종목이 절반이 안 됐습니다. 몇몇 큰 종목이 지수를 끌어올린 날입니다.",
             "시가총액 자료가 없어서 KOSPI에서 본 '상위 10종목 비중'은 계산하지 못했습니다."],
            [fig("st_adv", "오른 종목 비율", "Nasdaq 상장 종목, 20일 평균. 점선은 50%", wide=True),
             fig("st_year", "연도별 평균 오른 종목 비율", "2026년은 6월 말까지"),
             fig("st_n", "값이 있는 종목 수", "현재 상장 회사만 있어 과거로 갈수록 적음")])

    # ---------- 4. VIX ----------
    vix = d["vix"]
    high = vix > 30
    hy = high.groupby(high.index.year).sum()
    charts["vx_line"] = {"type": "line", "dec": 1, "ref": round(float(vix.median()), 1), "series": [{"name": "VIX", "role": "accent", "v": vals(vix, 2)}]}
    charts["vx_year"] = {"type": "bar", "cats": years, "v": [int(hy.get(int(y), 0)) for y in years], "dec": 0, "unit": "일"}
    nxt_abs = d["ret"].abs().shift(-1)
    t4 = tile(
        "vix", "dark", "04 · FRED", "변동성 지수 VIX",
        "S&P 500 옵션 가격에서 계산한, 시장이 예상하는 앞으로 30일의 변동성입니다.",
        [stat(f"{vix.median():.1f}", "중간값"), stat(f"{vix.max():.1f}", f"가장 높았던 날 ({ymd(vix.idxmax())})"),
         stat(f"{int(high.sum())}일", "30을 넘은 날"), stat(f"{vix.iloc[-1]:.1f}", f"마지막 날 ({ymd(last)})")],
        [f"같은 날 VIX 변화율과 NASDAQ 수익률의 상관은 {signed(d['vix_chg'].corr(d['ret']), 2, '')}입니다. 지수가 내리는 날 VIX가 오릅니다.",
         f"VIX 수준과 다음 날 수익률 크기의 상관은 {vix.corr(nxt_abs):.2f}입니다. 방향이 아니라 '얼마나 크게 움직일지'를 알려 주는 값입니다.",
         f"VIX가 30을 넘은 날은 {hy.idxmax()}년에 {int(hy.max())}일로 가장 많았습니다.",
         "모델에는 수준이 아니라 하루 변화율을 넣었습니다."],
        [fig("vx_line", "VIX", "점선은 전체 기간 중간값", wide=True), fig("vx_year", "VIX가 30을 넘은 날", "연도별 거래일 수", wide=True)])

    # ---------- 5. 금리 ----------
    spread = d["t10y2y"]
    inverted = spread < 0
    charts["rt_yield"] = {"type": "line", "dec": 2, "unit": "%", "series": [
        {"name": "국채 10년", "role": "accent", "v": vals(d["dgs10"])}, {"name": "국채 2년", "role": "ink", "v": vals(d["dgs2"])},
        {"name": "기준금리(실효)", "role": "muted", "v": vals(d["dff"])}]}
    charts["rt_spread"] = {"type": "line", "dec": 2, "unit": "%p", "ref": 0, "series": [{"name": "10년 − 2년", "role": "accent", "v": vals(spread)}]}
    spans = low_months(spread, 0.0)
    t5 = tile(
        "rates", "light", "05 · FRED", "미국 국채 금리와 기준금리",
        "돈을 빌리는 값입니다. 금리가 오르면 먼 미래의 이익에 기대는 성장주가 불리해집니다.",
        [stat(f"{d['dgs10'].min():.2f}~{d['dgs10'].max():.2f}%", "국채 10년 금리 범위"),
         stat(f"{d['dff'].min():.2f}~{d['dff'].max():.2f}%", "기준금리(실효) 범위"),
         stat(f"{int(inverted.sum())}일", "2년 금리가 10년 금리보다 높았던 날 (금리 역전)"),
         stat(f"{d['dgs10'].iloc[-1]:.2f}%", f"마지막 날 10년 금리 ({ymd(last)})")],
        [f"10년 금리는 {ymd(d['dgs10'].idxmin())}에 {d['dgs10'].min():.2f}%로 가장 낮았고, {ymd(d['dgs10'].idxmax())}에 {d['dgs10'].max():.2f}%로 가장 높았습니다.",
         (f"월평균 기준으로 금리가 역전된 기간: {spans}." if spans else "월평균 기준으로 금리가 역전된 기간은 없습니다."),
         f"같은 날 10년 금리 변화와 NASDAQ 수익률의 상관은 {signed(d['dgs10_chg'].corr(d['ret']), 2, '')}입니다. 기간에 따라 부호가 바뀌는 관계라 전체 기간 값은 작습니다.",
         "모델에는 수준이 아니라 10년 금리의 하루 변화를 넣었습니다."],
        [fig("rt_yield", "국채 10년·2년 금리와 기준금리", "단위 %", wide=True), fig("rt_spread", "10년 − 2년 금리차", "0보다 작으면 금리 역전", wide=True)])

    # ---------- 6. 신용 스프레드와 달러 ----------
    baa, dxy = d["baa10y"], d["dxy"]
    charts["cr_baa"] = {"type": "line", "dec": 2, "unit": "%p", "ref": round(float(baa.median()), 2), "series": [{"name": "Baa 스프레드", "role": "accent", "v": vals(baa)}]}
    charts["cr_dxy"] = {"type": "line", "dec": 1, "series": [{"name": "달러 인덱스", "role": "accent", "v": vals(dxy, 2)}]}
    t6 = tile(
        "credit", "dark", "06 · FRED, Yahoo Finance", "신용 스프레드와 달러 인덱스",
        "회사채가 국채보다 얼마나 높은 금리를 주는지와, 달러의 값입니다.",
        [stat(f"{baa.min():.2f}~{baa.max():.2f}%p", f"Baa 스프레드 범위 (중간값 {baa.median():.2f}%p)"),
         stat(f"{baa.max():.2f}%p", f"가장 높았던 날 ({ymd(baa.idxmax())})"),
         stat(f"{dxy.min():.1f}~{dxy.max():.1f}", "달러 인덱스 범위"),
         stat(f"{dxy.iloc[-1]:.1f}", f"마지막 날 달러 인덱스 ({ymd(last)})")],
        ["Baa 스프레드는 Baa 등급 회사채 금리에서 국채 10년 금리를 뺀 값입니다. 시장이 불안하면 커집니다.",
         f"같은 날 Baa 스프레드 변화와 NASDAQ 수익률의 상관은 {signed(d['baa_chg'].corr(d['ret']), 2, '')}, 달러 인덱스 수익률과는 {signed(d['dxy_ret'].corr(d['ret']), 2, '')}입니다.",
         "달러는 FRED의 무역가중 달러지수 대신 시장에서 거래되는 달러 인덱스(DXY)를 썼습니다. FRED 달러지수는 며칠 늦게 발표되어, 그날 알 수 없는 값이기 때문입니다.",
         "모델에는 Baa 스프레드의 하루 변화와 달러 인덱스 수익률을 넣었습니다."],
        [fig("cr_baa", "Baa 스프레드", "점선은 전체 기간 중간값", wide=True), fig("cr_dxy", "달러 인덱스", "주요 6개 통화 대비 달러 값", wide=True)])

    # ---------- 7. 원자재 ----------
    gold, copper, wti = d["gold"], d["copper"], d["wti"]
    charts["cm_metal"] = {"type": "line", "dec": 0, "ref": 100, "series": [
        {"name": "금", "role": "accent", "v": base(gold)}, {"name": "구리", "role": "ink", "v": base(copper)}]}
    charts["cm_wti"] = {"type": "line", "dec": 1, "unit": "달러", "ref": 0, "series": [{"name": "WTI 원유", "role": "accent", "v": vals(wti, 2)}]}
    t7 = tile(
        "commodity", "light", "07 · Yahoo Finance, FRED", "원자재 (금, 구리, WTI)",
        "금은 불안할 때, 구리와 원유는 경기가 좋을 때 오르는 경향이 있습니다.",
        [stat(f"{gold.iloc[-1] / gold.iloc[0]:.1f}배", "금 (기간 전체)"), stat(f"{copper.iloc[-1] / copper.iloc[0]:.1f}배", "구리"),
         stat(f"{wti.min():.1f}달러".replace("-", "−"), f"WTI 최저 ({ymd(wti.idxmin())})"), stat(f"{wti.max():.1f}달러", f"WTI 최고 ({ymd(wti.idxmax())})")],
        [f"같은 날 NASDAQ 수익률과의 상관은 금 {signed(d['gold_ret'].corr(d['ret']), 2, '')}, 구리 {signed(d['copper_ret'].corr(d['ret']), 2, '')}, WTI {signed(d['wti_ret'].corr(d['ret']), 2, '')}입니다.",
         f"WTI는 {ymd(wti.idxmin())}에 {wti.min():.1f}달러".replace("-", "−") + "로 0 아래까지 내려갔습니다. 이 날과 다음 날은 수익률을 계산하지 않았습니다.",
         "금과 구리는 선물 가격을 이어 붙인 값이라, 만기를 바꾸는 날에 가격이 조금 튈 수 있습니다.",
         "모델에는 금 수익률을 넣었습니다. WTI는 FRED 값이 하루 이상 늦게 올라와서 넣지 않았습니다."],
        [fig("cm_metal", "금과 구리", f"{d.index[0].year}년 첫날 = 100", wide=True), fig("cm_wti", "WTI 원유", "배럴당 달러. 점선은 0", wide=True)])

    # ---------- 변수와 이후 수익률 ----------
    feats = list(FEATURES)
    nxt1 = d["ret"].shift(-1)
    nxt20 = d["ret"].rolling(20).sum().shift(-20)
    c1, c20 = d[feats].corrwith(nxt1), d[feats].corrwith(nxt20)
    order = c20.sort_values(ascending=False).index
    top1 = c1.abs().idxmax()
    calm = ~((d.index >= "2020-02-01") & (d.index <= "2020-04-30"))
    c1_calm = d.loc[calm, feats].corrwith(nxt1[calm])
    labels = [FEATURES[f] for f in order]
    charts["rel_1"] = {"type": "hbar", "cats": labels, "v": vals(c1[order], 3), "dec": 3, "lim": 0.2}
    charts["rel_20"] = {"type": "hbar", "cats": labels, "v": vals(c20[order], 3), "dec": 3, "lim": 0.2}
    t8 = tile(
        "relation", "parchment", "종합", "변수와 이후 수익률",
        f"7종에서 만든 {len(feats)}개 변수가 다음 수익률을 얼마나 설명하는지 봤습니다.",
        [stat(f"{c1.abs().max():.2f}", f"다음 날 수익률과 가장 큰 상관 ({FEATURES[c1.abs().idxmax()]})"),
         stat(f"{c20.abs().max():.2f}", f"이후 20일 수익률과 가장 큰 상관 ({FEATURES[c20.abs().idxmax()]})"),
         stat(f"{int((c1.abs() < 0.05).sum())}개", f"다음 날 수익률과 상관이 0.05 미만인 변수 ({len(feats)}개 중)"),
         stat(f"{len(d):,}일", "분석한 거래일 수")],
        ["상관계수는 −1에서 +1 사이 값이고, 0에 가까우면 관계가 거의 없다는 뜻입니다.",
         f"다음 날 수익률과의 상관은 모든 변수가 ±{c1.abs().max():.2f} 안에 있습니다. 하루 뒤 방향을 맞히기 어렵다는 것을 보여 줍니다.",
         f"다음 날 수익률과 상관이 가장 큰 변수는 {FEATURES[top1]}({signed(c1[top1], 2, '')})입니다. "
         f"2020년 2~4월을 빼고 계산하면 {signed(c1_calm[top1], 2, '')}입니다. 크게 흔들린 몇 달이 이 값의 상당 부분을 만듭니다.",
         "이후 20일 수익률과는 몇 변수가 조금 더 큰 값을 보이지만, 20일 수익률은 날짜가 겹쳐서 계산되므로 실제보다 크게 보일 수 있습니다. 검증 결과는 예측 모델 메뉴에 있습니다."],
        [fig("rel_1", "다음 날 수익률과의 상관", "막대가 길수록 관계가 큼"), fig("rel_20", "이후 20일 수익률과의 상관", "같은 순서로 정렬")])

    # ---------- 개요 ----------
    rows = []
    for no, name, source, files, col in SOURCES:
        if col not in d:
            continue
        s = d[col]
        a, b_ = s.first_valid_index(), s.last_valid_index()
        rows.append(f"<tr><td class='no'>{no}</td><td><strong>{name}</strong><span class='file'>{files}</span></td>"
                    f"<td>{source}</td><td>{a:%Y-%m-%d} ~ {b_:%Y-%m-%d}</td><td class='r'>{int(s.notna().sum()):,}일</td>"
                    f"<td class='r'>{int(s.isna().sum()):,}일</td></tr>")
    overview = (
        '<section class="tile parchment" id="overview"><div class="inner"><p class="eyebrow">개요</p>'
        '<h2>어떤 데이터를 봤나</h2><p class="lead">NASDAQ 분석에 쓴 미국 시장 자료 7종입니다.</p>'
        '<div class="card table-card overview-table"><table><thead><tr><th></th><th>데이터</th><th>출처</th><th>기간</th>'
        '<th class="r">값이 있는 날</th><th class="r">빈 날</th></tr></thead><tbody>' + "".join(rows) +
        '</tbody></table></div><ul class="findings">'
        f'<li>분석 기간은 {ymd(d.index[0])}부터 {ymd(last)}까지, 미국 거래일 {len(d):,}일입니다. KOSPI 분석과 같은 기간입니다.</li>'
        '<li>모든 값은 그날 미국 장이 끝난 뒤에 알 수 있는 값입니다. 금리처럼 휴일에 값이 없는 날은 직전 값으로 채웠습니다.</li>'
        '<li>03번(종목 시세)은 2026년 6월 말까지만 있고 생존 편향이 있어, 살펴보기만 하고 모델에는 넣지 않았습니다.</li>'
        '<li>KOSPI에서 쓴 투자자별 순매수, 지수 PER·PBR, 외국인 보유, 공매도에 해당하는 미국 자료는 받은 자료에 없습니다. 대신 VIX, 금리, 신용 스프레드, 달러, 원자재를 봤습니다.</li>'
        '</ul></div></section>')
    hero = (
        '<section class="tile light hero"><div class="inner"><h1>미국 시장 자료 7종</h1>'
        f'<p class="lead">NASDAQ 예측 모델에 쓴 데이터를 {d.index[0].year}년부터 {last.year}년 {last.month}월까지 살펴봤습니다.</p>'
        '<p class="cta"><a class="btn-primary" href="#overview">데이터 목록 보기</a></p>'
        f'<div class="stats">{stat("7종", "원본 데이터")}{stat(f"{len(d):,}일", "거래일")}'
        f'{stat(f"{len(feats)}개", "살펴본 변수")}{stat(f"{d.index[0].year}–{last.year}", "분석 기간")}</div></div></section>')
    body = hero + overview + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8
    return {"dates": [f"{ts:%Y-%m-%d}" for ts in d.index], "charts": charts}, body


def main() -> None:
    data, body = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "미국 시장 자료 7종 EDA (NASDAQ)").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"저장: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
