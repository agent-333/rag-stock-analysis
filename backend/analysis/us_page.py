"""미국 시장 자료의 가공·관계 분석 결과를 웹 페이지로 만듭니다. KOSPI 분석 페이지(page.py)와 같은 틀을 씁니다.

실행: python backend/analysis/us_page.py
결과: docs/analysis/nasdaq_analysis.html
계산은 us_relations.py 가 하고, 저장된 결과가 있으면 그것을 읽습니다.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import config as cfg
import us_relations as us
from eda_krx7 import TEMPLATE, fig, stat, tile, vals, ymd
from page import section, table

OUT_HTML = cfg.REPORT_DIR / "nasdaq_analysis.html"
TITLE = "미국 시장 자료 가공과 관계 분석 (NASDAQ)"
SUBNAV = '''  <span class="name">2 · 가공·관계 분석</span>
  <span class="links">
    <a class="plain" href="#features">가공</a><a class="plain" href="#corr">상관</a><a class="plain" href="#dynamic">변하는 상관</a>
    <a class="plain" href="#network">직접 연결</a><a class="plain" href="#granger">선행 관계</a><a class="plain" href="#regime">국면</a>
    <a class="plain" href="#wavelet">주기별 동조</a><a class="btn-primary" href="#spillover">파급효과</a>
  </span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>출처: 미국 시장 자료 (Yahoo Finance의 지수·선물 일봉, 세인트루이스 연준 FRED의 금리·VIX·유가). 데이터·EDA 메뉴에서 쓴 하루 단위 표를 그대로 읽었습니다.</li>
    <li>만든 방법: <code>python backend/analysis/us_page.py</code> 한 번으로 분석과 이 페이지를 다시 만듭니다. 계산 방법은 KOSPI 분석과 같은 코드를 불러 씁니다.</li>
    <li>분석 결과 파일은 가공 데이터 폴더에 <code>us_analysis_</code>로 시작하는 이름으로 저장됩니다.</li>
    <li>차트 위에 마우스를 올리면 그날의 값을 볼 수 있습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''


def neg(text: str) -> str:
    """숫자 앞의 빼기 기호를 읽기 쉬운 기호(−)로 바꿉니다."""
    return re.sub(r"(?<![\d\w])-(?=\d)", "−", text)


def kdate(text: str) -> str:
    """'2020-03-13' 을 '2020년 3월 13일' 로 적습니다."""
    return ymd(pd.Timestamp(text))


def build() -> tuple[dict, str]:
    """차트 데이터와 본문 HTML 을 만듭니다."""
    s = us.load_summary()
    d = us.load_daily()
    x = us.change_panel(d)
    dates = d.index
    mk = us.MARKET
    a, b, c, dd, e, f, g, w = s["A"], s["B"], s["C"], s["D"], s["E"], s["F"], s["G"], s["I"]["pairs"]
    g2, rl = g["two"], f["rolling"]
    charts: dict[str, dict] = {}

    def ser(v: pd.Series, dec: int = 2, scale: float = 1.0) -> list:
        return vals(v.reindex(dates) * scale, dec)

    def line(series: list[tuple[str, str, list]], dec: int, unit: str = "", **extra) -> dict:
        return {"type": "line", "dec": dec, "unit": unit, "series": [{"name": n, "role": r, "v": v} for n, r, v in series], **extra}

    # ---------- 가공과 정상성 ----------
    st = pd.read_csv(us.path("stationarity.csv"))
    lev, chg = st[st.series == "수준"].set_index("name"), st[st.series == "변화"].set_index("name")
    sts = s["stationarity"]
    st_rows = [[n, chg.how[n], f"{lev.adf_p[n]:.2f}", f"{chg.adf_p[n]:.2f}", "정상" if chg.stationary[n] else "비정상"] for n in us.VARS]
    rv20 = d["ret"].rolling(20).std() * np.sqrt(cfg.TRADING_DAYS) * 100
    charts["f_vol"] = line([("VIX", "accent", ser(d["vix"], 1)), ("NASDAQ 20일 실현변동성 (연율)", "ink", ser(rv20, 1))], 1)
    both = pd.concat([d["vix"], rv20], axis=1).dropna()
    drop_note = ", ".join(f"{k} {v}일" for k, v in s["dropped"].items())
    t_feat = tile(
        "features", "dark", "가공 · 정상성 점검", "분석에 쓰려고 바꾼 값",
        "가격과 금리를 그대로 쓰지 않고, 하루 사이의 변화로 바꿔서 분석했습니다.",
        [stat(f"{sts['n']}개", "분석한 미국 계열 (지수 5, VIX, 금리 2, 신용, 달러, 원자재 3)"),
         stat(f"{s['n']:,}일", f"모든 계열에 값이 있는 거래일 ({kdate(s['first'])} ~ {kdate(s['last'])})"),
         stat(f"{sts['changes_stationary']}/{sts['n']}", "변화로 바꾼 값이 정상으로 판정된 계열 (ADF, KPSS)"),
         stat(f"{sts['levels_stationary']}/{sts['n']}", "수준 그대로가 정상으로 판정된 계열")],
        ["정상성은 '평균과 흔들리는 폭이 시간이 지나도 크게 달라지지 않는 성질'입니다. 이 성질이 없는 값끼리 상관을 구하면 관계가 없어도 큰 숫자가 나올 수 있습니다.",
         f"수준(가격, 금리 그대로)은 {sts['n']}개 모두 두 검정을 함께 통과하지 못했습니다. "
         + (f"ADF 검정만 보면 정상 쪽인 계열({', '.join(sts['levels_adf_reject'])})도 KPSS 검정이 반대로 나와 정상으로 보지 않았습니다. " if sts["levels_adf_reject"] else "")
         + "그래서 주가지수·달러·원자재는 로그수익률, VIX는 하루 로그 변화, 금리와 Baa 스프레드는 하루 변화(%p)로 바꿨습니다.",
         f"값이 빠진 날은 {drop_note}입니다. WTI는 2020년 4월에 가격이 0 아래로 내려간 날의 수익률을 계산하지 않았습니다. 이런 날을 빼고 {s['n']:,}일로 분석했습니다.",
         f"VIX와 NASDAQ 20일 실현변동성의 상관은 {both.iloc[:, 0].corr(both.iloc[:, 1]):.2f}입니다. VIX는 '앞으로의 예상', 실현변동성은 '지난 20일의 실제'라 비슷하게 움직이지만 같은 값은 아닙니다.",
         "오른 종목 비율과 종목 수는 쓰지 않았습니다. 종목 목록이 지금 상장된 회사만 담고 있고(생존 편향) 2026년 6월 말에 끝나기 때문입니다."],
        [fig("f_vol", "VIX와 NASDAQ 실현변동성", "둘 다 1년 기준 %, 실현변동성은 과거 20일만 사용", wide=True),
         table(["계열", "바꾼 방법", "수준의 ADF p값", "변화의 ADF p값", "변화의 판정"], st_rows, {2, 3})])

    # ---------- A. 정적 상관 ----------
    xx = x.dropna()
    order = a["order"]
    cm = xx[order].corr()
    nq = pd.Series({k: v[0] for k, v in a["nasdaq"].items()}).sort_values(ascending=False)
    charts["corr_heat"] = {"type": "heat", "labels": order, "z": [vals(row, 2) for _, row in cm.iterrows()], "lo": 0, "hi": 1, "dec": 2}
    charts["corr_nq"] = {"type": "hbar", "cats": list(nq.index), "v": vals(nq, 2), "lim": 1.0, "dec": 2, "vdec": 2, "tdec": 1,
                         "tip": "NASDAQ과의 상관"}
    rate = a["nasdaq"]["10년 금리"]
    t_corr = tile(
        "corr", "parchment", "A · 정적 상관", "같은 날 함께 움직이는 정도",
        "전체 기간의 하루 변화로 구한 상관계수입니다. −1에서 +1 사이이고 0이면 관계가 없습니다.",
        [stat(f"{a['equity_mean']:.2f}", "주가지수 5개 사이의 평균 상관"),
         stat(neg(f"{a['nasdaq']['VIX'][0]:+.2f}"), "NASDAQ 수익률과 VIX 변화의 상관"),
         stat(neg(f"{rate[0]:+.2f}"), "NASDAQ 수익률과 10년 금리 변화의 상관"),
         stat(neg(f"{a['nasdaq']['달러 인덱스'][0]:+.2f}"), "NASDAQ 수익률과 달러 인덱스 수익률의 상관")],
        [f"미국 주가지수끼리는 거의 같이 움직입니다. 가장 높은 쌍은 {a['equity_max'][0]}–{a['equity_max'][1]}({a['equity_max'][2]:.2f}), "
         f"가장 낮은 쌍도 {a['equity_min'][0]}–{a['equity_min'][1]}({a['equity_min'][2]:.2f})입니다. 지수를 여러 개 넣어도 새 정보는 많지 않습니다.",
         neg(f"주가지수가 아닌 계열 가운데 NASDAQ과 관계가 가장 큰 것은 {a['other_max'][0]}({a['other_max'][1]:+.2f}), 가장 작은 것은 {a['other_min'][0]}({a['other_min'][1]:+.2f})입니다. "
             f"2020년 2~4월을 빼고 계산한 {a['other_max'][0]}와의 상관도 {a['nasdaq_calm'][a['other_max'][0]]:+.2f}입니다."),
         neg(f"금리, 달러, 금, 구리, WTI와 NASDAQ의 상관은 모두 크기가 {max(abs(a['nasdaq'][k][0]) for k in ('10년 금리', '2년 금리', '달러 인덱스', '금', '구리', 'WTI')):.2f} 이하입니다. "
             f"10년 금리는 피어슨 {rate[0]:+.2f}, 순위로 계산한 스피어만 {rate[1]:+.2f}입니다. 전체 기간으로 보면 약한 관계이고, 아래에서 보듯 시기에 따라 부호가 바뀝니다."),
         "이 숫자는 '같은 날 함께 움직였다'는 뜻입니다. 어느 쪽이 원인인지, 내일을 맞힐 수 있는지는 알려 주지 않습니다."],
        [fig("corr_heat", "상관 히트맵", "피어슨 상관계수, 비슷한 계열끼리 가까이 배치. 회색은 음수, 색이 진할수록 관계가 큼", wide=True),
         fig("corr_nq", "NASDAQ과의 상관", "하루 변화 기준, 전체 기간", wide=True)])

    # ---------- B, D. 이동·동적 상관 ----------
    rc = pd.read_parquet(us.path("corr_rolling.parquet")).set_index("date")
    dcc = pd.read_parquet(us.path("dcc.parquet")).set_index("date")
    charts["roll_eq"] = line([("다른 주가지수 4개 평균", "accent", ser(rc[us.EQUITY].mean(axis=1), 2)),
                              ("러셀 2000", "muted", ser(rc["러셀 2000"], 2))], 2)
    for cid, k in (("dcc_vix", "VIX"), ("dcc_rate", "10년 금리"), ("dcc_dxy", "달러 인덱스")):
        charts[cid] = line([("DCC 동적 상관", "accent", ser(dcc[k], 2)), ("60일 이동 상관", "muted", ser(rc[k], 2))], 2,
                           **({} if k == "VIX" else {"ref": 0}))
    be, dv, dr, dx = b["equity_mean"], dd["vars"]["VIX"], dd["vars"]["10년 금리"], dd["vars"]["달러 인덱스"]
    t_dyn = tile(
        "dynamic", "dark", "B 이동 상관 · D DCC-GARCH", "상관은 시간에 따라 변합니다",
        "NASDAQ과 다른 계열의 상관을 날짜별로 다시 계산했습니다. 각 값은 그날까지의 자료만 씁니다.",
        [stat(f"{be['min'][1]:.2f}", f"다른 주가지수와의 60일 상관 평균의 최저 ({kdate(be['min'][0])})"),
         stat(f"{be['max'][1]:.2f}", f"최고 ({kdate(be['max'][0])})"),
         stat(f"{b['10년 금리']['share_negative'] * 100:.0f}%", "NASDAQ과 10년 금리 변화의 60일 상관이 음수였던 날의 비율"),
         stat(f"{dd['persistence']:.3f}", f"DCC 지속성 a+b (a {dd['a']:.3f}, b {dd['b']:.3f})")],
        ["60일 이동 상관은 최근 60거래일만으로 구한 상관입니다. DCC-GARCH는 계열별 변동성을 먼저 걸러 낸 뒤 상관이 날마다 바뀌도록 한 모형으로, 이동 상관보다 덜 튑니다.",
         f"다른 주가지수와의 상관은 {kdate(be['max'][0])}에 {be['max'][1]:.2f}로 가장 높았고 마지막 값은 {be['last']:.2f}입니다. "
         "시장이 크게 흔들린 시기에 지수들이 한 덩어리로 움직였습니다.",
         neg(f"NASDAQ과 VIX 변화의 동적 상관은 전체 기간 내내 음수였고({dv['max'][1]:+.2f} ~ {dv['min'][1]:+.2f}), 마지막 값은 {dv['last']:+.2f}입니다."),
         neg(f"10년 금리와의 동적 상관은 {dr['min'][1]:+.2f}({kdate(dr['min'][0])})에서 {dr['max'][1]:+.2f}({kdate(dr['max'][0])}) 사이를 오갔고, "
             f"음수였던 날이 {dr['share_negative'] * 100:.0f}%입니다. '금리가 오르면 NASDAQ이 내린다'는 관계는 일부 시기에만 맞았습니다."),
         neg(f"달러 인덱스와의 동적 상관은 평균 {dx['mean']:+.2f}, 음수였던 날이 {dx['share_negative'] * 100:.0f}%입니다. "
             "부호가 바뀌는 계열을 모델에 넣을 때는 전체 기간 평균 하나로 판단하면 안 됩니다.")],
        [fig("roll_eq", "NASDAQ과 다른 주가지수의 60일 이동 상관", "S&P 500, 러셀 2000, 반도체, 다우의 평균과 러셀 2000", wide=True),
         fig("dcc_vix", "NASDAQ과 VIX 변화의 상관", "−1에 가까울수록 반대로 움직임", wide=True),
         fig("dcc_rate", "NASDAQ과 10년 금리 변화의 상관", "점선은 0. 아래면 금리가 오를 때 NASDAQ이 내림", wide=True),
         fig("dcc_dxy", "NASDAQ과 달러 인덱스의 상관", "점선은 0", wide=True)])

    # ---------- C. 직접 연결 ----------
    edges = pd.read_csv(us.path("partial_edges.csv"))
    strong = edges[edges.partial_corr.abs() >= 0.1]
    deg = pd.concat([strong.a, strong.b]).value_counts()
    charts["net_partial"] = {"type": "net", "directed": False,
                             "nodes": [{"name": n, "v": 1, "tip": f"직접 연결 {int(deg.get(n, 0))}개"} for n in us.VARS],
                             "edges": [{"a": r.a, "b": r.b, "w": abs(r.partial_corr)} for r in strong.itertuples()]}
    nq_edges = strong[(strong.a == mk) | (strong.b == mk)]
    nq_names = [r.b if r.a == mk else r.a for r in nq_edges.itertuples()]
    vix_edge = edges[((edges.a == mk) & (edges.b == "VIX")) | ((edges.a == "VIX") & (edges.b == mk))]
    vix_pc = float(vix_edge.partial_corr.iloc[0]) if len(vix_edge) else 0.0
    top = c["top"][0]
    t_net = tile(
        "network", "light", "C · 직접 연결 네트워크", "다른 계열의 영향을 뺀 직접 연결",
        "두 계열이 함께 움직이는 것이 시장 전체 때문인지, 둘 사이의 직접 관계인지 구분했습니다.",
        [stat(f"{c['n_edges']}쌍", f"남은 연결 (가능한 {c['n_possible']}쌍 중)"),
         stat(f"{c['n_strong']}쌍", "편상관 크기가 0.1 이상인 연결"),
         stat(neg(f"{top[2]:+.2f}"), f"가장 강한 연결 ({top[0]}–{top[1]})"),
         stat(f"{len(nq_names)}개", "NASDAQ에 직접 연결된 계열 (0.1 이상)")],
        ["편상관은 나머지 계열의 영향을 통제한 뒤 남는 상관입니다. GraphicalLassoCV로 약한 연결을 0으로 만들어 주요 연결만 남겼습니다"
         f"(교차검증으로 고른 규제 강도 {c['alpha']:.3f}).",
         f"NASDAQ에 직접 연결된 계열은 {', '.join(nq_names) if nq_names else '없습니다'}입니다. "
         + neg(f"단순 상관이 {a['nasdaq']['VIX'][0]:+.2f}인 VIX와의 편상관은 {vix_pc:+.2f}입니다. VIX와 NASDAQ의 관계 가운데 상당 부분은 다른 주가지수를 거쳐 설명됩니다."),
         neg(f"전체에서 가장 강한 연결은 {c['top'][0][0]}–{c['top'][0][1]}({c['top'][0][2]:+.2f})입니다. 주가지수끼리의 연결을 빼면 "
             + ", ".join(f"{r.a}–{r.b} {r.partial_corr:+.2f}" for r in strong.itertuples()
                         if not {r.a, r.b} <= {mk, *us.EQUITY} and {r.a, r.b} != {c['top'][0][0], c['top'][0][1]})
             + " 연결이 남았습니다."),
         "편상관도 같은 날의 관계입니다. 방향(누가 먼저인지)은 이 그림으로 알 수 없습니다."],
        [fig("net_partial", "직접 연결 네트워크", "편상관 크기 0.1 이상. 점 위에 마우스를 올리면 그 계열의 연결만 보임", wide=True),
         table(["계열 1", "계열 2", "편상관", "단순 상관"],
               [[r.a, r.b, neg(f"{r.partial_corr:+.2f}"), neg(f"{r.corr:+.2f}")] for r in edges.head(10).itertuples()], {2, 3})])

    # ---------- E. 그랜저 ----------
    gr = pd.read_csv(us.path("granger.csv"))
    sig = gr[gr.significant]
    outd, ind = sig.cause.value_counts(), sig.effect.value_counts()
    eq_set = [mk, *us.EQUITY]
    to_mk = sig[sig.effect == mk]
    show = sig.head(25)
    charts["net_granger"] = {"type": "net", "directed": True,
                             "nodes": [{"name": n, "v": 1, "tip": f"앞서는 관계 {int(outd.get(n, 0))}개 · 뒤따르는 관계 {int(ind.get(n, 0))}개"}
                                       for n in us.VARS],
                             "edges": [{"a": r.cause, "b": r.effect, "w": r.f} for r in show.itertuples()]}
    late_names = ["Baa 스프레드", "달러 인덱스", "구리", "WTI", "금", "10년 금리", "2년 금리"]
    eq_to_other = sig[sig.cause.isin(eq_set) & sig.effect.isin(late_names)]
    t_gr = tile(
        "granger", "parchment", "E · VAR와 그랜저 인과", "어제의 움직임이 오늘을 설명하는가",
        "한 계열의 지난 며칠 변화가 다른 계열의 오늘 변화를 설명하는지 검정했습니다.",
        [stat(f"{e['lag_aic']} · {e['lag_bic']}", "VAR 시차 선택 (AIC · BIC, 최대 5)"),
         stat(f"{e['n_significant']}쌍", f"유의한 방향 ({e['n_tests']}쌍 중, FDR 5%)"),
         stat(f"{len(to_mk)}쌍", "그중 '다른 계열 → NASDAQ' 방향"),
         stat(f"{int(to_mk.significant_late.sum())}쌍", f"그 가운데 {e['robust_from'][:4]}년 이후 표본에서도 유의한 쌍")],
        [f"그랜저 인과는 '원인'이 아니라 '과거 값이 예측에 도움이 되는가'를 보는 검정입니다. {e['n_tests']}번 검정하면 우연히 유의한 쌍이 생기므로 거짓 발견 비율(FDR)로 보정했습니다. "
         f"시차는 AIC가 고른 {e['granger_lag']}일을 썼습니다(BIC는 {e['lag_bic']}일을 골랐습니다).",
         f"유의한 {e['n_significant']}쌍 가운데 {len(eq_to_other)}쌍은 '주가지수 → 신용 스프레드·달러·금리·원자재' 방향입니다. "
         "이것을 주식이 다른 시장을 이끈다고 읽으면 안 됩니다. 금리와 Baa 스프레드, 선물 가격은 주식시장 마감(뉴욕 오후 4시)보다 이른 시각 기준으로 기록되는 경우가 많아, "
         "늦게 끝나는 주가지수가 '하루 앞선' 것처럼 보일 수 있습니다. 이 자료만으로는 실제 선행과 기록 시각 차이를 구분할 수 없습니다.",
         f"NASDAQ을 뒤따르게 하는 방향은 {len(to_mk)}쌍({', '.join(to_mk.cause) if len(to_mk) else '없음'})입니다. "
         f"{e['robust_from'][:4]}년 이후({e['n_late']:,}일)만으로 다시 검정하면 이 가운데 "
         + (f"{int(to_mk.significant_late.sum())}쌍만 남습니다. " if to_mk.significant_late.sum() else "하나도 남지 않습니다. ")
         + f"전체로는 {e['n_significant']}쌍 중 {e['n_significant_late']}쌍이 남습니다. 표본이 줄어 검정이 무뎌진 영향도 있지만, 시기를 바꾸면 사라지는 관계는 예측에 쓰기 어렵습니다.",
         "이 검정은 변동성이 일정하다고 가정합니다. 실제로는 크게 움직이는 시기가 몰려 있어 유의한 쌍이 실제보다 많이 나올 수 있습니다. "
         "다음 날 NASDAQ을 맞히는 데 쓸 수 있는 안정적인 선행 관계는 확인하지 못했습니다."],
        [fig("net_granger", "유의한 그랜저 방향 (F 통계량 상위 25개)", "화살표: 앞서는 쪽 → 뒤따르는 쪽", wide=True),
         table(["앞서는 쪽", "뒤따르는 쪽", "F 통계량", "보정 p값", "1일 뒤 방향", f"{e['robust_from'][:4]}년 이후"],
               [[r.cause, r.effect, f"{r.f:.1f}", f"{r.p_fdr:.4f}", "같은 방향" if r.coef > 0 else "반대 방향",
                 "유의" if r.significant_late else "유의하지 않음"] for r in sig.head(10).itertuples()], {2, 3})])

    # ---------- F. 파급효과 ----------
    sm = pd.read_parquet(us.path("conn_summary.parquet")).set_index("name")
    net = sm.net.sort_values(ascending=False)
    tb = pd.read_parquet(us.path("conn_table.parquet")).loc[net.index, net.index]
    pairs = pd.read_parquet(us.path("conn_pairs.parquet"))
    roll = pd.read_parquet(us.path("conn_rolling.parquet")).set_index("date")
    off = tb.to_numpy()[~np.eye(len(tb), dtype=bool)]
    charts["conn_net"] = {"type": "hbar", "cats": list(net.index), "v": vals(net, 1), "lim": float(np.ceil(net.abs().max() / 10) * 10),
                          "dec": 1, "vdec": 1, "tdec": 0, "unit": "%p", "tip": "NET"}
    charts["conn_roll"] = line([("전체 연결성", "accent", vals(roll.total.reindex(dates).ffill(limit=cfg.ROLL_CONN_STEP - 1), 1))], 1, "%")
    charts["conn_heat"] = {"type": "heat", "labels": list(net.index), "z": [vals(row, 1) for _, row in tb.iterrows()], "lo": 0,
                           "hi": float(np.ceil(off.max())), "dec": 1, "unit": "%", "row": "받는 쪽: ", "col": "주는 쪽: "}
    charts["net_spill"] = {"type": "net", "directed": True,
                           "nodes": [{"name": n, "v": float(net[n]), "tip": neg(f"NET {net[n]:+.1f}%p (TO {sm.to[n]:.1f}, FROM {sm['from'][n]:.1f})")}
                                     for n in net.index],
                           "edges": [{"a": r.source, "b": r.target, "w": r.net} for r in pairs.head(20).itertuples()]}
    givers, takers = list(net[net > 0].index[:3]), list(net.index[-3:][::-1])
    t_conn = tile(
        "spillover", "dark", "F · 파급효과 (Diebold-Yilmaz 연결성)", "누가 주고 누가 받는가",
        "한 계열의 충격이 다른 계열의 변동을 얼마나 설명하는지 계산했습니다.",
        [stat(f"{f['total']:.1f}%", f"전체 연결성 (VAR 시차 {f['lag']}, 예측기간 {f['H']}일)"),
         stat(f"{net.index[0]}", neg(f"순 파급이 가장 큰 계열 (NET {net.iloc[0]:+.1f}%p)")),
         stat(f"{net.index[-1]}", neg(f"가장 많이 받는 계열 (NET {net.iloc[-1]:+.1f}%p)")),
         stat(f"{rl['min'][1]:.0f}~{rl['max'][1]:.0f}%", f"{rl['window']}일 이동 창으로 본 전체 연결성의 범위")],
        ["전체 연결성은 '각 계열의 예측오차 변동 중 다른 계열의 충격이 설명하는 몫'의 평균입니다. TO는 남에게 준 몫, FROM은 남에게서 받은 몫, NET은 TO − FROM입니다. "
         "계산 방법(GFEVD, 일반화 예측오차 분산분해)은 KOSPI 분석에서 검산한 코드를 그대로 썼습니다.",
         f"<strong>읽을 때 주의할 점:</strong> VAR 계수를 0으로 두고 계산해도 전체 연결성이 {f['total_no_lag']:.1f}%로 거의 같습니다(차이 {abs(f['total'] - f['total_no_lag']):.1f}%p). "
         "이 값의 대부분은 '같은 날 함께 움직이는 정도'이고, '며칠에 걸쳐 충격이 옮겨 가는 경로'가 아닙니다.",
         f"NET이 큰 계열({', '.join(givers)})은 여러 계열과 고르게 함께 움직이는 쪽이고, NET이 가장 낮은 계열({', '.join(takers)})은 받는 몫이 더 큰 쪽입니다. "
         f"자기 변동을 스스로 가장 많이 설명하는 계열은 {pd.Series(np.diag(tb), index=tb.index).idxmax()}({np.diag(tb).max():.0f}%)입니다.",
         f"이동 창으로 보면 전체 연결성은 {kdate(rl['min'][0])}에 {rl['min'][1]:.1f}%로 가장 낮았고, {kdate(rl['max'][0])}에 {rl['max'][1]:.1f}%로 가장 높았습니다. "
         f"마지막 값은 {rl['last']:.1f}%로 평균({rl['mean']:.1f}%)보다 {'높습니다' if rl['last'] > rl['mean'] else '낮습니다'}."],
        [fig("conn_net", "계열별 순 파급 (NET)", "양수: 주는 쪽, 음수: 받는 쪽", wide=True),
         fig("net_spill", "쌍별 순 파급 상위 20개", "화살표: 주는 쪽 → 받는 쪽. 회색 점은 NET이 음수", wide=True),
         fig("conn_roll", "전체 연결성의 변화", f"{rl['window']}일 이동 창, {rl['step']}거래일마다 계산", wide=True),
         fig("conn_heat", "파급효과 표", "행: 받는 쪽, 열: 주는 쪽, 단위 %. 대각선은 자기 자신", wide=True)])

    # ---------- G. 국면 ----------
    rg = pd.read_parquet(us.path("regime.parquet")).set_index("date")
    charts["regime_close"] = {"type": "line", "log": True, "ticks": [5000, 7000, 10000, 14000, 20000, 28000], "dec": 0,
                              "series": [{"name": "NASDAQ 종가", "role": "ink", "v": vals(d["close"], 1)}]}
    charts["regime"] = line([("NASDAQ 수익률만 쓴 모형", "accent", ser(rg.p_high_filtered, 1, 100))], 1, "%", ref=50)
    charts["regime2"] = line([("VIX 변화를 함께 넣은 모형", "accent", ser(rg.p_high_filtered_2v, 1, 100))], 1, "%", ref=50)
    last_p = float(rg.p_high_filtered.iloc[-1]) * 100
    t_reg = tile(
        "regime", "light", "G · 변동성 국면", "평온한 시기와 흔들리는 시기",
        "NASDAQ 수익률을 변동성이 다른 두 국면으로 나눴습니다.",
        [stat(f"{g['sigma_low_daily_pct']:.2f}%", "평온 국면의 하루 변동성"),
         stat(f"{g['sigma_high_daily_pct']:.2f}%", "고변동성 국면의 하루 변동성"),
         stat(f"{g['share_high'] * 100:.0f}%", "전체 기간 중 고변동성 국면의 비율"),
         stat(f"{1 / (1 - g['stay_high']):.0f}일", "고변동성 국면이 한번 시작되면 이어지는 평균 기간")],
        ["마르코프 전환 모형(2국면, 분산 전환)을 썼습니다. 위 숫자 네 개는 NASDAQ 수익률 하나만 넣은 모형의 값입니다.",
         neg(f"하루 평균 수익률은 평온 국면 {g['mean_low_pct']:+.2f}%, 고변동성 국면 {g['mean_high_pct']:+.2f}%입니다. "
             f"고변동성 국면으로 판정된 날의 VIX 평균은 {g['vix_high']:.1f}, 평온 국면은 {g['vix_low']:.1f}입니다."),
         f"그림의 확률은 그날까지의 정보만 쓴 값(필터 확률)입니다. 마지막 날({ymd(dates[-1])})의 고변동성 확률은 {last_p:.0f}%입니다. "
         "다만 모형의 모수는 전체 기간으로 한 번 추정했으므로, 이 확률을 예측 모델의 입력으로 쓰려면 날짜별로 다시 추정해야 합니다.",
         neg(f"NASDAQ 수익률과 VIX 변화를 함께 넣은 2변수 모형에서는 NASDAQ 하루 변동성이 평온 국면 {g2['sigma_low_daily_pct']:.2f}%, 고변동성 국면 {g2['sigma_high_daily_pct']:.2f}%이고, "
             f"VIX 하루 변화의 크기는 {g2['vix_sd_low_pct']:.1f}%와 {g2['vix_sd_high_pct']:.1f}%입니다. 두 변수의 상관은 평온 국면 {g2['corr_low']:+.2f}, 고변동성 국면 {g2['corr_high']:+.2f}입니다."),
         f"2변수 모형은 전체의 {g2['share_high'] * 100:.0f}%를 고변동성 국면으로 봤고, 두 모형이 같은 국면으로 판정한 날은 {g2['same_state'] * 100:.0f}%입니다. "
         f"고변동성 국면이 이어지는 평균 기간은 {1 / (1 - g2['stay_high']):.0f}일로 NASDAQ만 쓴 모형({1 / (1 - g['stay_high']):.0f}일)보다 짧습니다. "
         "VIX가 하루 크게 움직이면 바로 반응하기 때문에 더 자주 바뀝니다.",
         "국면은 '얼마나 크게 흔들리는 시기인가'를 알려 줄 뿐, 오를지 내릴지를 알려 주지는 않습니다."],
        [fig("regime_close", "NASDAQ 종가", "세로축은 로그 눈금", wide=True),
         fig("regime", "고변동성 국면 확률 (NASDAQ 수익률)", "필터 확률, 점선은 50%", wide=True),
         fig("regime2", "고변동성 국면 확률 (NASDAQ 수익률 + VIX 변화)", "필터 확률, 점선은 50%", wide=True)])

    # ---------- I. 웨이블릿 ----------
    wb = pd.read_parquet(us.path("wavelet_bands.parquet"))
    pick = [f"{p0}~{p1}일" for p0, p1 in (cfg.WAVELET_BANDS[0], cfg.WAVELET_BANDS[2], cfg.WAVELET_BANDS[4])]
    for key, cid in (("VIX", "w_vix"), ("10년 금리", "w_rate")):
        gb = wb[wb.pair == key].set_index("date")
        charts[cid] = line([(f"주기 {col}", role, ser(gb[col].rolling(20, min_periods=10).mean(), 2))
                            for col, role in zip(pick, ("accent", "ink", "muted"))], 2)
    wv, wr = w["VIX"], w["10년 금리"]
    desc = lambda v: "같은 방향" if v > 0.5 else "반대 방향" if v < -0.5 else "뚜렷하지 않음"  # noqa: E731
    w_rows = [[rv_["band"], f"{rv_['mean_coh']:.2f}", f"{rv_['share_above'] * 100:.0f}%", desc(rv_["cos_phase"]),
               f"{rr_['mean_coh']:.2f}", f"{rr_['share_above'] * 100:.0f}%", desc(rr_["cos_phase"]), f"{rv_['noise95']:.2f}"]
              for rv_, rr_ in zip(wv, wr)]
    top_v, low_v = max(wv, key=lambda r: r["share_above"]), min(wv, key=lambda r: r["share_above"])
    top_r, low_r = max(wr, key=lambda r: r["share_above"]), min(wr, key=lambda r: r["share_above"])
    t_wave = tile(
        "wavelet", "parchment", "I · 웨이블릿 코히어런스", "주기별로 나눠 본 동조",
        "며칠 단위의 짧은 움직임과 몇 달 단위의 긴 움직임을 나눠서, NASDAQ과 얼마나 함께 움직였는지 봤습니다.",
        [stat(f"{top_v['share_above'] * 100:.0f}%", f"NASDAQ–VIX: 우연 수준을 넘은 구간이 가장 많은 주기 ({top_v['band']})"),
         stat(f"{np.mean([r['mean_coh'] for r in wv]):.2f}", "NASDAQ–VIX 평균 코히어런스 (0~1)"),
         stat(f"{top_r['share_above'] * 100:.0f}%", f"NASDAQ–10년 금리: 우연 수준을 넘은 구간이 가장 많은 주기 ({top_r['band']})"),
         stat(f"{np.mean([r['mean_coh'] for r in wr]):.2f}", "NASDAQ–10년 금리 평균 코히어런스")],
        ["코히어런스는 0에서 1 사이 값입니다. 특정 주기(예: 16~32일 단위의 오르내림)에서 두 계열이 얼마나 일정한 관계로 움직였는지를 날짜별로 보여 줍니다.",
         f"서로 무관한 두 계열도 코히어런스가 0이 아닙니다. 그래서 무관한 백색잡음 쌍 {s['I']['sims']}개로 '우연 수준(95%)'을 구해 기준으로 삼았습니다. 무관하다면 기준을 넘는 구간은 5% 안팎이어야 합니다.",
         f"NASDAQ–VIX 변화는 기준을 넘는 구간이 {low_v['share_above'] * 100:.0f}%({low_v['band']})에서 {top_v['share_above'] * 100:.0f}%({top_v['band']}) 사이이고, "
         + ("모든 주기에서 방향이 반대입니다. 며칠 단위부터 1년 가까운 주기까지 고르게 반대로 움직였습니다." if all(r["cos_phase"] < -0.5 for r in wv)
            else "방향은 주기에 따라 다릅니다."),
         f"NASDAQ–10년 금리 변화는 기준을 넘는 구간이 {low_r['share_above'] * 100:.0f}%({low_r['band']})에서 {top_r['share_above'] * 100:.0f}%({top_r['band']}) 사이입니다. "
         "우연 수준(5%)보다 조금 많은 정도이고 "
         + ("방향도 뚜렷하지 않습니다. " if all(abs(r["cos_phase"]) <= 0.5 for r in wr) else "방향은 주기에 따라 다릅니다. ")
         + "어느 주기에서도 금리와 NASDAQ이 일정한 관계로 움직였다고 보기 어렵습니다.",
         "긴 주기는 자료의 앞뒤 끝에서 값을 믿기 어려워 그 구간을 뺐습니다. 그래서 긴 주기 선은 양 끝이 비어 있습니다. 이 분석도 같은 시기의 동조를 볼 뿐, 앞뒤 관계를 말하지 않습니다."],
        [fig("w_vix", "NASDAQ과 VIX 변화의 코히어런스", "주기 구간별 평균을 20일 이동평균으로 고르게 한 값", wide=True),
         fig("w_rate", "NASDAQ과 10년 금리 변화의 코히어런스", "주기 구간별 평균을 20일 이동평균으로 고르게 한 값", wide=True),
         table(["주기", "VIX 평균", "기준 넘은 비율", "방향", "10년 금리 평균", "기준 넘은 비율", "방향", "우연 수준(95%)"], w_rows, {1, 2, 4, 5, 7})])

    # ---------- 핵심 결과 ----------
    key_items = [
        f"<strong>가공:</strong> 수준 그대로는 {sts['n']}개 계열 모두 정상성 검정을 통과하지 못했고, 하루 변화로 바꾼 값은 {sts['changes_stationary']}개가 통과했습니다. 모든 관계 분석은 하루 변화로 했습니다.",
        neg(f"<strong>같은 날의 관계:</strong> 미국 주가지수 5개의 평균 상관은 {a['equity_mean']:.2f}, NASDAQ과 VIX 변화의 상관은 {a['nasdaq']['VIX'][0]:+.2f}입니다. "
            f"금리·달러·원자재와의 상관은 크기가 모두 {max(abs(a['nasdaq'][k][0]) for k in ('10년 금리', '2년 금리', '달러 인덱스', '금', '구리', 'WTI')):.2f} 이하입니다."),
        neg(f"<strong>변하는 관계:</strong> NASDAQ과 10년 금리 변화의 동적 상관은 {dr['min'][1]:+.2f}에서 {dr['max'][1]:+.2f} 사이를 오갔고 음수였던 날이 {dr['share_negative'] * 100:.0f}%입니다. 금리와 주가의 관계는 시기에 따라 부호가 바뀝니다."),
        f"<strong>선행 관계:</strong> {e['n_tests']}쌍 중 {e['n_significant']}쌍이 유의했지만, 다수는 값이 정해지는 시각이 달라 생긴 것으로 보이는 방향이고, "
        f"'다른 계열 → NASDAQ' {len(to_mk)}쌍 중 {e['robust_from'][:4]}년 이후에도 남는 것은 {int(to_mk.significant_late.sum())}쌍입니다. 다음 날 NASDAQ을 맞히는 안정적인 관계는 확인하지 못했습니다.",
        f"<strong>파급효과:</strong> 전체 연결성은 {f['total']:.1f}%이고 시차 효과를 빼도 {f['total_no_lag']:.1f}%입니다. 대부분이 같은 날의 동조입니다. "
        f"이동 창으로 보면 {kdate(rl['max'][0])}에 {rl['max'][1]:.1f}%로 가장 높았습니다.",
        f"<strong>국면:</strong> 하루 변동성이 {g['sigma_low_daily_pct']:.2f}%인 평온 국면과 {g['sigma_high_daily_pct']:.2f}%인 고변동성 국면으로 나뉘고, 고변동성 국면이 전체의 {g['share_high'] * 100:.0f}%입니다.",
        f"<strong>주기별 동조:</strong> NASDAQ–VIX는 모든 주기에서 우연 수준을 넘는 구간이 {low_v['share_above'] * 100:.0f}% 이상이고, NASDAQ–10년 금리는 {top_r['share_above'] * 100:.0f}% 이하입니다.",
    ]
    key = section("findings", "parchment", "요약", "핵심 결과",
                  f"미국 거래일 {s['n']:,}일, 계열 {sts['n']}개로 본 결과입니다.",
                  '<ol class="findings">' + "".join(f"<li>{i}</li>" for i in key_items) + "</ol>")

    hero = (
        '<section class="tile light hero"><div class="inner"><h1>미국 시장 자료 가공과 관계 분석</h1>'
        f'<p class="lead">NASDAQ과 미국 시장 계열 {sts["n"] - 1}개의 {dates[0].year}~{dates[-1].year}년 일별 자료로 연결 구조를 살펴봤습니다.</p>'
        '<p class="cta"><a class="btn-primary" href="#findings">핵심 결과 보기</a>'
        '<a class="btn-secondary" href="../eda/nasdaq_eda.html">데이터 EDA</a></p>'
        f'<div class="stats">{stat(f"{s["n"]:,}일", "분석한 거래일")}{stat(f"{sts["n"]}개", "분석한 계열")}'
        f'{stat(f"{f["total"]:.1f}%", "계열 간 전체 연결성")}{stat(f"{e["n_significant"]}쌍", f"유의한 선행 관계 ({e["n_tests"]}쌍 중)")}</div></div></section>')

    body = hero + key + t_feat + t_corr + t_dyn + t_net + t_gr + t_conn + t_reg + t_wave
    return {"dates": [f"{ts:%Y-%m-%d}" for ts in dates], "charts": charts}, body


def main() -> None:
    """페이지를 만들어 저장합니다."""
    data, body = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", TITLE).replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"저장: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
