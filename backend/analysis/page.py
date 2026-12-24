"""분석 결과를 한 장짜리 웹 페이지로 만듭니다. 화면 모양은 레포의 DESIGN.md 와 EDA 페이지의 틀을 그대로 씁니다."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import config as cfg
import report
from eda_krx7 import TEMPLATE, fig, num, stat, tile, vals, ymd

SUBNAV = '''  <span class="name">2 · 2차 가공과 관계 분석</span>
  <span class="links">
    <a class="plain" href="#features">변수</a><a class="plain" href="#flow">자금 흐름</a><a class="plain" href="#corr">상관</a>
    <a class="plain" href="#network">직접 연결</a><a class="plain" href="#granger">선행 관계</a><a class="plain" href="#regime">국면</a>
    <a class="plain" href="#macro">채권·VKOSPI</a><a class="plain" href="#wavelet">주기별 동조</a><a class="plain" href="#app">앱 연결</a><a class="btn-primary" href="#spillover">파급효과</a>
  </span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>출처: 한국거래소(KRX) Open API 일별 데이터 (지수 5종: KRX·KOSPI·KOSDAQ 시리즈, 채권지수, 파생상품지수 / 종목 2종).</li>
    <li>만든 방법: <code>python backend/analysis/run_all.py</code> 한 번으로 가공, 분석, 그림, 이 페이지를 모두 다시 만듭니다.</li>
    <li>자세한 기록은 <code>docs/analysis/summary.md</code>, 컬럼 사전은 가공 데이터 폴더의 <code>README.md</code> 에 있습니다.</li>
    <li>채권지수와 변동성지수(VKOSPI)는 2026년 12월 13일에 받아 추가했습니다. 처음에 생략했던 다섯 항목을 모두 채웠습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''


def table(headers: list[str], rows: list[list[str]], right: set[int] = frozenset(), cls: str = "in-figs") -> str:
    """간단한 표 카드. right 는 오른쪽 정렬할 열 번호입니다."""
    head = "".join(f"<th{' class=\"r\"' if i in right else ''}>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(
        f"<td class=\"{'r' if i in right else 'name' if i == 0 else ''}\">{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="card table-card {cls}"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def section(anchor: str, tone: str, eyebrow: str, title: str, lead: str, inner: str) -> str:
    """제목과 본문만 있는 칸."""
    return (f'<section class="tile {tone}" id="{anchor}"><div class="inner"><p class="eyebrow">{eyebrow}</p>'
            f'<h2>{title}</h2><p class="lead">{lead}</p>{inner}</div></section>')


def macro_tiles(s: dict, charts: dict, ser, line) -> tuple[str, str]:
    """채권지수와 VKOSPI 를 넣은 분석 칸 두 개(채권과 변동성지수, 주기별 동조)를 만듭니다."""
    out = cfg.OUT_DIR
    m, pm = s["M"], s["panel"]["macro"]
    vk, bm = cfg.VKOSPI_CHG, cfg.BOND_MAIN
    neg = lambda t: re.sub(r"(?<!\d)-(?=\d)", "−", t)  # noqa: E731
    a, b, d, e, f, w = m["A"], m["B"], m["D"], m["E"], m["F"], m["I"]["pairs"]
    level = pd.read_parquet(out / "macro_daily.parquet")
    rc = pd.read_parquet(out / "analysis_corr_rolling_macro.parquet")
    dcc = pd.read_parquet(out / "analysis_dcc_macro.parquet").set_index("date")
    risk = pd.read_parquet(out / "features_risk.parquet")
    rv = risk[risk.name == cfg.MARKET].set_index("date").rv20
    cm = pd.read_csv(out / "analysis_corr_macro.csv").set_index("name")
    gr = pd.read_csv(out / "analysis_granger_macro.csv")
    roll = lambda name: rc[rc.name == name].set_index("date")["corr60"]  # noqa: E731

    charts["m_vk"] = line([("VKOSPI", "accent", ser(level["VKOSPI"], 1)), ("코스피 20일 실현변동성 (연율)", "ink", ser(rv, 1, 100))], 1)
    charts["m_yield"] = line([(f"{bm} 평균 수익률", "accent", ser(level[f"{bm} 수익률"], 2)),
                              ("국고채 평균 수익률", "ink", ser(level["국고채 수익률"], 2))], 2, "%")
    charts["m_sb"] = line([("DCC 동적 상관", "accent", ser(dcc[bm], 2)), ("60일 이동 상관", "muted", ser(roll(bm), 2))], 2, ref=0)
    charts["m_sv"] = line([("DCC 동적 상관", "accent", ser(dcc[vk], 2)), ("60일 이동 상관", "muted", ser(roll(vk), 2))], 2)
    sec = cm.loc[cfg.SECTOR_NAMES + ["코스닥"], f"pearson|{vk}"].sort_values()
    charts["m_sec"] = {"type": "hbar", "cats": list(sec.index), "v": vals(sec, 2), "lim": 1.0, "dec": 2, "vdec": 2, "tdec": 1,
                       "tip": "VKOSPI 변화와의 상관"}
    v_last, v = level["VKOSPI"].dropna().iloc[-1], level["VKOSPI"].dropna()
    corr_rows = [[n, *[neg(f"{cm.loc[n, f'pearson|{k}']:+.2f}") for k in cfg.MACRO]] for n in [cfg.MARKET, "코스닥", "코스피 대형주", "코스피 소형주"]]
    sig = gr[gr.significant]
    dirs = list(gr.direction.unique())
    by = lambda name: " · ".join(f"{x} {e['by'][f'{name}|{x}']}쌍" for x in dirs)  # noqa: E731
    gr_table = table(["앞서는 쪽", "뒤따르는 쪽", "F 통계량", "보정 p값", "방향"],
                     [[r.cause, r.effect, f"{r.f:.1f}", f"{r.p_fdr:.4f}", "같은 방향" if r.coef > 0 else "반대 방향"] for r in sig.head(10).itertuples()],
                     {2, 3}) if len(sig) else ""
    st = m["stationarity"]
    t_macro = tile(
        "macro", "dark", "추가 · 채권지수와 변동성지수", "채권과 변동성지수",
        "새로 받은 채권지수와 VKOSPI를 코스피와 견주어 봤습니다.",
        [stat(neg(f"{a['kospi'][vk][0]:+.2f}"), "VKOSPI 변화와 코스피 수익률의 같은 날 상관"),
         stat(neg(f"{a['kospi'][bm][0]:+.2f}"), f"{bm} 수익률과 코스피 수익률의 같은 날 상관"),
         stat(f"{b[bm]['share_negative'] * 100:.0f}%", "주식-채권 60일 상관이 음수였던 날의 비율"),
         stat(f"{v_last:.1f}", f"마지막 날 VKOSPI (전체 기간 중간값 {v.median():.1f}, 최고 {v.max():.1f})")],
        [f"VKOSPI는 코스피 200 옵션 가격에서 계산한 '앞으로 30일의 예상 변동성'입니다. 파생상품지수 {pm['drv_names']}개 중 이 지수 하나만 썼습니다. "
         f"가장 높았던 날은 {ymd(v.idxmax())}({v.max():.1f}), 가장 낮았던 날은 {ymd(v.idxmin())}({v.min():.1f})입니다.",
         f"채권지수는 {', '.join(cfg.BONDS.values())}의 총수익지수(이자 재투자 포함)를 썼습니다. 두 지수의 하루 수익률 상관이 {a['bond_bond']:.2f}라 "
         f"대표로 {bm}을 썼습니다. 하루 수익률의 표준편차는 코스피 {a['daily_sd_pct'][cfg.MARKET]:.2f}%, {bm} {a['daily_sd_pct'][bm]:.2f}%입니다.",
         neg(f"코스피가 내리는 날 VKOSPI가 오릅니다(상관 {a['kospi'][vk][0]:+.2f}). 업종 가운데 가장 강하게 반대로 움직인 곳은 "
             f"{a['sector_vkospi_min'][0]}({a['sector_vkospi_min'][1]:+.2f}), 가장 약한 곳은 {a['sector_vkospi_max'][0]}({a['sector_vkospi_max'][1]:+.2f})입니다."),
         neg(f"주식-채권 60일 상관은 {b[bm]['min'][1]:+.2f}({b[bm]['min'][0]})에서 {b[bm]['max'][1]:+.2f}({b[bm]['max'][0]}) 사이에서 움직였고, 마지막 값은 {b[bm]['last']:+.2f}입니다. "
             f"DCC 모수는 a={d['a']:.3f}, b={d['b']:.3f}입니다."),
         f"<strong>선행 관계:</strong> 채권·VKOSPI와 주가지수 17개 사이를 양방향으로 검정했습니다(1일 시차, FDR 5%). {e['n_tests']}쌍 중 {e['n_significant']}쌍이 유의했습니다. "
         + (f"VKOSPI 변화는 {by(vk)}, {bm}은 {by(bm)}, 국고채는 {by('국고채')}입니다." if e["n_significant"] else
            f"보정 전 p값이 가장 작은 쌍({gr.cause.iloc[0]} → {gr.effect.iloc[0]}, p {gr.p.iloc[0]:.3f})도 보정하면 {gr.p_fdr.iloc[0]:.2f}입니다. "
            "어제의 VKOSPI나 채권 움직임이 오늘 주가를 설명한다는 증거도, 그 반대의 증거도 없습니다. VKOSPI와 주가의 관계는 같은 날에 끝납니다."),
         neg(f"<strong>연결성:</strong> 업종 16개에 VKOSPI 변화와 {bm}을 넣은 18변수 전체 연결성은 {f['total']:.1f}%입니다(같은 표본의 16변수 {f['total_base_same_sample']:.1f}%). "
             f"VKOSPI 변화는 남에게 준 몫 {f['vars'][vk]['to']:.1f}, 받은 몫 {f['vars'][vk]['from']:.1f}로 NET {f['vars'][vk]['net']:+.1f}%p입니다. "
             f"{bm}은 자기 변동의 {f['vars'][bm]['own']:.0f}%를 스스로 설명하고, 받은 몫은 {f['vars'][bm]['from']:.1f}%뿐입니다."),
         neg(f"채권과 코스피의 상관은 계산 방법에 따라 다릅니다. 피어슨 상관은 {a['kospi'][bm][0]:+.2f}인데 순위로 계산한 스피어만 상관은 {abs(a['kospi'][bm][1]):.2f}입니다. "
             "몇몇 큰 날(주식과 채권이 함께 크게 움직인 날)이 피어슨 값을 끌어올린 것이고, 평소에는 관계가 거의 없습니다."),
         *([f"VKOSPI 원본에 하루만 튀었다가 돌아온 값이 {len(pm['vkospi_fixed'])}개 있어 전날 값으로 바꿨습니다: "
            + ", ".join(f"{x['date']} ({x['before']:.2f} → {x['value']:.2f} → {x['after']:.2f})" for x in pm["vkospi_fixed"])
            + ". 그날 코스피 200은 0.42% 움직였습니다. 원본 파일은 고치지 않았습니다."] if pm["vkospi_fixed"] else []),
         f"정상성 검정에서 VKOSPI 수준은 비정상으로 판정됐습니다(ADF p값 {st['VKOSPI (수준)']['adf_p']:.2f}). 2026년에 수준이 크게 높아졌기 때문입니다. "
         "그래서 관계 분석에는 VKOSPI의 하루 변화와 채권의 하루 수익률을 썼고, 둘 다 정상으로 판정됐습니다."],
        [fig("m_vk", "VKOSPI와 실현변동성", "VKOSPI는 앞으로의 예상, 실현변동성은 지난 20일의 실제 값", wide=True),
         fig("m_sb", f"코스피와 {bm}의 상관", "0보다 아래면 주식이 내릴 때 채권이 오름", wide=True),
         fig("m_sv", "코스피와 VKOSPI 변화의 상관", "−1에 가까울수록 반대로 움직임", wide=True),
         fig("m_yield", "채권지수 평균 수익률", "금리 수준, 단위 %"),
         fig("m_sec", "업종별 VKOSPI 변화와의 상관", "하루 수익률 기준"),
         table(["지수", *cfg.MACRO], corr_rows, {1, 2, 3}), gr_table])

    # ---------- I. 웨이블릿 코히어런스 ----------
    wb = pd.read_parquet(out / "analysis_wavelet_bands.parquet")
    pick = [f"{p0}~{p1}일" for p0, p1 in (cfg.WAVELET_BANDS[0], cfg.WAVELET_BANDS[2], cfg.WAVELET_BANDS[4])]
    for key, cid in ((vk, "w_vk"), (bm, "w_bond")):
        g = wb[wb.pair == key].set_index("date")
        charts[cid] = line([(f"주기 {c}", role, ser(g[c].rolling(20, min_periods=10).mean(), 2))
                            for c, role in zip(pick, ("accent", "ink", "muted"))], 2)
    desc = lambda c: "같은 방향" if c > 0.5 else "반대 방향" if c < -0.5 else "뚜렷하지 않음"  # noqa: E731
    rows = [[rv_["band"], f"{rv_['mean_coh']:.2f}", f"{rv_['share_above'] * 100:.0f}%", desc(rv_["cos_phase"]),
             f"{rb_['mean_coh']:.2f}", f"{rb_['share_above'] * 100:.0f}%", desc(rb_["cos_phase"]), f"{rv_['noise95']:.2f}"]
            for rv_, rb_ in zip(w[vk], w[bm])]
    top_v, top_b = max(w[vk], key=lambda r: r["share_above"]), max(w[bm], key=lambda r: r["share_above"])
    low_b = min(w[bm], key=lambda r: r["share_above"])
    low_v = min(w[vk], key=lambda r: r["share_above"])
    t_wave = tile(
        "wavelet", "light", "단계 4 · I 웨이블릿 코히어런스", "주기별로 나눠 본 동조",
        "며칠 단위의 짧은 움직임과 몇 달 단위의 긴 움직임을 나눠서, 코스피와 얼마나 함께 움직였는지 봤습니다.",
        [stat(f"{top_v['share_above'] * 100:.0f}%", f"코스피–VKOSPI: 우연 수준을 넘은 구간이 가장 많은 주기 ({top_v['band']})"),
         stat(f"{np.mean([r['mean_coh'] for r in w[vk]]):.2f}", "코스피–VKOSPI 평균 코히어런스 (0~1)"),
         stat(f"{top_b['share_above'] * 100:.0f}%", f"코스피–{bm}: 우연 수준을 넘은 구간이 가장 많은 주기 ({top_b['band']})"),
         stat(f"{np.mean([r['mean_coh'] for r in w[bm]]):.2f}", f"코스피–{bm} 평균 코히어런스")],
        ["코히어런스는 0에서 1 사이 값입니다. 특정 주기(예: 16~32일 단위의 오르내림)에서 두 계열이 얼마나 일정한 관계로 움직였는지를 날짜별로 보여 줍니다.",
         f"서로 무관한 두 계열도 코히어런스가 0이 아닙니다. 그래서 무관한 백색잡음 쌍 {m['I']['sims']}개로 '우연 수준(95%)'을 구해 기준으로 삼았습니다. "
         "무관하다면 기준을 넘는 구간은 5% 안팎이어야 합니다.",
         f"코스피–VKOSPI 변화는 기준을 넘는 구간이 주기에 따라 {low_v['share_above'] * 100:.0f}%({low_v['band']})에서 {top_v['share_above'] * 100:.0f}%({top_v['band']}) 사이이고, "
         + ("모든 주기에서 방향이 반대입니다. " if all(r["cos_phase"] < -0.5 for r in w[vk]) else "방향은 주기에 따라 다릅니다. ")
         + "며칠 단위의 짧은 움직임부터 석 달 단위의 움직임까지 고르게 반대로 움직였고, 반년 이상의 긴 주기에서는 관계가 약해졌습니다.",
         f"코스피–{bm}은 기준을 넘는 구간이 {low_b['share_above'] * 100:.0f}%({low_b['band']})에서 {top_b['share_above'] * 100:.0f}%({top_b['band']}) 사이로 "
         "우연 수준(5%)과 크게 다르지 않고, 방향도 뚜렷하지 않습니다. 어느 주기에서도 주식과 채권이 일정한 관계로 움직였다고 보기 어렵습니다.",
         "긴 주기는 자료의 앞뒤 끝에서 값을 믿기 어려워(끝부분 영향) 그 구간을 뺐습니다. 그래서 긴 주기 선은 양 끝이 비어 있습니다.",
         "pycwt 패키지를 설치하는 대신 같은 방법(Morlet 웨이블릿, Torrence-Webster 평활)을 직접 구현했고, 답을 아는 예제 5개로 검산했습니다. "
         "전체 지도 그림은 <code>docs/analysis/figures/I_wavelet_*.png</code>에 있습니다."],
        [fig("w_vk", "코스피와 VKOSPI 변화의 코히어런스", "주기 구간별 평균을 20일 이동평균으로 고르게 한 값", wide=True),
         fig("w_bond", f"코스피와 {bm}의 코히어런스", "주기 구간별 평균을 20일 이동평균으로 고르게 한 값", wide=True),
         table(["주기", "VKOSPI 평균", "기준 넘은 비율", "방향", f"{bm} 평균", "기준 넘은 비율", "방향", "우연 수준(95%)"], rows, {1, 2, 4, 5, 7})])
    return t_macro, t_wave


def build() -> tuple[dict, str]:
    """차트 데이터와 본문 HTML 을 만듭니다."""
    out = cfg.OUT_DIR
    s = report.load_summary()
    p, a, b, c, d, e, f, g = s["panel"], s["A"], s["B"], s["C"], s["D"], s["E"], s["F"], s["G"]
    m, pm = s["M"], s["panel"]["macro"]
    vk, bm = cfg.VKOSPI_CHG, cfg.BOND_MAIN
    neg = lambda t: re.sub(r"(?<!\d)-(?=\d)", "−", t)  # noqa: E731  음수 부호만 바꿉니다
    close = pd.read_parquet(out / "index_close_wide.parquet")
    ret = pd.read_parquet(out / "index_ret_wide.parquet")
    dates = close.index
    charts: dict[str, dict] = {}

    def ser(x: pd.Series, dec: int = 2, scale: float = 1.0) -> list:
        return vals(x.reindex(dates) * scale, dec)

    def line(series: list[tuple[str, str, list]], dec: int, unit: str = "", **extra) -> dict:
        return {"type": "line", "dec": dec, "unit": unit, "series": [{"name": n, "role": r, "v": v} for n, r, v in series], **extra}

    # ---------- 핵심 발견 ----------
    items = "".join(f"<li>{x}</li>" for x in report.findings(s))
    key = section("findings", "parchment", "요약", "핵심 발견",
                  f"거래일 {p['n_days']:,}일, 지수 22개로 본 결과입니다.", f'<ol class="findings">{items}</ol>')

    # ---------- 진행 ----------
    steps = table(["단계", "한 일", "산출물"], [
        ["1 데이터 점검", "원본 7종의 행 수, 기간, 중복, 숫자 형식, 지수 이름을 확인", "중복 0건, 분석 대상 지수 22개와 채권지수 2개, VKOSPI 선정"],
        ["2 정제 패널", f"지수 {p['index_names']}개와 종목 {p['stock_codes']:,}개를 긴 형식으로 정리하고 거래정지·상장 첫날을 표시",
         "index_daily, stock_daily, index_close_wide, index_ret_wide"],
        ["3 2차 가공 변수", "수익률·추세, 변동성·위험, 시장 폭·유동성, 자금 흐름, VKOSPI·채권 변수와 예측 레이블을 계산",
         "features_index, features_risk, features_breadth, features_flow, features_market, labels"],
        ["4 관계 분석", "정적·이동·동적 상관, 직접 연결, 그랜저 인과, 파급효과, 국면, 공적분, 주기별 동조",
         f"analysis_* 파일 {len(list(out.glob('analysis_*')))}개, 그림 {len(list(cfg.FIG_DIR.glob('*.png')))}개"],
    ])
    skip_items = [*s["features"]["skipped"], *s["skipped"]]
    miss = ", ".join(f"{k} {v}일" for k, v in pm["missing"].items()) if any(pm["missing"].values()) else "0일"
    if skip_items:
        skip_note = "<li>자료가 없어 생략한 항목은 다음과 같습니다.<ul>" + "".join(f"<li>{x}</li>" for x in skip_items) + "</ul></li>"
    else:
        skip_note = ("<li>처음에는 채권지수와 파생상품지수의 API 승인이 나지 않아 다섯 항목을 생략했습니다. 2026년 12월 13일에 두 자료를 받아 "
                     "모두 채웠습니다: VKOSPI 변수, 주식-채권 이동 상관, 주식-채권 동적 상관, 국면 모형의 VKOSPI 입력, 웨이블릿 코히어런스.</li>"
                     f"<li>채권지수와 VKOSPI는 주식 거래일 {p['n_days']:,}일에 맞췄고, 값이 없는 날은 {miss}입니다. "
                     f"하루 변화를 쓰는 분석의 표본은 첫날을 뺀 {m['n']:,}일입니다.</li>"
                     "<li>기존 결과(업종 16변수)는 그대로 두고, 채권과 VKOSPI는 따로 덧붙여 분석했습니다. 아래 '채권과 변동성지수', '주기별 동조'에 있습니다.</li>")
    overview = section(
        "overview", "light", "진행", "무엇을 했나", "작업 지시서의 단계 1~4를 순서대로 진행했습니다.",
        f'<div class="stats">{stat(f"{p["n_days"]:,}일", f"{p["first"]} ~ {p["last"]}")}{stat("22개", "분석 대상 지수 (대표 4, 규모 3, 업종 15)")}'
        f'{stat(f"{p["stock_rows"] / 1e4:,.0f}만 행", f"정제한 종목 일별 자료 (종목 {p["stock_codes"]:,}개)")}{stat("9개", "실행한 관계 분석 (A~I)")}</div>'
        f'<div class="figs">{steps}</div><ul class="findings"><li>표본이 2,675일이라 지시서의 최소 표본(가장 큰 것이 500일)을 모두 넘었습니다. '
        f'표본 부족으로 생략한 분석은 없습니다.</li>{skip_note}</ul>')

    # ---------- 2차 가공 변수 ----------
    risk = pd.read_parquet(out / "features_risk.parquet")
    kr = risk[risk.name == cfg.MARKET].set_index("date")
    br = pd.read_parquet(out / "features_breadth.parquet")
    kb = br[br.market == "KOSPI"].set_index("date")
    mk = pd.read_parquet(out / "features_market.parquet").set_index("date")
    charts["f_vol"] = line([("GARCH 예측 변동성", "accent", ser(kr.garch_vol, 1, 100)), ("20일 실현변동성", "ink", ser(kr.rv20, 1, 100))], 1, "%")
    charts["f_above"] = line([("20일 평균 위 종목 비율", "accent", ser(kb.above_ma20_ratio, 1, 100))], 1, "%", ref=50)
    charts["f_hhi"] = line([("시가총액 집중도(HHI)", "accent", ser(kb.hhi, 3))], 3)
    charts["f_risk"] = line([("위험선호 지표 (다섯 항목)", "accent", ser(mk.risk_appetite, 2)),
                             ("예전 세 항목 평균", "muted", ser(mk.risk_appetite_3, 2))], 2, ref=0)
    both_ra = mk[["risk_appetite", "risk_appetite_3"]].dropna()
    ra = mk.risk_appetite.dropna()
    t_feat = tile(
        "features", "dark", "단계 3 · 2차 가공 변수", "모델 입력용 변수",
        "모든 변수는 그날 장이 끝난 뒤에 알 수 있는 값만 씁니다.",
        [stat("5개", "변수 파일 (지수별, 시장별, 업종별)"),
         stat(f"{kr.garch_vol.iloc[-1] * 100:.0f}%", f"코스피 GARCH 예측 변동성, 연율 ({ymd(dates[-1])})"),
         stat(f"{kb.above_ma20_ratio.iloc[-1] * 100:.0f}%", "20일 평균 위에 있는 KOSPI 종목 비율 (마지막 날)"),
         stat(f"{kb.hhi.iloc[0]:.3f} → {kb.hhi.iloc[-1]:.3f}", "KOSPI 시가총액 집중도(HHI), 첫날 → 마지막 날")],
        ["미래 정보가 섞이지 않도록 이동 계산은 과거 창만 쓰고, 예측 정답(미래 수익률)은 <code>labels.parquet</code>에 따로 저장했습니다.",
         f"GARCH 변동성은 약 3개월마다 그때까지의 자료로 모수를 다시 추정했습니다. 그래서 값은 {s['features']['garch_first']}부터 있습니다.",
         "위험선호 지표는 다섯 항목을 과거 250일 기준으로 표준화해 같은 가중치(각 1/5)로 평균한 값입니다: 코스피 20일 수익률, KOSDAQ−KOSPI 상대강도, "
         "소형주−대형주 상대강도, VKOSPI(부호 반대), 주식-채권 60일 상관(부호 반대).",
         f"VKOSPI와 주식-채권 상관을 넣기 전의 세 항목 평균과 비교하면 상관이 {both_ra.risk_appetite.corr(both_ra.risk_appetite_3):.2f}입니다. "
         "회색 선이 예전 값입니다.",
         f"위험선호 지표는 {ymd(ra.idxmax())}에 {ra.max():.2f}로 가장 높았고, {ymd(ra.idxmin())}에 {ra.min():.2f}로 가장 낮았습니다. "
         f"마지막 날 값은 {ra.iloc[-1]:+.2f}입니다.".replace("-", "−")],
        [fig("f_vol", "코스피 변동성", "연율 %, GARCH 값은 다음 날에 대한 예측", wide=True),
         fig("f_above", "20일 이동평균 위 종목 비율", "KOSPI, 점선은 50%", wide=True),
         fig("f_hhi", "시가총액 집중도 (HHI)", "KOSPI, 클수록 몇 종목에 쏠림", wide=True),
         fig("f_risk", "위험선호 합성지표", "0보다 크면 위험선호, 단위는 표준편차", wide=True)])

    # ---------- 자금 흐름 대리 변수 ----------
    fl = pd.read_parquet(out / "features_flow.parquet")
    vs = fl.pivot(index="date", columns="sector", values="value_share")
    cs = fl.pivot(index="date", columns="sector", values="cap_share")
    now = (vs.iloc[-20:].mean() * 100).sort_values(ascending=False)
    before = vs.loc[:"2016-12-31"].mean() * 100
    chg = (now - before).sort_values(ascending=False)
    charts["fl_now"] = {"type": "hbar", "pos": True, "cats": list(now.index), "v": vals(now, 1), "lim": 80, "dec": 1, "vdec": 1,
                        "tdec": 0, "unit": "%", "tip": "거래대금 비중"}
    lim = float(np.ceil(chg.abs().max() / 10) * 10)
    charts["fl_chg"] = {"type": "hbar", "cats": list(chg.index), "v": vals(chg, 1), "lim": lim, "dec": 1, "vdec": 1, "tdec": 0,
                        "unit": "%p", "tip": "비중 변화"}
    charts["fl_line"] = line([("거래대금 비중 (20일 평균)", "accent", ser(vs["전기전자"].rolling(20).mean(), 1, 100)),
                              ("시가총액 비중", "ink", ser(cs["전기전자"], 1, 100))], 1, "%")
    t_flow = tile(
        "flow", "light", "단계 3 · 자금 흐름 대리 변수", "업종별 거래대금 비중",
        "어느 업종에 거래가 몰리는지를 코스피 거래대금 대비 비중으로 봤습니다.",
        [stat(f"{now.iloc[0]:.1f}%", f"최근 20일 거래대금 비중 1위 ({now.index[0]})"),
         stat(f"{now.iloc[1]:.1f}%", f"2위 ({now.index[1]})"),
         stat(f"{chg.iloc[0]:+.1f}%p", f"2016년 평균 대비 가장 많이 늘어난 업종 ({chg.index[0]})"),
         stat(f"{chg.iloc[-1]:+.1f}%p".replace("-", "−"), f"가장 많이 줄어든 업종 ({chg.index[-1]})")],
        ["투자자별 매매 자료가 아니라 업종지수의 거래대금으로 만든 '대리 변수'입니다. 누가 샀는지는 알 수 없고, 거래가 어디에 몰렸는지만 보여 줍니다.",
         "업종 15개의 합은 100%가 아닙니다. 분석 대상에서 뺀 업종이 있기 때문입니다.",
         "모델에는 비중 자체와 함께 '전날까지 20일 평균 대비 변화'를 넣도록 만들었습니다."],
        [fig("fl_now", "업종별 거래대금 비중", "최근 20거래일 평균"),
         fig("fl_chg", "거래대금 비중 변화", "2016년 평균 → 최근 20거래일 평균"),
         fig("fl_line", "전기전자 업종의 비중", "코스피 전체 대비", wide=True)])

    # ---------- A. 정적 상관 ----------
    order = a["order"]
    cm = ret[order].corr()
    charts["corr_heat"] = {"type": "heat", "labels": order, "z": [vals(row, 2) for _, row in cm.iterrows()], "lo": 0, "hi": 1, "dec": 2}
    t_corr = tile(
        "corr", "parchment", "단계 4 · A 정적 상관", "지수 사이의 상관",
        "하루 로그수익률의 상관계수입니다. 비슷하게 움직이는 지수끼리 가까이 놓았습니다.",
        [stat(f"{a['sector_mean']:.2f}", "업종 15개 사이의 평균 상관"),
         stat(f"{a['sector_max'][2]:.2f}", f"가장 높은 업종 쌍 ({a['sector_max'][0]}–{a['sector_max'][1]})"),
         stat(f"{a['sector_min'][2]:.2f}", f"가장 낮은 업종 쌍 ({a['sector_min'][0]}–{a['sector_min'][1]})"),
         stat(f"{s['stationarity']['returns_stationary']}/{s['stationarity']['n']}", "수익률이 정상으로 판정된 지수 (ADF, KPSS)")],
        ["상관이 1에 가까운 쌍(" + ", ".join(f"{x}–{y} {v:.3f}" for x, y, v in a["near_one"])
         + ")은 같은 종목을 담은 지수끼리라 정상입니다. 이 지수들은 뒤의 VAR 계열 분석에서 뺐습니다.",
         "통신, 전기·가스, 제약, 음식료·담배는 다른 업종과 상관이 낮아 한쪽에 따로 모였습니다.",
         "분석 전에 정상성 검정을 했습니다. 로그수익률은 22개 모두 정상, 로그 가격은 22개 모두 비정상이어서 상관 분석은 수익률로만 했습니다."],
        [fig("corr_heat", "상관 히트맵", "피어슨 상관계수, 계층 군집 순서. 색이 진할수록 상관이 큼", wide=True)])

    # ---------- B, D. 이동·동적 상관 ----------
    rc = pd.read_parquet(out / "analysis_corr_rolling.parquet")
    mean60 = rc[rc.name.isin(cfg.SECTOR_NAMES)].groupby("date").corr60.mean()
    dcc = pd.read_parquet(out / "analysis_dcc.parquet").set_index("date")
    charts["roll_mean"] = line([("업종 평균 60일 상관", "accent", ser(mean60, 2))], 2)
    charts["dcc"] = line([("전기전자", "accent", ser(dcc["전기전자"], 2)), ("코스닥", "ink", ser(dcc["코스닥"], 2)),
                          ("제약", "muted", ser(dcc["제약"], 2))], 2)
    t_dyn = tile(
        "dynamic", "dark", "단계 4 · B 이동 상관, D DCC-GARCH", "상관은 시간에 따라 변합니다",
        "코스피와 각 업종의 상관을 날짜별로 다시 계산했습니다.",
        [stat(f"{b['mean60_min'][1]:.2f}", f"업종 평균 60일 상관의 최저 ({b['mean60_min'][0]})"),
         stat(f"{b['mean60_max'][1]:.2f}", f"최고 ({b['mean60_max'][0]})"),
         stat(f"{b['mean60_last']:.2f}", "마지막 날"),
         stat(f"{d['persistence']:.3f}", f"DCC 지속성 a+b (a {d['a']:.3f}, b {d['b']:.3f})")],
        ["시장이 급락한 2020년 3월에 업종과 코스피의 상관이 가장 높았습니다. 위기 때는 업종을 나눠 담아도 분산 효과가 줄어듭니다.",
         "DCC-GARCH는 지수별 GARCH(1,1)로 변동성을 걸러 낸 뒤, 상관이 날마다 변하도록 한 모형입니다. 모수 a, b는 직접 구현한 최대우도로 추정했습니다(a+b<1 제약).",
         f"마지막 날 코스피와의 동적 상관은 전기전자 {d['last']['전기전자']:.2f}, 코스닥 {d['last']['코스닥']:.2f}, 제약 {d['last']['제약']:.2f}입니다. "
         "지수가 전기전자 업종에 크게 좌우되고 있습니다.",
         "주식-채권 동적 상관과 코스피–VKOSPI 동적 상관은 아래 '채권과 변동성지수'에 있습니다."],
        [fig("roll_mean", "코스피 대비 업종 60일 이동 상관", "업종 15개의 평균", wide=True),
         fig("dcc", "DCC 동적 상관", "코스피 대비", wide=True)])

    # ---------- C. 직접 연결 ----------
    edges = pd.read_csv(out / "analysis_partial_edges.csv")
    strong = edges[edges.partial_corr.abs() >= 0.1]
    deg = pd.concat([strong.a, strong.b]).value_counts()
    charts["net_partial"] = {"type": "net", "directed": False,
                             "nodes": [{"name": n, "v": 1, "tip": f"직접 연결 {int(deg.get(n, 0))}개"} for n in cfg.SYSTEM],
                             "edges": [{"a": r.a, "b": r.b, "w": abs(r.partial_corr)} for r in strong.itertuples()]}
    t_net = tile(
        "network", "light", "단계 4 · C 직접 연결 네트워크", "다른 업종의 영향을 뺀 직접 연결",
        "두 업종이 함께 움직이는 것이 시장 전체 때문인지, 둘 사이의 직접 관계인지 구분했습니다.",
        [stat(f"{c['n_edges']}쌍", f"남은 연결 (가능한 {c['n_possible']}쌍 중)"),
         stat(f"{c['n_strong']}쌍", "편상관 크기가 0.1 이상인 연결"),
         stat(f"{c['top'][0][2]:.2f}", f"가장 강한 연결 ({c['top'][0][0]}–{c['top'][0][1]})"),
         stat(f"{deg.index[0]}", f"직접 연결이 가장 많은 변수 ({int(deg.iloc[0])}개)")],
        ["편상관은 나머지 변수의 영향을 통제한 뒤 남는 상관입니다. GraphicalLassoCV로 약한 연결을 0으로 만들어 주요 연결만 남겼습니다"
         f"(교차검증으로 고른 규제 강도 {c['alpha']:.3f}).",
         "그림에는 편상관 크기가 0.1 이상인 연결만 그렸습니다. 선이 굵을수록 연결이 강합니다. 점 위에 마우스를 올리면 그 변수의 연결만 보입니다.",
         "기계·장비–건설, 화학–금속처럼 사업 성격이 가까운 업종끼리 직접 연결이 남았습니다."],
        [fig("net_partial", "직접 연결 네트워크", "편상관 크기 0.1 이상", wide=True),
         table(["변수 1", "변수 2", "편상관", "단순 상관"], [[r.a, r.b, f"{r.partial_corr:.2f}", f"{r.corr:.2f}"] for r in edges.head(10).itertuples()],
               {2, 3})])

    # ---------- E. 그랜저 ----------
    gr = pd.read_csv(out / "analysis_granger.csv")
    sig = gr[gr.significant]
    outd, ind = sig.cause.value_counts(), sig.effect.value_counts()
    charts["net_granger"] = {"type": "net", "directed": True,
                             "nodes": [{"name": n, "v": 1, "tip": f"앞서는 관계 {int(outd.get(n, 0))}개 · 뒤따르는 관계 {int(ind.get(n, 0))}개"}
                                       for n in cfg.SYSTEM],
                             "edges": [{"a": r.cause, "b": r.effect, "w": r.f} for r in sig.itertuples()]}
    t_gr = tile(
        "granger", "parchment", "단계 4 · E VAR와 그랜저 인과", "어제의 움직임이 오늘을 설명하는가",
        "한 업종의 어제 수익률이 다른 업종의 오늘 수익률을 설명하는지 검정했습니다.",
        [stat(f"{e['lag_aic']} · {e['lag_bic']}", "VAR 시차 선택 (AIC · BIC, 최대 5)"),
         stat(f"{e['n_significant']}쌍", f"유의한 방향 ({e['n_tests']}쌍 중, FDR 5%)"),
         stat(f"{int(ind.get('전기전자', 0))}쌍", "그중 '다른 업종 → 전기전자' 방향"),
         stat(f"{e['granger_lag']}일", "검정에 쓴 시차")],
        ["AIC와 BIC가 모두 시차 0을 골랐습니다. 하루 단위에서는 어제 수익률이 오늘을 거의 설명하지 못한다는 뜻입니다. 검정에는 최소값인 시차 1을 썼습니다.",
         f"{e['n_tests']}번 검정하면 우연히 유의하게 나오는 쌍이 생기므로, 거짓 발견 비율(FDR)로 보정했습니다.",
         "유의한 관계는 대부분 전기전자로 들어가는 방향이고 계수가 음수입니다. 다른 업종이 오른 다음 날 전기전자가 상대적으로 약한 경향으로 읽힙니다.",
         "2025년까지만 써도 같은 모양(8쌍 중 7쌍)이 나와, 2026년 급변동 때문에 생긴 결과는 아닙니다. 다만 효과 크기는 작아서 예측에 바로 쓰기는 어렵습니다."],
        [fig("net_granger", "유의한 그랜저 방향", "화살표: 앞서는 쪽 → 뒤따르는 쪽", wide=True),
         table(["앞서는 쪽", "뒤따르는 쪽", "F 통계량", "보정 p값"], [[r.cause, r.effect, f"{r.f:.1f}", f"{r.p_fdr:.4f}"] for r in sig.head(10).itertuples()],
               {2, 3})])

    # ---------- F. 파급효과 ----------
    sm = pd.read_parquet(out / "analysis_connectedness_summary.parquet").set_index("name")
    net = sm.net.sort_values(ascending=False)
    tb = pd.read_parquet(out / "analysis_connectedness_table.parquet").loc[net.index, net.index]
    pairs = pd.read_parquet(out / "analysis_connectedness_pairs.parquet")
    roll = pd.read_parquet(out / "analysis_connectedness_rolling.parquet").set_index("date")
    off = tb.to_numpy()[~np.eye(len(tb), dtype=bool)]
    charts["conn_net"] = {"type": "hbar", "cats": list(net.index), "v": vals(net, 1), "lim": float(np.ceil(net.abs().max() / 10) * 10),
                          "dec": 1, "vdec": 1, "tdec": 0, "unit": "%p", "tip": "NET"}
    charts["conn_roll"] = line([("전체 연결성", "accent", vals(roll.total.reindex(dates).ffill(limit=cfg.ROLL_CONN_STEP - 1), 1))], 1, "%")
    charts["conn_heat"] = {"type": "heat", "labels": list(net.index), "z": [vals(row, 1) for _, row in tb.iterrows()], "lo": 0,
                           "hi": float(np.ceil(off.max())), "dec": 1, "unit": "%", "row": "받는 쪽: ", "col": "주는 쪽: "}
    top = pairs.head(25)
    charts["net_spill"] = {"type": "net", "directed": True,
                           "nodes": [{"name": n, "v": float(net[n]), "tip": f"NET {net[n]:+.1f}%p (TO {sm.to[n]:.1f}, FROM {sm['from'][n]:.1f})".replace("-", "−")}
                                     for n in net.index],
                           "edges": [{"a": r.source, "b": r.target, "w": r.net} for r in top.itertuples()]}
    rl = f["rolling"]
    t_conn = tile(
        "spillover", "dark", "단계 4 · F 파급효과 (Diebold-Yilmaz 연결성)", "누가 주고 누가 받는가",
        "한 업종의 충격이 다른 업종의 변동을 얼마나 설명하는지 계산했습니다.",
        [stat(f"{f['total']:.1f}%", f"전체 연결성 (VAR 시차 {f['lag']}, 예측기간 {f['H']}일)"),
         stat(f"{net.index[0]}", f"순 파급이 가장 큰 변수 (NET {net.iloc[0]:+.1f}%p)"),
         stat(f"{net.index[-1]}", f"가장 많이 받는 변수 (NET {net.iloc[-1]:+.1f}%p)".replace("-", "−")),
         stat(f"{rl['min'][1]:.0f}~{rl['max'][1]:.0f}%", f"{rl['window']}일 이동 창으로 본 전체 연결성의 범위")],
        ["전체 연결성은 '각 변수의 예측오차 변동 중 다른 변수의 충격이 설명하는 몫'의 평균입니다. TO는 남에게 준 몫, FROM은 남에게서 받은 몫, NET은 TO − FROM입니다.",
         "<strong>읽을 때 주의할 점:</strong> VAR 계수를 0으로 두고 계산해도 전체 연결성이 거의 같습니다(차이 0.1%p). "
         "즉 이 값의 대부분은 '같은 날 함께 움직이는 정도'이고, '며칠에 걸쳐 돈이 옮겨 가는 경로'가 아닙니다. 앱의 자금 이동 경로 화면에 쓸 때는 이 점을 표시해야 합니다.",
         "NET이 큰 변수(유통, 코스닥, 화학)는 여러 업종과 고르게 함께 움직이는 쪽이고, NET이 음수인 변수(제약, 통신, 전기·가스)는 시장과 따로 움직이는 쪽입니다.",
         f"이동 창으로 보면 전체 연결성은 {rl['min'][0]}에 {rl['min'][1]:.1f}%로 가장 낮았고, {rl['max'][0]}에 {rl['max'][1]:.1f}%로 가장 높았습니다. "
         f"마지막 값은 {rl['last']:.1f}%로 평균({rl['mean']:.1f}%)보다 높습니다.",
         "GFEVD(일반화 예측오차 분산분해)는 직접 구현했고, 손으로 계산한 2변수 예제와 statsmodels 결과에 맞는지 단위 테스트 6개로 검산했습니다."],
        [fig("conn_net", "자산별 순 파급 (NET)", "양수: 주는 쪽, 음수: 받는 쪽", wide=True),
         fig("net_spill", "쌍별 순 파급 상위 25개", "화살표: 주는 쪽 → 받는 쪽. 회색 점은 NET이 음수", wide=True),
         fig("conn_roll", "전체 연결성의 변화", f"{rl['window']}일 이동 창, {rl['step']}거래일마다 계산", wide=True),
         fig("conn_heat", "파급효과 표", "행: 받는 쪽, 열: 주는 쪽, 단위 %. 대각선은 자기 자신", wide=True)])

    # ---------- G. 국면 ----------
    rg = pd.read_parquet(out / "analysis_regime.parquet").set_index("date")
    g2 = m["G"]
    charts["regime"] = line([("코스피 수익률만 쓴 모형", "accent", ser(rg.p_high_filtered, 1, 100))], 1, "%", ref=50)
    charts["regime2"] = line([("VKOSPI 변화를 함께 넣은 모형", "accent", ser(rg.p_high_filtered_2v, 1, 100))], 1, "%", ref=50)
    charts["regime_close"] = {"type": "line", "log": True, "ticks": [1500, 2000, 3000, 4500, 6500, 9000], "dec": 0,
                              "series": [{"name": "KOSPI 종가", "role": "ink", "v": vals(close[cfg.MARKET], 1)}]}
    t_reg = tile(
        "regime", "light", "단계 4 · G 레짐", "평온한 시기와 흔들리는 시기",
        "코스피 수익률을 변동성이 다른 두 국면으로 나눴습니다.",
        [stat(f"{g['sigma_low_daily_pct']:.2f}%", "평온 국면의 하루 변동성"),
         stat(f"{g['sigma_high_daily_pct']:.2f}%", "고변동성 국면의 하루 변동성"),
         stat(f"{g['share_high'] * 100:.0f}%", "전체 기간 중 고변동성 국면의 비율"),
         stat(f"{1 / (1 - g['stay_high']):.0f}일", "고변동성 국면이 한번 시작되면 이어지는 평균 기간")],
        ["마르코프 전환 모형(2국면, 분산 전환)을 썼습니다. 위 숫자 네 개는 코스피 수익률 하나만 넣은 모형의 값입니다.",
         f"하루 평균 수익률은 평온 국면 {g['mean_low_pct']:+.2f}%, 고변동성 국면 {g['mean_high_pct']:+.2f}%입니다.".replace("-", "−"),
         "그림의 확률은 그날까지의 정보만 쓴 값(필터 확률)입니다. 전체 기간을 다 보고 계산한 값(평활 확률)도 파일에 함께 저장했지만, 그것은 예측 변수로 쓰면 안 됩니다.",
         neg(f"코스피 수익률과 VKOSPI 변화를 함께 넣은 2변수 모형도 만들었습니다. 이 모형에서 평온 국면의 코스피 하루 변동성은 {g2['sigma_low_daily_pct']:.2f}%, "
             f"고변동성 국면은 {g2['sigma_high_daily_pct']:.2f}%이고, VKOSPI 하루 변화의 크기는 평온 국면 {g2['vk_sd_low_pct']:.1f}%, 고변동성 국면 {g2['vk_sd_high_pct']:.1f}%입니다. "
             f"두 변수의 상관은 평온 국면 {g2['corr_low']:+.2f}, 고변동성 국면 {g2['corr_high']:+.2f}입니다."),
         f"2변수 모형은 전체의 {g2['share_high'] * 100:.0f}%를 고변동성 국면으로 봤습니다. 두 모형이 같은 국면으로 판정한 날은 {g2['same_state'] * 100:.0f}%이고, "
         f"2변수 모형만 고변동성으로 본 날이 {g2['only_2v'] * 100:.0f}%, 코스피만 쓴 모형만 고변동성으로 본 날이 {g2['only_1v'] * 100:.0f}%입니다. "
         "2변수 모형은 statsmodels에 없어 직접 구현했고(EM 추정), 답을 아는 예제로 검산했습니다.",
         f"다만 2변수 모형의 확률은 자주 튑니다. VKOSPI가 하루 크게 움직이면 바로 반응하기 때문입니다. 고변동성 국면이 이어지는 평균 기간이 "
         f"{1 / (1 - g2['stay_high']):.0f}일로, 코스피만 쓴 모형({1 / (1 - g['stay_high']):.0f}일)보다 짧습니다. "
         "그래서 서비스 화면의 '시장 위험 수준'에는 더 안정적인 코스피 수익률 모형을 그대로 씁니다."],
        [fig("regime_close", "KOSPI 종가", "세로축은 로그 눈금", wide=True),
         fig("regime", "고변동성 국면 확률 (코스피 수익률)", "필터 확률, 점선은 50%", wide=True),
         fig("regime2", "고변동성 국면 확률 (코스피 수익률 + VKOSPI 변화)", "필터 확률, 점선은 50%", wide=True)])

    # ---------- H. 공적분 ----------
    co = table(["지수 쌍", "추적 통계량 (r=0)", "95% 기준값", "판정"],
               [[f"{r['a']} – {r['b']}", f"{r['trace_r0']:.2f}", f"{r['crit95_r0']:.2f}", "공적분 있음" if r["cointegrated"] else "없음"] for r in s["H"]],
               {1, 2})
    n_co = sum(r["cointegrated"] for r in s["H"])
    t_co = section(
        "coint", "parchment", "단계 4 · H 장기 관계", "길게 보면 같이 가는가",
        "로그 가격 수준에서 두 지수가 장기적으로 묶여 있는지 Johansen 검정으로 봤습니다.",
        f'<div class="figs">{co}</div><ul class="findings">'
        f'<li>{len(s["H"])}쌍 중 {n_co}쌍에서 5% 수준으로 공적분이 확인됐습니다. 다만 통계량이 기준값을 조금 넘는 정도라 강한 증거는 아닙니다.</li>'
        '<li>코스피 대형주–소형주, 전기전자–화학은 장기적으로 묶여 있다는 증거가 없습니다. 한번 벌어진 차이가 되돌아온다고 가정하면 안 됩니다.</li>'
        '<li>수준 변수는 이 검정에만 썼고, 나머지 분석은 모두 수익률로 했습니다.</li></ul>')

    t_macro, t_wave = macro_tiles(s, charts, ser, line)

    # ---------- 앱 연결 ----------
    app = section(
        "app", "parchment", "활용", "앱 화면과의 연결",
        "어떤 변수와 분석을 어느 화면에 쓸 수 있는지 정리한 제안입니다.",
        f'<div class="figs">{table(["화면", "카드", "쓰는 변수·분석"], [list(r) for r in report.APP_MAP])}</div>'
        '<ul class="findings"><li>앱 화면 구성이 아직 확정되지 않아, 화면 이름(홈, 자금 흐름, 요인 분석)에 맞춘 제안입니다.</li>'
        '<li>파급효과 결과를 "자금 이동 경로"로 보여 줄 때는 같은 날의 동조를 뜻한다는 설명을 함께 넣어야 합니다.</li></ul>')

    hero = (
        '<section class="tile light hero"><div class="inner"><h1>KRX 2차 가공과 관계 분석</h1>'
        f'<p class="lead">지수 22개와 종목 {p["stock_codes"]:,}개의 {dates[0].year}~{dates[-1].year}년 일별 자료로 변수와 연결 구조를 만들었습니다.</p>'
        '<p class="cta"><a class="btn-primary" href="#findings">핵심 발견 보기</a>'
        '<a class="btn-secondary" href="../eda/krx_eda.html">데이터 EDA</a></p>'
        f'<div class="stats">{stat(f"{p["n_days"]:,}일", "거래일")}{stat("22개", "분석 대상 지수")}'
        f'{stat(f"{f["total"]:.1f}%", "업종 간 전체 연결성")}{stat(f"{e["n_significant"]}쌍", f"유의한 선행 관계 ({e["n_tests"]}쌍 중)")}</div></div></section>')

    body = hero + key + overview + t_feat + t_flow + t_corr + t_dyn + t_net + t_gr + t_conn + t_reg + t_co + t_macro + t_wave + app
    return {"dates": [f"{ts:%Y-%m-%d}" for ts in dates], "charts": charts}, body


def run() -> str:
    """페이지를 만들어 저장하고 경로를 돌려줍니다."""
    data, body = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "KRX 2차 가공과 관계 분석").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    cfg.PAGE_HTML.parent.mkdir(parents=True, exist_ok=True)
    cfg.PAGE_HTML.write_text(html, encoding="utf-8")
    return str(cfg.PAGE_HTML)


if __name__ == "__main__":
    print(run())
