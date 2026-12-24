"""그림(PNG), 요약 보고서(summary.md), 가공 데이터 컬럼 사전(README.md)을 만듭니다."""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"  # Windows 한글 글꼴
plt.rcParams["axes.unicode_minus"] = False
BLUE, GRAY, INK = "#0066cc", "#7a7a7a", "#1d1d1f"


def load_summary() -> dict:
    """단계별 요약 숫자(analysis_summary.json)를 읽습니다."""
    return json.loads((cfg.OUT_DIR / "analysis_summary.json").read_text(encoding="utf-8"))


def findings(s: dict) -> list[str]:
    """핵심 발견을 문장 목록으로 만듭니다(보고서와 웹 페이지가 함께 씁니다)."""
    a, b, c, d, e, f, g = s["A"], s["B"], s["C"], s["D"], s["E"], s["F"], s["G"]
    net = f["net"]
    givers = list(net)[:3]
    takers = list(net)[-3:][::-1]
    coint = [f"{r['a']}–{r['b']}" for r in s["H"] if r["cointegrated"]]
    return [
        f"업종지수 15개의 하루 수익률 상관은 평균 {a['sector_mean']:.2f}입니다. 가장 높은 쌍은 {a['sector_max'][0]}–{a['sector_max'][1]}"
        f"({a['sector_max'][2]:.2f}), 가장 낮은 쌍은 {a['sector_min'][0]}–{a['sector_min'][1]}({a['sector_min'][2]:.2f})입니다.",
        f"업종과 코스피의 60일 이동 상관(업종 평균)은 {b['mean60_min'][0]}에 {b['mean60_min'][1]:.2f}로 가장 낮았고, "
        f"{b['mean60_max'][0]}에 {b['mean60_max'][1]:.2f}로 가장 높았습니다. 시장이 급락할 때 업종들이 한꺼번에 움직입니다.",
        f"다른 변수의 영향을 뺀 직접 연결(편상관)은 가능한 {c['n_possible']}쌍 중 {c['n_edges']}쌍이 남았고, "
        f"그중 크기가 0.1 이상인 것은 {c['n_strong']}쌍입니다. 가장 강한 연결은 {c['top'][0][0]}–{c['top'][0][1]}({c['top'][0][2]:.2f})입니다.",
        f"DCC 모수는 a={d['a']:.3f}, b={d['b']:.3f}(합 {d['persistence']:.3f})로, 상관이 한번 높아지면 오래 유지됩니다. "
        f"마지막 날 코스피와의 동적 상관은 전기전자 {d['last']['전기전자']:.2f}, 음식료·담배 {d['last']['음식료·담배']:.2f}입니다.",
        f"VAR 시차는 AIC와 BIC 모두 {e['lag_aic']}을 골랐습니다. 하루 단위에서는 어제 수익률이 오늘을 거의 설명하지 못한다는 뜻입니다. "
        f"그랜저 검정({e['granger_lag']}일 시차, FDR 보정)에서는 {e['n_tests']}쌍 중 {e['n_significant']}쌍만 유의했습니다.",
        f"유의한 그랜저 관계 {e['n_significant']}쌍 중 {e['in_degree'].get('전기전자', 0)}쌍이 '다른 업종 → 전기전자' 방향입니다. "
        "계수가 음수여서, 다른 업종이 오른 다음 날 전기전자가 상대적으로 약한 경향(순환)으로 읽힙니다.",
        f"전체 연결성(Diebold-Yilmaz, H={f['H']})은 {f['total']:.1f}%입니다. 다만 VAR 계수를 0으로 두고 계산해도 거의 같은 값이 나와, "
        "이 연결성의 대부분은 '같은 날 함께 움직이는 정도'이고 '날짜를 두고 옮겨 가는 흐름'이 아닙니다.",
        f"순 파급(NET)이 큰 쪽은 {', '.join(f'{k}({net[k]:+.1f})' for k in givers)}, 받는 쪽은 "
        f"{', '.join(f'{k}({net[k]:+.1f})' for k in takers)}입니다.".replace("-", "−"),
        f"250일 이동 창으로 본 전체 연결성은 평균 {f['rolling']['mean']:.1f}%, 최저 {f['rolling']['min'][1]:.1f}%({f['rolling']['min'][0]}), "
        f"최고 {f['rolling']['max'][1]:.1f}%({f['rolling']['max'][0]}), 마지막 값 {f['rolling']['last']:.1f}%입니다.",
        f"코스피 수익률은 두 국면으로 나뉩니다. 평온 국면의 하루 변동성은 {g['sigma_low_daily_pct']:.2f}%, 고변동성 국면은 "
        f"{g['sigma_high_daily_pct']:.2f}%이고, 전체 기간의 {g['share_high'] * 100:.0f}%가 고변동성 국면입니다.",
        f"로그 가격은 22개 지수 모두 비정상, 로그수익률은 모두 정상으로 나왔습니다. 공적분은 {len(s['H'])}쌍 중 "
        f"{len(coint)}쌍({', '.join(coint) or '없음'})에서만 5% 수준으로 확인됐고, 통계량이 기준값을 조금 넘는 정도입니다.",
        *macro_findings(s),
    ]


def macro_findings(s: dict) -> list[str]:
    """채권지수와 VKOSPI 를 넣은 분석의 핵심 발견."""
    m = s.get("M")
    if not m:
        return []
    vk, bm = cfg.VKOSPI_CHG, cfg.BOND_MAIN
    a, b, d, e, f, g, w = m["A"], m["B"], m["D"], m["E"], m["F"], m["G"], m["I"]["pairs"]
    dirs = ["채권·VKOSPI → 주가", "주가 → 채권·VKOSPI"]
    sig = lambda name: " / ".join(f"{x} {e['by'][f'{name}|{x}']}쌍" for x in dirs)  # noqa: E731
    band = lambda rows: max(rows, key=lambda r: r["share_above"])  # noqa: E731
    wb, wv = band(w[bm]), band(w[vk])
    out = [
        f"VKOSPI 변화와 코스피 수익률의 같은 날 상관은 {a['kospi'][vk][0]:+.2f}입니다. 채권 수익률과 코스피 수익률의 상관은 "
        f"{bm} {a['kospi'][bm][0]:+.2f}, 국고채 {a['kospi']['국고채'][0]:+.2f}입니다.",
        f"코스피와 {bm} 총수익지수의 60일 이동 상관은 {b[bm]['min'][1]:+.2f}({b[bm]['min'][0]})에서 {b[bm]['max'][1]:+.2f}({b[bm]['max'][0]}) 사이였고, "
        f"전체 날짜의 {b[bm]['share_negative'] * 100:.0f}%에서 음수였습니다. 마지막 값은 {b[bm]['last']:+.2f}입니다.",
        f"DCC로 본 코스피–VKOSPI 변화의 동적 상관은 평균 {d['vars'][vk]['mean']:+.2f}, 가장 약했던 때 {d['vars'][vk]['max'][1]:+.2f}"
        f"({d['vars'][vk]['max'][0]})입니다. 코스피–{bm}은 평균 {d['vars'][bm]['mean']:+.2f}, 마지막 날 {d['vars'][bm]['last']:+.2f}입니다.",
        f"채권·VKOSPI와 주가지수 사이의 그랜저 검정(1일 시차, FDR 보정)에서는 {e['n_tests']}쌍 중 {e['n_significant']}쌍이 유의했습니다. "
        + (f"VKOSPI 변화는 {sig(vk)}, {bm}은 {sig(bm)}, 국고채는 {sig('국고채')}입니다(방향마다 {e['n_per_cell']}쌍 검정)." if e["n_significant"]
           else "VKOSPI와 주가의 관계는 같은 날에 끝나고, 하루 뒤로 이어지지 않습니다."),
        f"업종 16개에 VKOSPI 변화와 {bm}을 넣은 18변수 연결성은 {f['total']:.1f}%입니다(같은 표본의 16변수는 {f['total_base_same_sample']:.1f}%). "
        f"VKOSPI 변화의 NET은 {f['vars'][vk]['net']:+.1f}%p이고, {bm}은 자기 변동의 {f['vars'][bm]['own']:.0f}%를 스스로 설명해 주식과 거의 분리돼 있습니다.",
        f"코스피 수익률과 VKOSPI 변화를 함께 넣은 2변수 국면 모형은 전체의 {g['share_high'] * 100:.0f}%를 고변동성 국면으로 봤고, "
        f"코스피 수익률만 쓴 모형과 {g['same_state'] * 100:.0f}%의 날짜에서 같은 국면으로 판정했습니다.",
        f"웨이블릿 코히어런스에서 코스피–VKOSPI 변화는 {wv['band']} 주기에서 우연 수준(95%)을 넘는 구간이 {wv['share_above'] * 100:.0f}%로 가장 많았고, "
        f"코스피–{bm}은 가장 많은 주기({wb['band']})에서도 {wb['share_above'] * 100:.0f}%로 우연 수준(5%)에 가깝습니다.",
    ]
    return [re.sub(r"(?<!\d)-(?=\d)", "−", x) for x in out]  # 음수 부호만 바꾸고 날짜의 - 는 그대로 둡니다


# ---------- 그림 ----------
def save(fig: plt.Figure, name: str) -> str:
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.FIG_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return name


def fig_corr(s: dict) -> str:
    ret = pd.read_parquet(cfg.OUT_DIR / "index_ret_wide.parquet").dropna()
    order = s["A"]["order"]
    c = ret[order].corr()
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=90)
    ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if c.iat[i, j] > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="피어슨 상관계수")
    ax.set_title("A. 하루 로그수익률 상관 (계층 군집 순서)")
    return save(fig, "A_corr_heatmap.png")


def fig_rolling() -> str:
    rc = pd.read_parquet(cfg.OUT_DIR / "analysis_corr_rolling.parquet")
    sec = rc[rc.name.isin(cfg.SECTOR_NAMES)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, g in sec.groupby("name"):
        ax.plot(g.date, g.corr60, color=GRAY, lw=0.5, alpha=0.5)
    ax.plot(sec.groupby("date").corr60.mean(), color=BLUE, lw=2, label="업종 평균")
    ax.set_ylabel("60일 이동 상관계수")
    ax.set_title("B. 코스피 대비 업종지수 60일 이동 상관 (회색: 업종별)")
    ax.legend(frameon=False)
    return save(fig, "B_rolling_corr.png")


def circle_pos(names: list[str]) -> dict:
    ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    return {n: (np.sin(a), np.cos(a)) for n, a in zip(names, ang)}


def fig_partial() -> str:
    e = pd.read_csv(cfg.OUT_DIR / "analysis_partial_edges.csv")
    e = e[e.partial_corr.abs() >= 0.1]
    g = nx.Graph()
    g.add_nodes_from(cfg.SYSTEM)
    g.add_weighted_edges_from(e[["a", "b", "partial_corr"]].itertuples(index=False))
    pos = circle_pos(cfg.SYSTEM)
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    nx.draw_networkx_nodes(g, pos, node_color=BLUE, node_size=500, ax=ax)
    nx.draw_networkx_edges(g, pos, width=[abs(d["weight"]) * 14 for *_, d in g.edges(data=True)], edge_color=GRAY, ax=ax)
    nx.draw_networkx_labels(g, {k: (x * 1.33, y * 1.13) for k, (x, y) in pos.items()}, font_family="Malgun Gothic",
                            font_size=10, ax=ax)
    ax.set_title("C. 직접 연결 네트워크 (편상관 크기 0.1 이상, 선 굵기 = 편상관)")
    ax.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    return save(fig, "C_partial_network.png")


def fig_dcc() -> str:
    d = pd.read_parquet(cfg.OUT_DIR / "analysis_dcc.parquet").set_index("date")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, color in (("전기전자", BLUE), ("코스닥", INK), ("제약", GRAY), ("음식료·담배", "#b0b0b5")):
        ax.plot(d[name], lw=1.2, color=color, label=name)
    ax.set_ylabel("코스피와의 동적 상관계수")
    ax.set_title("D. DCC-GARCH 동적 상관 (코스피 대비)")
    ax.legend(frameon=False, ncol=4)
    return save(fig, "D_dcc.png")


def fig_granger() -> str:
    gr = pd.read_csv(cfg.OUT_DIR / "analysis_granger.csv")
    sig = gr[gr.significant]
    g = nx.DiGraph()
    g.add_nodes_from(cfg.SYSTEM)
    g.add_edges_from(sig[["cause", "effect"]].itertuples(index=False))
    pos = circle_pos(cfg.SYSTEM)
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    nx.draw_networkx_nodes(g, pos, node_color=BLUE, node_size=500, ax=ax)
    nx.draw_networkx_edges(g, pos, edge_color=GRAY, arrowsize=16, width=1.4, ax=ax, node_size=500)
    nx.draw_networkx_labels(g, {k: (x * 1.33, y * 1.13) for k, (x, y) in pos.items()}, font_family="Malgun Gothic",
                            font_size=10, ax=ax)
    ax.set_title("E. 그랜저 인과 (FDR 5%에서 유의한 방향, 화살표 = 앞서는 쪽 → 뒤따르는 쪽)")
    ax.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    return save(fig, "E_granger_graph.png")


def fig_net() -> str:
    sm = pd.read_parquet(cfg.OUT_DIR / "analysis_connectedness_summary.parquet").sort_values("net")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(sm.name, sm.net, color=[BLUE if v > 0 else GRAY for v in sm.net])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("NET = TO − FROM (%p)")
    ax.set_title("F. 자산별 순 파급 (양수: 주는 쪽, 음수: 받는 쪽)")
    return save(fig, "F_net_bar.png")


def fig_net_network() -> str:
    pairs = pd.read_parquet(cfg.OUT_DIR / "analysis_connectedness_pairs.parquet").head(25)
    g = nx.DiGraph()
    g.add_nodes_from(cfg.SYSTEM)
    g.add_weighted_edges_from(pairs[["source", "target", "net"]].itertuples(index=False))
    pos = circle_pos(cfg.SYSTEM)
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    nx.draw_networkx_nodes(g, pos, node_color=BLUE, node_size=500, ax=ax)
    nx.draw_networkx_edges(g, pos, edge_color=GRAY, arrowsize=16, node_size=500,
                           width=[d["weight"] * 0.9 for *_, d in g.edges(data=True)], ax=ax)
    nx.draw_networkx_labels(g, {k: (x * 1.33, y * 1.13) for k, (x, y) in pos.items()}, font_family="Malgun Gothic",
                            font_size=10, ax=ax)
    ax.set_title("F. 쌍별 순 파급 상위 25개 (화살표 = 주는 쪽 → 받는 쪽)")
    ax.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    return save(fig, "F_net_network.png")


def fig_rolling_conn() -> str:
    r = pd.read_parquet(cfg.OUT_DIR / "analysis_connectedness_rolling.parquet").set_index("date")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(r.total, color=BLUE, lw=1.6)
    ax.set_ylabel("전체 연결성 (%)")
    ax.set_title(f"F. 전체 연결성의 변화 ({cfg.ROLL_CONN_WINDOW}일 이동 창)")
    return save(fig, "F_total_rolling.png")


def fig_regime() -> str:
    r = pd.read_parquet(cfg.OUT_DIR / "analysis_regime.parquet").set_index("date")
    close = pd.read_parquet(cfg.OUT_DIR / "index_close_wide.parquet")[cfg.MARKET]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    a1.plot(close, color=INK, lw=1)
    a1.set_yscale("log")
    a1.set_ylabel("코스피 종가 (로그 눈금)")
    a2.fill_between(r.index, r.p_high_smoothed, color=BLUE, alpha=0.35, label="평활 확률")
    a2.plot(r.p_high_filtered, color=BLUE, lw=0.8, label="필터 확률 (그날까지 정보)")
    if "p_high_filtered_2v" in r:
        a2.plot(r.p_high_filtered_2v, color=INK, lw=0.6, alpha=0.7, label="필터 확률 (VKOSPI 변화를 함께 넣은 모형)")
    a2.set_ylabel("고변동성 국면 확률")
    a2.legend(frameon=False)
    a1.set_title("G. 코스피 2국면 모형: 고변동성 국면 확률")
    return save(fig, "G_regime.png")


def fig_macro() -> str:
    """VKOSPI 수준, 주식-채권 상관, 코스피-VKOSPI 상관."""
    level = pd.read_parquet(cfg.OUT_DIR / "macro_daily.parquet")
    rc = pd.read_parquet(cfg.OUT_DIR / "analysis_corr_rolling_macro.parquet")
    dcc = pd.read_parquet(cfg.OUT_DIR / "analysis_dcc_macro.parquet").set_index("date")
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(level["VKOSPI"], color=BLUE, lw=1)
    axes[0].set_ylabel("VKOSPI")
    axes[0].set_title("VKOSPI, 주식-채권 상관, 코스피-VKOSPI 상관")
    for ax, name, label in ((axes[1], cfg.BOND_MAIN, f"코스피 – {cfg.BOND_MAIN}"), (axes[2], cfg.VKOSPI_CHG, "코스피 – VKOSPI 변화")):
        ax.plot(rc[rc.name == name].set_index("date")["corr60"], color=GRAY, lw=0.9, label="60일 이동 상관")
        ax.plot(dcc[name], color=BLUE, lw=1.3, label="DCC 동적 상관")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylabel(label)
        ax.legend(frameon=False, ncol=2)
    return save(fig, "M_bond_vkospi.png")


def fig_wavelet() -> list[str]:
    """웨이블릿 코히어런스 지도 (가로: 날짜, 세로: 주기). 검은 선 안쪽이 우연 수준(95%)을 넘는 구간입니다."""
    z = np.load(cfg.OUT_DIR / "analysis_wavelet.npz", allow_pickle=False)
    dates, period, thr = pd.to_datetime(z["dates"]), z["period"], z["noise95"]
    names = []
    for key, file, label in ((cfg.BOND_MAIN, "I_wavelet_bond.png", f"코스피 수익률 – {cfg.BOND_MAIN} 수익률"),
                             (cfg.VKOSPI_CHG, "I_wavelet_vkospi.png", "코스피 수익률 – VKOSPI 변화")):
        coh = z[f"coh|{key}"]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        im = ax.pcolormesh(dates, np.log2(period), coh, cmap="Blues", vmin=0, vmax=1, shading="auto")
        ax.contour(dates, np.log2(period), np.nan_to_num(coh - thr[:, None], nan=-1), levels=[0], colors=INK, linewidths=0.5)
        ticks = [4, 8, 16, 32, 64, 128, 256]
        ax.set_yticks(np.log2(ticks), [str(t) for t in ticks])
        ax.invert_yaxis()
        ax.set_ylabel("주기 (거래일)")
        ax.set_title(f"I. 웨이블릿 코히어런스: {label} (빈 곳은 끝부분 영향 구간)")
        fig.colorbar(im, ax=ax, shrink=0.8, label="코히어런스")
        names.append(save(fig, file))
    return names


def make_figures(s: dict) -> list[str]:
    """보고서용 그림을 모두 만들고 파일 이름 목록을 돌려줍니다."""
    figs = [fig_corr(s), fig_rolling(), fig_partial(), fig_dcc(), fig_granger(), fig_net(), fig_net_network(),
            fig_rolling_conn(), fig_regime()]
    if s.get("M"):
        figs += [fig_macro(), *fig_wavelet()]
    return figs


# ---------- 문서 ----------
APP_MAP = [
    ("홈", "오늘의 시장 요약", "features_index: ret1, ret5, ret20, drawdown / features_breadth: adv_ratio"),
    ("홈", "시장 위험 수준", "features_risk: rv20, garch_vol / analysis_regime: p_high_filtered / features_market: vkospi, vkospi_z20"),
    ("홈", "예측 카드 (1일·1개월·3개월)", "labels: kospi_fwd1, fwd20, fwd60 (학습용 정답) + 위 변수 전체"),
    ("자금 흐름", "업종별 거래대금 비중", "features_flow: value_share, value_share_vs20"),
    ("자금 흐름", "업종별 시가총액 비중 변화", "features_flow: cap_share, cap_share_chg20"),
    ("자금 흐름", "이동 경로 (순 파급 네트워크)", "analysis_connectedness_pairs, analysis_connectedness_summary (같은 날 동조 기준임을 화면에 표시)"),
    ("자금 흐름", "위험선호 지표", "features_market: risk_appetite 와 구성 항목"),
    ("요인 분석", "업종 상대강도·베타", "features_index: rs5, rs20 / features_risk: beta60"),
    ("요인 분석", "상관 구조", "analysis_corr_static, analysis_corr_rolling, analysis_dcc"),
    ("요인 분석", "주식-채권 관계", "features_market: sb_corr20_krx, sb_corr60_krx / analysis_dcc_macro"),
    ("요인 분석", "직접 연결·선행 관계", "analysis_partial_edges, analysis_granger"),
    ("요인 분석", "시장 폭·유동성·집중도", "features_breadth: above_ma20_ratio, turnover_mkt, amihud_median, hhi, top10_share"),
]


def macro_notes(s: dict) -> list[str]:
    """채권·VKOSPI 자료를 어떻게 썼는지에 대한 기록."""
    m, pm = s.get("M"), s["panel"].get("macro")
    if not m or not pm:
        return []
    miss = ", ".join(f"{k} {v}일" for k, v in pm["missing"].items())
    return [
        f"- 채권지수 원본에는 그룹이 {len(pm['bond_groups'])}개({', '.join(pm['bond_groups'])}) 있습니다. 그중 {', '.join(cfg.BONDS.values())}의 "
        "총수익지수(이자 재투자 포함)를 썼습니다. 순가격지수는 이자 수입이 빠져 수익률 계산에 맞지 않아 쓰지 않았습니다.",
        f"- 파생상품지수 원본에는 지수가 {pm['drv_names']}개 있고, 그중 `{cfg.VKOSPI_NAME}`(VKOSPI) 하나만 썼습니다.",
        f"- 주식 거래일({s['panel']['n_days']:,}일)에 맞췄을 때 값이 없는 날: {miss}. 주식 거래일이 아닌 날의 값 {pm['days_not_in_stock']}일은 버렸습니다. "
        f"채권·VKOSPI를 함께 쓰는 분석의 표본은 {m['n']:,}일입니다.",
        f"- 대표 채권지수는 {cfg.BOND_MAIN}으로 정했습니다. 두 채권지수의 하루 수익률 상관이 {m['A']['bond_bond']:.2f}라 어느 쪽을 써도 결과가 비슷합니다.",
        "- 위험선호 합성지표: 다섯 항목(코스피 20일 수익률, −VKOSPI, KOSDAQ−KOSPI 20일 상대강도, 소형−대형 20일 상대강도, −주식-채권 60일 상관)을 "
        "각각 과거 250일로 표준화해 같은 가중치(각 1/5)로 평균했습니다. 예전 세 항목 평균은 `risk_appetite_3` 열에 남겼습니다.",
        "- 기존 A~H 결과(업종 16변수)는 그대로 두고, 채권·VKOSPI는 따로 덧붙여 분석했습니다. 16변수 체계에 넣으면 앞의 결과와 비교하기 어려워지기 때문입니다.",
        "- 2변수 국면 모형과 웨이블릿 코히어런스는 직접 구현했고, 답을 아는 예제로 단위 테스트 7개를 통과했습니다"
        "(`backend/analysis/tests/test_wavelet_hmm.py`).",
        f"- 웨이블릿 코히어런스의 '우연 수준'은 서로 무관한 백색잡음 쌍 {m['I']['sims']}개로 구한 주기별 95% 분위수입니다.",
    ]


def write_summary(s: dict, figs: list[str]) -> None:
    """docs/analysis/summary.md 를 씁니다."""
    p, f3, e, f = s["panel"], s["features"], s["E"], s["F"]
    lines = [
        "# KRX 데이터 2차 가공 및 상관·연결성 분석 요약", "",
        f"- 분석 기간: {p['first']} ~ {p['last']} (거래일 {p['n_days']:,}일, 수익률 {s['n_returns']:,}개)",
        "- 다시 실행: `python backend/analysis/run_all.py`",
        "- 이 문서는 분석 방법을 연습하기 위한 자료이며 투자 권유가 아닙니다.", "",
        "## 1. 단계별로 한 일", "",
        "| 단계 | 한 일 | 결과 |", "|---|---|---|",
        "| 1 점검 | 원본 7종의 행 수, 기간, 중복, 숫자 형식, 지수 이름 확인 | 중복 0건. `bond_idx`, `drv_idx` 는 2026-12-13에 받아 추가 |",
        f"| 2 정제 패널 | 지수 {p['index_names']}개와 종목 {p['stock_codes']:,}개를 긴 형식으로 정리 | 지수 {p['index_rows']:,}행, 종목 {p['stock_rows']:,}행 "
        f"(거래정지 표시 {p['halted_rows']:,}행, 상장 첫날 표시 {p['first_day_rows']:,}행) |",
        f"| 3 변수 | 수익률·추세, 변동성·위험, 시장 폭·유동성, 자금 흐름, 레이블 | 변수 파일 5개 + `labels.parquet` (GARCH 값은 {f3['garch_first']}부터) |",
        "| 4 관계 분석 | A 정적 상관 ~ I 웨이블릿 코히어런스 | 아래 핵심 발견 참고 |", "",
        "## 2. 분석 대상 지수 (22개)", "",
        f"- 대표: {', '.join(cfg.REP)}", f"- 규모: {', '.join(cfg.SIZE)}", f"- 업종(15): {', '.join(cfg.SECTOR_NAMES)}",
        f"- VAR·그랜저·연결성에 넣은 변수(16): 업종 15개 + 코스닥. 코스피와 규모 지수는 업종의 합이라 뺐습니다.", "",
        "## 3. 생략한 것과 이유", "",
        *([f"- {x}" for x in [*f3["skipped"], *s["skipped"]]] or ["- 생략한 항목은 없습니다."]),
        "- 처음 실행 때는 채권지수(`bond_idx`)와 파생상품지수(`drv_idx`)의 API 승인이 나지 않아 다섯 항목(VKOSPI 변수, 주식-채권 이동 상관, "
        "주식-채권 동적 상관, 국면 모형의 VKOSPI 입력, 웨이블릿 코히어런스)을 생략했습니다. 2026-12-13에 두 자료를 받아 모두 채웠습니다.",
        *macro_notes(s), "",
        "## 4. 판단 기록", "",
        "- 업종에서 `제조`, `금융`은 여러 업종을 묶은 지수라 제외했습니다. 2024-07에 시작한 `IT 서비스`, `부동산`, `오락·문화`는 기간이 짧아 제외했습니다. "
        "`비금속`, `섬유·의류`, `종이·목재`, `의료·정밀기기`는 시가총액 비중이 0.1% 안팎이라 제외했습니다.",
        "- 상관이 1에 가까운 쌍을 확인했습니다: " + ", ".join(f"{a}–{b}({v:.3f})" for a, b, v in s["A"]["near_one"])
        + ". 모두 같은 종목을 담은 대표·규모 지수끼리라서 정상이며, 이 지수들은 VAR 계열 분석에 넣지 않았습니다.",
        f"- VAR 시차: AIC {e['lag_aic']}, BIC {e['lag_bic']}. 둘 다 0을 골라, 그랜저 검정과 연결성에는 최소값인 시차 1을 썼습니다.",
        f"- 이동 연결성은 창 {f['rolling']['window']}일, {f['rolling']['step']}일 간격, 시차 {f['rolling']['lag']}로 계산했습니다. "
        "변수가 16개라 120일 창은 추정이 불안정해 250일로 늘렸습니다.",
        "- GARCH 변동성은 미래 정보가 섞이지 않도록 약 3개월(63거래일)마다 그때까지의 자료로 모수를 다시 추정했습니다.",
        "- 연결성이 76%대로 높게 나와 원인을 확인했습니다. VAR 계수를 0으로 두어도 값이 거의 같아(차이 0.1%p), "
        "높은 값은 같은 날의 상관에서 나옵니다. 앱의 '자금 이동 경로'에 쓸 때는 '같은 날 동조'라고 표시해야 합니다.",
        "- 그랜저 결과가 2026년 급변동 때문인지 확인했습니다. 2025년까지만 써도 '다른 업종 → 전기전자' 방향이 8쌍 중 7쌍으로 같은 모양입니다. "
        "2026년만 떼어 보면(223일) 유의한 쌍이 없습니다.",
        "- 공적분: Johansen 추적 통계량이 기준값을 조금 넘는 수준이라(코스피–코스닥 17.4 대 15.5) 강한 증거로 보기 어렵습니다.", "",
        "## 5. 핵심 발견", "", *[f"{i}. {x}" for i, x in enumerate(findings(s), 1)], "",
        "## 6. 그림", "", *[f"- [{name}](figures/{name})" for name in figs], "",
        "## 7. 앱 화면과의 연결 (제안)", "",
        "앱 화면 구성은 아직 확정되지 않아, 화면 이름(홈, 자금 흐름, 요인 분석)에 맞춘 제안입니다.", "",
        "| 화면 | 카드 | 쓰는 변수·분석 |", "|---|---|---|", *[f"| {a} | {b} | {c} |" for a, b, c in APP_MAP], "",
    ]
    cfg.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


DICTIONARY = """# 가공 데이터 컬럼 사전

`python backend/analysis/run_all.py` 가 만드는 파일입니다. 원본(`raw/krx/`)은 수정하지 않습니다.
"사용 가능 시점"이 `t 마감 후`인 값은 날짜 t 의 장이 끝난 뒤에 알 수 있고, t+1 일 이후의 예측에 쓸 수 있습니다.

## 정제 패널

| 파일 | 컬럼 | 의미 | 단위 |
|---|---|---|---|
| `index_daily.parquet` | date, family, name | 날짜, 계열(krx/kospi/kosdaq), 지수 이름 | - |
| | open, high, low, close | 시가, 고가, 저가, 종가 | 포인트 |
| | volume, value, mktcap | 거래량, 거래대금, 시가총액 | 주, 원, 원 |
| `stock_daily.parquet` | date, market, code, name | 날짜, 시장, 종목코드, 종목 이름 | - |
| | open, high, low, close | 시가, 고가, 저가, 종가 (거래정지일의 시가·고가·저가는 결측) | 원 |
| | chg_rate | 전일 대비 등락률 | % |
| | volume, value, mktcap, shares | 거래량, 거래대금, 시가총액, 상장주식수 | 주, 원, 원, 주 |
| | halted | 거래량이 0인 날 | True/False |
| | first_day | 자료 시작일 이후에 종목이 처음 나온 날(상장 첫날) | True/False |
| `index_close_wide.parquet` | (행=날짜, 열=선정 지수 22개) | 종가 | 포인트 |
| `index_ret_wide.parquet` | (같은 구조) | 하루 로그수익률 = ln(종가_t / 종가_t-1) | 비율 |
| `macro_daily.parquet` | (행=주식 거래일) KRX 채권, 국고채 | 채권 총수익지수 (KRX 채권지수, KTB 지수) | 포인트 |
| | KRX 채권 수익률, 국고채 수익률 | 채권지수 평균 수익률(금리) | % |
| | KRX 채권 듀레이션, 국고채 듀레이션 | 채권지수 평균 듀레이션 | 년 |
| | VKOSPI | 코스피 200 변동성지수 종가 | 포인트 |
| `macro_ret_wide.parquet` | VKOSPI 변화, KRX 채권, 국고채 | 하루 로그 변화(VKOSPI)와 하루 로그수익률(채권) | 비율 |

## 변수 (모두 t 마감 후 사용 가능)

| 파일 | 컬럼 | 의미와 계산식 | 단위 |
|---|---|---|---|
| `features_index.parquet` | date, name | 날짜, 지수 | - |
| | ret1, ret5, ret20, ret60 | 로그수익률 1일, 최근 5/20/60일 누적 | 비율 |
| | mom120 | 최근 120일 누적 로그수익률 | 비율 |
| | ma20_gap, ma60_gap | 종가 / 이동평균(20, 60일) − 1 | 비율 |
| | drawdown | 종가 / 그날까지의 최고 종가 − 1 | 비율 |
| | mdd_to_date | 그날까지 drawdown 의 최솟값 | 비율 |
| | mdd60 | 최근 60일 안에서 (종가 / 60일 최고 − 1) 의 최솟값 | 비율 |
| | rs5, rs20 | 지수 누적수익률 − 코스피 누적수익률 (5, 20일) | 비율 |
| `features_risk.parquet` | rv20, rv60 | 하루 수익률 표준편차(20, 60일) × √252 | 연율 |
| | parkinson20 | √(mean(ln(고/저)²) / (4 ln 2)) × √252, 20일 | 연율 |
| | gk20 | √(mean(0.5 ln(고/저)² − (2 ln 2 − 1) ln(종/시)²)) × √252, 20일 | 연율 |
| | garch_vol | GARCH(1,1) 이 예측한 다음 날 변동성. 모수는 63거래일마다 과거 자료로 재추정 | 연율 |
| | beta60 | 60일 cov(지수, 코스피) / var(코스피) | 배 |
| `features_breadth.parquet` | date, market | 날짜, 시장(KOSPI/KOSDAQ). 하루 1행 | - |
| | n_stocks, adv, dec | 종목 수, 오른 종목 수, 내린 종목 수 | 개 |
| | adv_ratio | adv / n_stocks | 비율 |
| | adl | (adv − dec) 의 누적합 | 개 |
| | above_ma20_ratio | 20일 이동평균 위에 있는 종목 비율 (등락률을 이어 붙인 가격 기준) | 비율 |
| | turnover_mkt | 시장 전체 거래대금 / 시가총액 | 비율 |
| | turnover_median | 종목별 거래대금 / 시가총액 의 중앙값 | 비율 |
| | amihud_median | 종목별 |수익률| / 거래대금(10억 원) 의 중앙값 | 1/10억 원 |
| | top10_share, hhi | 시가총액 상위 10종목 비중, 시가총액 비중 제곱합 | 비율 |
| | n_value_surge | 거래대금이 전날까지 20일 평균의 3배 이상인 종목 수 | 개 |
| `features_flow.parquet` | date, sector | 날짜, 업종 | - |
| | value_share | 업종지수 거래대금 / 코스피 거래대금 | 비율 |
| | value_share_vs20 | value_share / 전날까지 20일 평균 − 1 | 비율 |
| | cap_share, cap_share_chg20 | 업종지수 시가총액 / 코스피 시가총액, 20일 전 대비 차이 | 비율 |
| `features_market.parquet` | kosdaq_minus_kospi_5, _20 | 코스닥 − 코스피 누적수익률 | 비율 |
| | small_minus_large_5, _20 | 코스피 소형주 − 대형주 누적수익률 | 비율 |
| | kospi_ret20 | 코스피 20일 누적수익률 | 비율 |
| | vkospi | VKOSPI(코스피 200 변동성지수) 종가 | 포인트 |
| | vkospi_chg | VKOSPI 의 하루 로그 변화 = ln(VKOSPI_t / VKOSPI_t-1) | 비율 |
| | vkospi_z20 | (VKOSPI − 20일 평균) / 20일 표준편차 | 표준편차 |
| | bond_ret_krx, bond_ret_ktb | KRX 채권지수, KTB 지수 총수익지수의 하루 로그수익률 | 비율 |
| | bond_yield_krx, bond_yield_ktb | 채권지수 평균 수익률(금리) | % |
| | sb_corr20_*, sb_corr60_* | 코스피 수익률과 채권 수익률의 20, 60일 이동 상관 (krx, ktb) | 상관계수 |
| | z_* | 코스피 20일 수익률, 상대강도 2개, VKOSPI, 주식-채권 60일 상관(KRX 채권)을 과거 250일 평균·표준편차로 표준화 | 표준편차 |
| | risk_appetite | (z_kospi_ret20 + z_kosdaq_minus_kospi_20 + z_small_minus_large_20 − z_vkospi − z_sb_corr60) / 5 | 표준편차 |
| | risk_appetite_3 | 채권·VKOSPI 를 받기 전에 쓰던 세 항목 평균 (비교용) | 표준편차 |

## 레이블 (변수와 섞지 않음, 미래 정보)

| 파일 | 컬럼 | 의미 | 사용 가능 시점 |
|---|---|---|---|
| `labels.parquet` | kospi_fwd1, fwd20, fwd60 | t+1 ~ t+h 일의 코스피 누적 로그수익률 | t+h 마감 후 |
| | kosdaq_fwd1, fwd20, fwd60 | 같은 값, 코스닥 | t+h 마감 후 |
| | *_up1, up20, up60 | 위 수익률이 0보다 크면 1 | t+h 마감 후 |

끝부분은 미래가 없어 결측입니다(1일 1행, 20일 20행, 60일 60행).

## 분석 결과

| 파일 | 내용 |
|---|---|
| `analysis_stationarity.csv` | 지수별 ADF, KPSS 통계량과 p 값 (로그수익률, 로그가격) |
| `analysis_corr_static.csv` | 지수 쌍별 피어슨, 스피어만 상관 |
| `analysis_corr_rolling.parquet` | 코스피 대비 20, 60일 이동 상관 (date, name, corr20, corr60) |
| `analysis_partial_edges.csv` | GraphicalLassoCV 편상관 엣지 (a, b, partial_corr, corr) |
| `analysis_dcc.parquet` | 코스피 대비 DCC 동적 상관 (행=날짜, 열=업종·코스닥) |
| `analysis_granger.csv` | 그랜저 검정 (cause, effect, lag, f, p, p_fdr, significant) |
| `analysis_connectedness_table.parquet` | 정규화한 GFEVD 표 (행=받는 쪽, 열=주는 쪽, %) |
| `analysis_connectedness_summary.parquet` | 자산별 TO, FROM, NET (%) |
| `analysis_connectedness_pairs.parquet` | 쌍별 순 파급 (source → target, %p) |
| `analysis_connectedness_rolling.parquet` | 250일 이동 창의 전체 연결성과 자산별 NET |
| `analysis_regime.parquet` | 고변동성 국면 확률 (p_high_filtered 는 그날까지 정보, p_high_smoothed 는 전체 기간 정보). `_2v` 가 붙은 열은 VKOSPI 변화를 함께 넣은 2변수 모형 |
| `analysis_stationarity_macro.csv` | VKOSPI, 채권지수의 ADF, KPSS 검정 |
| `analysis_corr_macro.csv` | 지수 22개와 VKOSPI 변화·채권 수익률의 피어슨, 스피어만 상관 |
| `analysis_corr_rolling_macro.parquet` | 코스피 대비 VKOSPI 변화·채권 수익률의 20, 60일 이동 상관 |
| `analysis_dcc_macro.parquet` | 코스피 대비 VKOSPI 변화·채권의 DCC 동적 상관 |
| `analysis_granger_macro.csv` | 채권·VKOSPI 와 주가지수 사이의 양방향 그랜저 검정 (coef 는 표준화한 1일 시차 계수) |
| `analysis_connectedness_ext_summary.parquet`, `_ext_table.parquet` | 업종 16개 + VKOSPI 변화 + KRX 채권의 연결성 |
| `analysis_wavelet_bands.parquet` | 주기 구간별 평균 코히어런스 시계열 (pair = KRX 채권 또는 VKOSPI 변화) |
| `analysis_wavelet.npz` | 코히어런스 전체 지도(주기 × 날짜), 위상, 주기별 우연 수준(95%) |
| `analysis_coint.csv` | Johansen 추적 통계량과 95% 기준값 |
| `analysis_summary.json` | 단계별 요약 숫자 |
"""


def run() -> list[str]:
    """그림과 문서를 만듭니다."""
    s = load_summary()
    figs = make_figures(s)
    write_summary(s, figs)
    (cfg.OUT_DIR / "README.md").write_text(DICTIONARY, encoding="utf-8")
    return figs


if __name__ == "__main__":
    print(run())
