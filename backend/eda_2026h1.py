"""2026년 상반기(1~6월) KRX·DART 데이터 탐색 분석(EDA).

그림은 docs/forecast/figures, 숫자 요약은 docs/forecast/results/eda_summary.json 에 저장합니다.
실행: python eda_2026h1.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller

from data_paths import DATA_DIR
from market_features import FEATURES, INVESTOR_COLS, add_features, build_daily_table, read_krx_csv, read_web_daily, read_web_json, to_num

START, END = "20260101", "20260630"
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs" / "forecast"
FIG_DIR, RES_DIR = DOCS_DIR / "figures", DOCS_DIR / "results"

# 색: 범주형 고정 순서 (파랑, 주황, 청록, 노랑, 분홍, 초록, 보라, 빨강)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
UP, DOWN = "#f47230", "#257de0"  # 양(+)과 음(-)을 나누는 두 색

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.dpi": 130, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "font.size": 9, "legend.frameon": False, "lines.linewidth": 1.8,
})


def save(fig: plt.Figure, name: str) -> None:
    """그림을 PNG 로 저장하고 닫습니다."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def fig_index(d: pd.DataFrame) -> dict:
    """KOSPI 지수 흐름, 일별 수익률, 20일 변동성."""
    r = d["ret"].dropna()
    vol20 = d["ret"].rolling(20).std() * np.sqrt(252) * 100
    dd = d["close"] / d["close"].cummax() - 1
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, height_ratios=[2, 1.2, 1.2])
    ax[0].plot(d.index, d["close"], color=C[0])
    ax[0].set_title("KOSPI 종가 (2026년 1~6월)")
    for when, label in ((d["close"].idxmax(), "최고"), (d.index[0], "시작"), (d.index[-1], "6월 말")):
        ax[0].annotate(f"{label} {d.loc[when, 'close']:,.0f}", (when, d.loc[when, "close"]), xytext=(0, 8),
                       textcoords="offset points", ha="center", color=INK, fontsize=8)
    ax[1].bar(r.index, r * 100, color=np.where(r > 0, UP, DOWN), width=1.0)
    ax[1].set_title("일별 수익률 (%)")
    ax[2].plot(vol20.index, vol20, color=C[6])
    ax[2].set_title("20일 변동성 (연 환산, %)")
    save(fig, "01_kospi_overview")

    monthly = d["close"].resample("ME").last().pct_change()
    monthly.iloc[0] = d["close"].resample("ME").last().iloc[0] / d["close"].iloc[0] - 1
    return {
        "first_close": float(d["close"].iloc[0]), "last_close": float(d["close"].iloc[-1]),
        "max_close": float(d["close"].max()), "max_date": d["close"].idxmax().strftime("%Y-%m-%d"),
        "h1_return_pct": float((d["close"].iloc[-1] / d["close"].iloc[0] - 1) * 100),
        "n_days": int(len(d)), "mean_daily_pct": float(r.mean() * 100), "std_daily_pct": float(r.std() * 100),
        "ann_vol_pct": float(r.std() * np.sqrt(252) * 100), "skew": float(r.skew()), "kurt_excess": float(r.kurt()),
        "min_daily_pct": float(r.min() * 100), "min_date": r.idxmin().strftime("%Y-%m-%d"),
        "max_daily_pct": float(r.max() * 100), "max_ret_date": r.idxmax().strftime("%Y-%m-%d"),
        "up_day_ratio": float((r > 0).mean()), "max_drawdown_pct": float(dd.min() * 100),
        "days_abs_over_3pct": int((r.abs() > 0.03).sum()),
        "monthly_return_pct": {k.strftime("%Y-%m"): round(float(v) * 100, 1) for k, v in monthly.items()},
        "vol20_first_pct": float(vol20.dropna().iloc[0]), "vol20_last_pct": float(vol20.iloc[-1]),
        "vol20_max_pct": float(vol20.max()),
    }


def fig_return_structure(d: pd.DataFrame) -> dict:
    """수익률 분포와 자기상관(어제와 오늘의 관련성)."""
    r = d["ret"].dropna()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].hist(r * 100, bins=25, color=C[0], edgecolor="white", linewidth=1)
    xs = np.linspace(r.min(), r.max(), 200)
    pdf = np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi))
    ax[0].plot(xs * 100, pdf * len(r) * (r.max() - r.min()) / 25, color=INK2, linewidth=1.2, linestyle="--")
    ax[0].set_title("일별 수익률 분포 (점선: 정규분포)")
    ax[0].set_xlabel("수익률 (%)")
    conf = 1.96 / np.sqrt(len(r))
    for a, series, title in ((ax[1], r, "수익률의 자기상관"), (ax[2], r ** 2, "수익률 제곱(변동성)의 자기상관")):
        vals = acf(series, nlags=15)[1:]
        a.bar(range(1, 16), vals, color=C[0], width=0.6)
        a.axhline(conf, color=INK2, linestyle="--", linewidth=0.8)
        a.axhline(-conf, color=INK2, linestyle="--", linewidth=0.8)
        a.axhline(0, color=AXIS, linewidth=0.8)
        a.set_title(title)
        a.set_xlabel("시차 (거래일)")
    save(fig, "02_return_structure")
    lb = acorr_ljungbox(r, lags=[5, 10], return_df=True)
    lb2 = acorr_ljungbox(r ** 2, lags=[5, 10], return_df=True)
    return {
        "acf1": float(acf(r, nlags=1)[1]), "acf_conf": float(conf),
        "ljungbox_ret_p5": float(lb["lb_pvalue"].iloc[0]), "ljungbox_ret_p10": float(lb["lb_pvalue"].iloc[1]),
        "ljungbox_sq_p5": float(lb2["lb_pvalue"].iloc[0]), "ljungbox_sq_p10": float(lb2["lb_pvalue"].iloc[1]),
        "arch_lm_p": float(het_arch(r - r.mean(), nlags=5)[1]),
        "adf_p_price": float(adfuller(np.log(d["close"]))[1]), "adf_p_return": float(adfuller(r)[1]),
    }


def fig_indices() -> dict:
    """KOSPI 계열 지수별 상반기 수익률과 시장 간 비교."""
    kospi = read_krx_csv("kospi_idx", START, END)
    kospi["c"] = to_num(kospi["CLSPRC_IDX"])
    p = kospi.pivot_table(index="BAS_DD", columns=kospi["IDX_NM"].str.strip(), values="c")
    h1 = (p.iloc[-1] / p.iloc[0] - 1) * 100
    sectors = ["전기전자", "보험", "건설", "금융", "유통", "증권", "의료·정밀기기", "통신", "기계·장비", "운송장비·부품",
               "화학", "일반서비스", "음식료·담배", "금속", "운송·창고", "섬유·의류", "IT 서비스", "부동산", "비금속",
               "제약", "전기·가스", "종이·목재", "오락·문화"]
    s = h1[[x for x in sectors if x in h1.index]].sort_values()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(s.index, s.values, color=np.where(s.values > 0, UP, DOWN), height=0.62)
    ax.axvline(h1["코스피"], color=INK, linewidth=1, linestyle="--")
    ax.text(h1["코스피"], len(s) - 0.4, f" KOSPI {h1['코스피']:+.0f}%", color=INK, fontsize=8, va="bottom")
    for i, v in enumerate(s.values):
        ax.text(v + (3 if v > 0 else -3), i, f"{v:+.0f}", va="center", ha="left" if v > 0 else "right", color=INK, fontsize=8)
    ax.set_title("KOSPI 업종지수별 상반기 수익률 (%)")
    ax.grid(axis="y", visible=False)
    save(fig, "03_sector_returns")

    size = ["코스피 대형주", "코스피 중형주", "코스피 소형주"]
    kosdaq = read_krx_csv("kosdaq_idx", START, END)
    kq = kosdaq[kosdaq["IDX_NM"].str.strip() == "코스닥"].set_index("BAS_DD")["CLSPRC_IDX"].pipe(to_num)
    lines = {"KOSPI": p["코스피"], "KOSPI 200": p["코스피 200"], "대형주": p[size[0]], "중형주": p[size[1]],
             "소형주": p[size[2]], "KOSDAQ": kq}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (name, series) in enumerate(lines.items()):
        idx = pd.to_datetime(series.index, format="%Y%m%d")
        vals = series / series.iloc[0] * 100
        ax.plot(idx, vals, color=C[i], label=name)
        ax.annotate(f"{name} {vals.iloc[-1]:.0f}", (idx[-1], vals.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_title("시장·규모별 지수 (2026-01-02 = 100)")
    ax.legend(ncol=6, loc="upper left", fontsize=8)
    save(fig, "04_market_compare")
    rk = np.log(p["코스피"]).diff().dropna()
    rq = np.log(kq).diff().dropna()
    return {
        "h1_return_pct": {k: round(float(v), 1) for k, v in h1[["코스피", "코스피 200", *size, "전기전자"]].items()},
        "kosdaq_h1_return_pct": round(float((kq.iloc[-1] / kq.iloc[0] - 1) * 100), 1),
        "sector_return_pct": {k: round(float(v), 1) for k, v in s.sort_values(ascending=False).items()},
        "n_sector_up": int((s > 0).sum()), "n_sector": int(len(s)),
        "corr_kospi_kosdaq": float(rk.corr(rq)),
    }


def fig_stocks(d: pd.DataFrame) -> dict:
    """종목 단위: 시장 폭, 상위 종목 쏠림, 종목별 상반기 수익률 분포."""
    stk = read_krx_csv("kospi_stk", START, END, usecols=["BAS_DD", "ISU_CD", "ISU_NM", "TDD_CLSPRC", "MKTCAP", "FLUC_RT"])
    stk["cap"], stk["px"] = to_num(stk["MKTCAP"]), to_num(stk["TDD_CLSPRC"])
    first, last = stk[stk["BAS_DD"] == stk["BAS_DD"].min()], stk[stk["BAS_DD"] == stk["BAS_DD"].max()]
    both = first.merge(last, on="ISU_CD", suffixes=("_a", "_b"))
    both["ret"] = (both["cap_b"] / both["cap_a"] - 1) * 100  # 시가총액 변화율(증자·분할 영향 포함)
    top = both.nlargest(10, "cap_b")[["ISU_NM_b", "cap_a", "cap_b", "ret"]]
    total_a, total_b = first["cap"].sum(), last["cap"].sum()
    top["contrib_pct"] = (top["cap_b"] - top["cap_a"]) / (total_b - total_a) * 100

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(d.index, d["adv_ratio"].rolling(5).mean() * 100, color=C[0])
    ax[0, 0].axhline(50, color=AXIS, linewidth=0.8)
    ax[0, 0].set_title("오른 종목 비율 (5일 평균, %)")
    ax[0, 1].plot(d.index, d["top10_share"] * 100, color=C[1])
    ax[0, 1].set_title("시가총액 상위 10종목 비중 (%)")
    clipped = both["ret"].clip(-80, 200)
    ax[1, 0].hist(clipped, bins=40, color=C[0], edgecolor="white", linewidth=1)
    ax[1, 0].axvline(both["ret"].median(), color=INK, linestyle="--", linewidth=1)
    ax[1, 0].text(both["ret"].median(), ax[1, 0].get_ylim()[1] * 0.92, f" 중간값 {both['ret'].median():+.1f}%", fontsize=8, color=INK)
    ax[1, 0].set_title("종목별 상반기 시가총액 변화율 (%, 200 초과는 200)")
    t = top.sort_values("contrib_pct")
    ax[1, 1].barh(t["ISU_NM_b"], t["contrib_pct"], color=C[0], height=0.62)
    for i, v in enumerate(t["contrib_pct"]):
        ax[1, 1].text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax[1, 1].set_title("시가총액 증가분 기여도 (%)")
    ax[1, 1].grid(axis="y", visible=False)
    save(fig, "05_stocks")
    return {
        "n_stocks_first": int(len(first)), "n_stocks_last": int(len(last)),
        "stock_median_change_pct": float(both["ret"].median()), "stock_up_ratio": float((both["ret"] > 0).mean()),
        "stock_beat_index_ratio": float((both["ret"] > (total_b / total_a - 1) * 100).mean()),
        "top10_share_first_pct": float(d["top10_share"].iloc[0] * 100), "top10_share_last_pct": float(d["top10_share"].iloc[-1] * 100),
        "adv_ratio_mean_pct": float(d["adv_ratio"].mean() * 100),
        "top10": [{"name": n, "cap_change_pct": round(float(r), 1), "contrib_pct": round(float(c), 1),
                   "weight_last_pct": round(float(b / total_b * 100), 1)}
                  for n, b, r, c in zip(top["ISU_NM_b"], top["cap_b"], top["ret"], top["contrib_pct"])],
        "top2_contrib_pct": float(top["contrib_pct"].iloc[:2].sum()),
    }


def fig_investors(d: pd.DataFrame) -> dict:
    """투자자별 순매수 누적과 KOSPI 수익률의 관계."""
    net = read_web_daily("investor_daily_kospi_net_value", START, END)
    net.index = pd.to_datetime(net.index, format="%Y%m%d")
    groups = {"외국인": d["foreign_net"], "기관": d["inst_net"], "개인": d["indiv_net"]}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.5, 1])
    for i, (name, s) in enumerate(groups.items()):
        cum = s.cumsum() / 1e12
        ax[0].plot(d.index, cum, color=C[i], label=name)
        ax[0].annotate(f"{name} {cum.iloc[-1]:+.0f}조", (d.index[-1], cum.iloc[-1]), xytext=(4, 0),
                       textcoords="offset points", va="center", fontsize=8, color=INK)
    ax[0].axhline(0, color=AXIS, linewidth=0.8)
    ax[0].set_title("투자자별 누적 순매수 (조 원)")
    ax[0].legend(loc="upper left")
    detail = (net.sum() / 1e12).rename(INVESTOR_COLS).drop("TRDVAL_TOT").sort_values()
    ax[1].barh(detail.index, detail.values, color=np.where(detail.values > 0, UP, DOWN), height=0.62)
    ax[1].axvline(0, color=AXIS, linewidth=0.8)
    ax[1].set_title("세부 투자자별 상반기 순매수 합계 (조 원)")
    ax[1].grid(axis="y", visible=False)
    save(fig, "06_investors")
    out: dict = {"cum_net_trillion": {k: round(float(v.sum() / 1e12), 1) for k, v in groups.items()},
                 "detail_net_trillion": {k: round(float(v), 1) for k, v in detail.items()}}
    nxt = d["ret"].shift(-1)
    for key, col in (("foreign", "foreign_net_r"), ("inst", "inst_net_r"), ("indiv", "indiv_net_r")):
        out[f"corr_same_day_{key}"] = float(d[col].corr(d["ret"]))
        out[f"corr_next_day_{key}"] = float(d[col].corr(nxt))
    out["foreign_sell_day_ratio"] = float((d["foreign_net"] < 0).mean())
    return out


def fig_short_foreign_valuation(d: pd.DataFrame) -> dict:
    """공매도 비중, 외국인 보유 비중, 지수 PER·PBR·배당수익률."""
    panels = [("short_r", 100, "공매도 거래대금 비중 (%, 거래대금 대비)", C[7]),
              ("foreign_hold", 1, "외국인 보유 비중 (%, 시가총액 기준)", C[0]),
              ("per", 1, "KOSPI PER (배)", C[2]), ("pbr", 1, "KOSPI PBR (배)", C[6]),
              ("div_yield", 1, "KOSPI 배당수익률 (%)", C[5])]
    fig, ax = plt.subplots(len(panels), 1, figsize=(9, 10), sharex=True)
    for a, (col, mult, title, color) in zip(ax, panels):
        a.plot(d.index, d[col] * mult, color=color)
        a.set_title(title)
        a.annotate(f"{d[col].iloc[-1] * mult:.2f}", (d.index[-1], d[col].iloc[-1] * mult), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=8, color=INK)
    save(fig, "07_short_foreign_valuation")
    earnings_idx = d["close"] / d["per"]  # 지수 ÷ PER = 지수 단위 이익
    return {
        "short_r_mean_pct": float(d["short_r"].mean() * 100), "short_r_max_pct": float(d["short_r"].max() * 100),
        "short_r_first_pct": float(d["short_r"].iloc[:20].mean() * 100), "short_r_last_pct": float(d["short_r"].iloc[-20:].mean() * 100),
        "foreign_hold_first": float(d["foreign_hold"].iloc[0]), "foreign_hold_last": float(d["foreign_hold"].iloc[-1]),
        "per_first": float(d["per"].iloc[0]), "per_last": float(d["per"].iloc[-1]), "per_max": float(d["per"].max()),
        "per_max_date": d["per"].idxmax().strftime("%Y-%m-%d"),
        "pbr_first": float(d["pbr"].iloc[0]), "pbr_last": float(d["pbr"].iloc[-1]),
        "div_first": float(d["div_yield"].iloc[0]), "div_last": float(d["div_yield"].iloc[-1]),
        "implied_earnings_growth_pct": float((earnings_idx.iloc[-1] / earnings_idx.iloc[0] - 1) * 100),
        "per_biggest_drop": float(d["per"].diff().min()), "per_biggest_drop_date": d["per"].diff().idxmin().strftime("%Y-%m-%d"),
    }


def fig_snapshots() -> dict:
    """월말 스냅샷: 종목별 외국인 지분율·공매도 잔고, 업종 분류별 시가총액 비중."""
    out: dict = {}
    months = ["20260130", "20260227", "20260331", "20260430", "20260529", "20260630"]
    rows = []
    for m in months:
        f = read_web_json(f"foreign_holding_stock_kospi_{m}")
        b = read_web_json(f"short_balance_stock_kospi_{m}")
        fr, bal = to_num(f["FORN_SHR_RT"]), to_num(b["BAL_RTO"])
        rows.append({"month": m, "foreign_median": fr.median(), "foreign_over30": (fr > 30).mean() * 100,
                     "short_bal_median": bal.median(), "short_bal_over2": (bal > 2).mean() * 100,
                     "short_bal_total_trillion": to_num(b["BAL_AMT"]).sum() / 1e12})
    snap = pd.DataFrame(rows)
    out["monthly_snapshots"] = snap.round(2).to_dict("records")

    a, b = read_web_json("sector_kospi_20260102"), read_web_json("sector_kospi_20260630")
    wa = to_num(a["MKTCAP"]).groupby(a["IDX_IND_NM"]).sum()
    wb = to_num(b["MKTCAP"]).groupby(b["IDX_IND_NM"]).sum()
    w = pd.DataFrame({"start": wa / wa.sum() * 100, "end": wb / wb.sum() * 100}).fillna(0).sort_values("end")
    w = w[w["end"] >= 1.0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.3, 1])
    y = np.arange(len(w))
    ax[0].barh(y - 0.2, w["start"], height=0.36, color=C[0], label="1월 2일")
    ax[0].barh(y + 0.2, w["end"], height=0.36, color=C[1], label="6월 30일")
    ax[0].set_yticks(y, w.index)
    ax[0].set_title("업종별 시가총액 비중 (%, 6월 말 1% 이상)")
    ax[0].legend(loc="lower right")
    ax[0].grid(axis="y", visible=False)
    x = pd.to_datetime(snap["month"], format="%Y%m%d").dt.strftime("%m월")
    ax[1].bar(x, snap["short_bal_total_trillion"], color=C[7], width=0.55)
    for i, v in enumerate(snap["short_bal_total_trillion"]):
        ax[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax[1].set_title("KOSPI 공매도 잔고 합계 (월말, 조 원)")
    ax[1].grid(axis="x", visible=False)
    save(fig, "08_sector_weight_short_balance")
    out["sector_weight_pct"] = {k: {"start": round(float(r["start"]), 1), "end": round(float(r["end"]), 1)}
                                for k, r in w.sort_values("end", ascending=False).iterrows()}
    out["n_sectors"] = int(a["IDX_IND_NM"].nunique())
    return out


def fig_dart_valuation() -> dict:
    """DART 재무제표로 계산한 종목별 PER·PBR (공시 접수일 기준)."""
    path = DATA_DIR / "processed" / "valuation_daily.csv"
    if not path.exists():
        return {}
    v = pd.read_csv(path, dtype={"stock_code": str, "BAS_DD": str}, usecols=["BAS_DD", "stock_code", "mktcap", "ni_ttm", "equity_owners", "PER", "PBR", "currency"])
    v = v[v["currency"].fillna("KRW") == "KRW"]
    g = v.groupby("BAS_DD")
    med = pd.DataFrame({"PER 중간값": g["PER"].median(), "PBR 중간값": g["PBR"].median(),
                        "적자 종목 비율": g["ni_ttm"].apply(lambda s: (s <= 0).sum() / s.notna().sum() * 100)})
    med.index = pd.to_datetime(med.index, format="%Y%m%d")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, col, color in zip(ax, med.columns, (C[2], C[6], C[7])):
        a.plot(med.index, med[col], color=color)
        a.set_title(f"종목 {col}" + (" (%)" if "비율" in col else " (배)"))
        a.tick_params(axis="x", labelrotation=30)
    save(fig, "09_dart_valuation")
    last = v[v["BAS_DD"] == v["BAS_DD"].max()]
    return {"n_stocks": int(last["stock_code"].nunique()), "per_median_first": float(med.iloc[0, 0]), "per_median_last": float(med.iloc[-1, 0]),
            "pbr_median_first": float(med.iloc[0, 1]), "pbr_median_last": float(med.iloc[-1, 1]),
            "loss_ratio_last_pct": float(med.iloc[-1, 2]), "pbr_below1_ratio_pct": float((last["PBR"] < 1).sum() / last["PBR"].notna().sum() * 100)}


def fig_lead_lag(d: pd.DataFrame) -> dict:
    """각 변수(오늘)와 이후 수익률(내일, 5일, 20일)의 상관관계."""
    d = add_features(d)
    fwd = {"다음 날": d["ret"].shift(-1), "5일 뒤까지": d["ret"].rolling(5).sum().shift(-5), "20일 뒤까지": d["ret"].rolling(20).sum().shift(-20)}
    table = pd.DataFrame({h: [d[c].corr(y) for c in FEATURES] for h, y in fwd.items()}, index=list(FEATURES.values()))
    n = {h: int(y.notna().sum()) for h, y in fwd.items()}
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(table.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(3), [f"{h}\n(표본 {n[h]}개)" for h in table.columns])
    ax.set_yticks(range(len(table)), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            val = table.values[i, j]
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color="white" if abs(val) > 0.35 else INK)
    ax.grid(False)
    ax.set_title("오늘의 변수와 이후 KOSPI 수익률의 상관계수")
    fig.colorbar(im, ax=ax, shrink=0.6)
    save(fig, "10_lead_lag")
    return {"table": {idx: {c: round(float(v), 3) for c, v in row.items()} for idx, row in table.iterrows()},
            "n": n, "sig_threshold_1d": float(1.96 / np.sqrt(n["다음 날"]))}


def main() -> int:
    """모든 그림과 요약 숫자를 만듭니다."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = build_daily_table(START, END)
    summary = {
        "period": {"start": d.index[0].strftime("%Y-%m-%d"), "end": d.index[-1].strftime("%Y-%m-%d")},
        "index": fig_index(d), "structure": fig_return_structure(d), "indices": fig_indices(), "stocks": fig_stocks(d),
        "investors": fig_investors(d), "short_foreign_valuation": fig_short_foreign_valuation(d),
        "snapshots": fig_snapshots(), "dart": fig_dart_valuation(), "lead_lag": fig_lead_lag(d),
    }
    (RES_DIR / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
