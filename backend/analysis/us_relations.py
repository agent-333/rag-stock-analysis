"""미국 시장 자료로 하는 가공·관계 분석 (정상성 ~ 주기별 동조).

KOSPI 쪽 분석(relations.py)과 같은 방법을 미국 계열 13개에 적용합니다. 계산 함수는 relations.py, gfevd.py, hmm.py,
wavelet.py 의 것을 그대로 불러 씁니다. 결과는 가공 데이터 폴더에 us_analysis_ 로 시작하는 파일로 저장해 두고,
다음부터는 저장한 파일을 읽습니다(원본 표가 더 새로우면 다시 계산합니다).

실행: python backend/analysis/us_relations.py
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

import config as cfg
import hmm
import relations as rel
import wavelet
from gfevd import connectedness, fit_var, gfevd

US_CSV = cfg.OUT_DIR / "nasdaq_daily_2016_2026.csv"
PREFIX = "us_analysis_"
SUMMARY = cfg.OUT_DIR / f"{PREFIX}summary.json"
MARKET = "NASDAQ"
# 이름 -> (변화 열, 수준 열, 수준을 로그로 볼지, 가공 방법 설명)
VARS: dict[str, tuple[str, str, bool, str]] = {
    "NASDAQ": ("ret", "close", True, "로그수익률"),
    "S&P 500": ("spx_ret", "spx_close", True, "로그수익률"),
    "러셀 2000": ("rut_ret", "rut_close", True, "로그수익률"),
    "반도체(SOX)": ("sox_ret", "sox_close", True, "로그수익률"),
    "다우": ("dji_ret", "dji_close", True, "로그수익률"),
    "VIX": ("vix_chg", "vix", False, "하루 로그 변화"),
    "10년 금리": ("dgs10_chg", "dgs10", False, "하루 변화(%p)"),
    "2년 금리": ("dgs2_chg", "dgs2", False, "하루 변화(%p)"),
    "Baa 스프레드": ("baa_chg", "baa10y", False, "하루 변화(%p)"),
    "달러 인덱스": ("dxy_ret", "dxy", True, "로그수익률"),
    "금": ("gold_ret", "gold", True, "로그수익률"),
    "구리": ("copper_ret", "copper", True, "로그수익률"),
    "WTI": ("wti_ret", "wti", True, "로그수익률"),
}
EQUITY = ["S&P 500", "러셀 2000", "반도체(SOX)", "다우"]
DCC_VARS = ["반도체(SOX)", "VIX", "10년 금리", "달러 인덱스"]  # NASDAQ 과의 동적 상관을 보는 변수
WAVELET_PAIRS = ["VIX", "10년 금리"]
WAVELET_SIMS = 100  # 다른 작업과 함께 돌아가도 가볍도록 KOSPI 분석(200회)의 절반만 씁니다
ROBUST_FROM = "2021-01-01"  # 그랜저 결과가 2020년 급변동 때문인지 확인하는 표본의 시작일
FILES = ["stationarity.csv", "corr_rolling.parquet", "dcc.parquet", "partial_edges.csv", "granger.csv", "conn_table.parquet",
         "conn_summary.parquet", "conn_pairs.parquet", "conn_rolling.parquet", "regime.parquet", "wavelet_bands.parquet"]


def path(name: str):
    """저장 파일 경로 (us_analysis_ 를 앞에 붙입니다)."""
    return cfg.OUT_DIR / f"{PREFIX}{name}"


def load_daily() -> pd.DataFrame:
    """미국 하루 단위 표를 읽습니다."""
    return pd.read_csv(US_CSV, parse_dates=["date"]).set_index("date")


def change_panel(d: pd.DataFrame) -> pd.DataFrame:
    """13개 계열의 하루 변화(수익률 또는 차분)를 한 표로 모읍니다. 열 이름은 한글 이름입니다."""
    return pd.DataFrame({name: d[col] for name, (col, *_) in VARS.items()})


def day(ts: pd.Timestamp) -> str:
    """날짜를 2026-01-02 처럼 적습니다."""
    return f"{ts:%Y-%m-%d}"


def run() -> dict:
    """모든 분석을 실행해 파일로 저장하고 요약 숫자를 돌려줍니다."""
    np.random.seed(cfg.SEED)
    d = load_daily()
    full = change_panel(d)
    x = full.dropna()
    n = len(x)
    s: dict = {"n_days": int(len(d)), "n": n, "first": day(d.index[0]), "last": day(d.index[-1]), "names": list(VARS),
               "dropped": {k: int(v) for k, v in full.isna().sum().items() if v}}

    # ---- 정상성 ----
    rows = []
    for name, (col, lev, use_log, how) in VARS.items():
        level = d[lev].where(d[lev] > 0) if use_log else d[lev]
        level = (np.log(level) if use_log else level).dropna()
        rows.append({**rel.adf_kpss(name, "수준", level), "how": "로그 수준" if use_log else "수준"})
        rows.append({**rel.adf_kpss(name, "변화", full[name].dropna()), "how": how})
    st = pd.DataFrame(rows)
    st.to_csv(path("stationarity.csv"), index=False, encoding="utf-8-sig")
    s["stationarity"] = {"n": len(VARS), "changes_stationary": int(st[(st.series == "변화") & st.stationary].shape[0]),
                         "levels_stationary": int(st[(st.series == "수준") & st.stationary].shape[0]),
                         "levels_adf_reject": st[(st.series == "수준") & (st.adf_p < 0.05)].name.tolist()}

    # ---- A. 정적 상관 ----
    corr, order = rel.static_corr(x)
    pear = x.corr()
    eq = corr[corr.a.isin([MARKET, *EQUITY]) & corr.b.isin([MARKET, *EQUITY])]
    others = pear[MARKET].drop([MARKET, *EQUITY])
    calm = x[~((x.index >= "2020-02-01") & (x.index <= "2020-04-30"))]
    s["A"] = {"order": order, "equity_mean": float(eq.pearson.mean()),
              "equity_max": [eq.loc[eq.pearson.idxmax()].a, eq.loc[eq.pearson.idxmax()].b, float(eq.pearson.max())],
              "equity_min": [eq.loc[eq.pearson.idxmin()].a, eq.loc[eq.pearson.idxmin()].b, float(eq.pearson.min())],
              "nasdaq": {k: [float(pear.loc[MARKET, k]), float(x[MARKET].corr(x[k], method="spearman"))] for k in x.columns if k != MARKET},
              "nasdaq_calm": {k: float(calm[MARKET].corr(calm[k])) for k in x.columns if k != MARKET},
              "other_max": [others.abs().idxmax(), float(others[others.abs().idxmax()])],
              "other_min": [others.abs().idxmin(), float(others[others.abs().idxmin()])],
              "max_pair": float(corr.pearson.max())}

    # ---- B. 이동 상관 (NASDAQ 대비 60일) ----
    rc = x.drop(columns=MARKET).rolling(60).corr(x[MARKET])
    rc.reset_index(names="date").to_parquet(path("corr_rolling.parquet"), index=False)
    s["B"] = {}
    for k in rc.columns:
        c = rc[k].dropna()
        s["B"][k] = {"min": [day(c.idxmin()), float(c.min())], "max": [day(c.idxmax()), float(c.max())], "last": float(c.iloc[-1]),
                     "mean": float(c.mean()), "share_negative": float((c < 0).mean())}
    eqm = rc[EQUITY].mean(axis=1).dropna()
    s["B"]["equity_mean"] = {"min": [day(eqm.idxmin()), float(eqm.min())], "max": [day(eqm.idxmax()), float(eqm.max())],
                             "last": float(eqm.iloc[-1])}

    # ---- D. DCC-GARCH ----
    z = {}
    for name in [MARKET, *DCC_VARS]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(x[name] / x[name].std(), mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        z[name] = res.std_resid
    z = pd.DataFrame(z).dropna()
    a, b, r_all = rel.dcc_fit(z)
    dcc = pd.DataFrame({name: r_all[:, 0, i + 1] for i, name in enumerate(DCC_VARS)}, index=z.index)
    dcc.reset_index(names="date").to_parquet(path("dcc.parquet"), index=False)
    s["D"] = {"a": a, "b": b, "persistence": a + b,
              "vars": {k: {"last": float(dcc[k].iloc[-1]), "mean": float(dcc[k].mean()), "min": [day(dcc[k].idxmin()), float(dcc[k].min())],
                           "max": [day(dcc[k].idxmax()), float(dcc[k].max())], "share_negative": float((dcc[k] < 0).mean())}
                       for k in DCC_VARS}}

    # ---- C. 직접 연결 ----
    edges, alpha = rel.partial_network(x)
    edges.to_csv(path("partial_edges.csv"), index=False, encoding="utf-8-sig")
    strong = edges[edges.partial_corr.abs() >= 0.1]
    s["C"] = {"alpha": alpha, "n_edges": int(len(edges)), "n_possible": len(VARS) * (len(VARS) - 1) // 2, "n_strong": int(len(strong)),
              "top": edges.head(8)[["a", "b", "partial_corr", "corr"]].round(3).values.tolist()}

    # ---- E. VAR + 그랜저 ----
    lags = rel.var_lags(x)
    g_lag = lags["aic"] if lags["aic"] > 0 else 1
    gr = rel.granger(x, g_lag)
    gr["coef"] = [rel.lag_coef(x[r.effect].to_numpy(), x[r.cause].to_numpy()) for r in gr.itertuples()]
    late = rel.granger(x.loc[ROBUST_FROM:], g_lag).set_index(["cause", "effect"]).significant
    gr["significant_late"] = [bool(late.get((r.cause, r.effect), False)) for r in gr.itertuples()]
    gr.to_csv(path("granger.csv"), index=False, encoding="utf-8-sig")
    sig = gr[gr.significant]
    s["E"] = {"lag_aic": lags["aic"], "lag_bic": lags["bic"], "granger_lag": g_lag, "n_tests": int(len(gr)),
              "n_significant": int(len(sig)), "n_significant_late": int(sig.significant_late.sum()), "robust_from": ROBUST_FROM,
              "n_late": int(len(x.loc[ROBUST_FROM:])), "to_market": int((sig.effect == MARKET).sum()),
              "from_market": int((sig.cause == MARKET).sum()),
              "to_equity": int(sig.effect.isin([MARKET, *EQUITY]).sum()),
              "equity_to_other": int((sig.cause.isin([MARKET, *EQUITY]) & ~sig.effect.isin([MARKET, *EQUITY])).sum()),
              "out_degree": sig.cause.value_counts().head(5).to_dict(), "in_degree": sig.effect.value_counts().head(5).to_dict()}

    # ---- F. 연결성 ----
    c_lag = max(lags["bic"], 1)
    conn = rel.static_connectedness(x, c_lag)
    conn["table"].to_parquet(path("conn_table.parquet"))
    conn["summary"].to_parquet(path("conn_summary.parquet"), index=False)
    conn["pairs"].to_parquet(path("conn_pairs.parquet"), index=False)
    _, sigma = fit_var(x.to_numpy(), c_lag)
    no_lag = connectedness(gfevd(np.zeros((1, x.shape[1], x.shape[1])), sigma, cfg.GFEVD_H))["total"]
    roll = rel.rolling_connectedness(x)
    roll.to_parquet(path("conn_rolling.parquet"), index=False)
    t = roll.set_index("date")["total"]
    s["F"] = {"lag": c_lag, "H": cfg.GFEVD_H, "total": conn["total"], "total_no_lag": float(no_lag),
              "rolling": {"window": cfg.ROLL_CONN_WINDOW, "step": cfg.ROLL_CONN_STEP, "min": [day(t.idxmin()), float(t.min())],
                          "max": [day(t.idxmax()), float(t.max())], "last": float(t.iloc[-1]), "mean": float(t.mean())}}

    # ---- G. 국면 ----
    reg, info = rel.regime(x[MARKET])
    reg = reg.set_index("date")
    xg = x[[MARKET, "VIX"]] * 100
    h = hmm.fit(xg.to_numpy())
    reg["p_high_filtered_2v"] = pd.Series(h["filtered"], index=xg.index)
    reg["p_high_smoothed_2v"] = pd.Series(h["smoothed"], index=xg.index)
    reg.reset_index().to_parquet(path("regime.parquet"), index=False)
    sd = lambda k, i: float(np.sqrt(h["covs"][k][i, i]))  # noqa: E731
    cr = lambda k: float(h["covs"][k][0, 1] / np.sqrt(h["covs"][k][0, 0] * h["covs"][k][1, 1]))  # noqa: E731
    high1, high2 = reg.p_high_smoothed > 0.5, reg.p_high_smoothed_2v > 0.5
    vix_level = d["vix"].reindex(reg.index)
    s["G"] = {**info, "vix_high": float(vix_level[high1].mean()), "vix_low": float(vix_level[~high1].mean()),
              "two": {"sigma_low_daily_pct": sd(0, 0), "sigma_high_daily_pct": sd(1, 0), "vix_sd_low_pct": sd(0, 1), "vix_sd_high_pct": sd(1, 1),
                      "corr_low": cr(0), "corr_high": cr(1), "stay_low": float(h["trans"][0, 0]), "stay_high": float(h["trans"][1, 1]),
                      "share_high": float(high2.mean()), "same_state": float((high1 == high2).mean()),
                      "only_2v": float((high2 & ~high1).mean()), "only_1v": float((~high2 & high1).mean()), "n_iter": int(h["n_iter"])}}

    # ---- I. 웨이블릿 코히어런스 ----
    lo, hi = cfg.WAVELET_BANDS[0][0], cfg.WAVELET_BANDS[-1][1]
    thr = wavelet.noise_threshold(n, WAVELET_SIMS, cfg.SEED, min_period=lo, max_period=hi)
    bands, s["I"] = [], {"sims": WAVELET_SIMS, "pairs": {}}
    for k in WAVELET_PAIRS:
        series, wrows, _ = rel.wavelet_pair(x[MARKET].to_numpy(), x[k].to_numpy(), x.index, thr)
        series.insert(0, "pair", k)
        bands.append(series.reset_index(names="date"))
        s["I"]["pairs"][k] = wrows
    pd.concat(bands, ignore_index=True).to_parquet(path("wavelet_bands.parquet"), index=False)

    SUMMARY.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return s


def load_summary() -> dict:
    """저장한 요약을 읽습니다. 파일이 없거나 원본 표보다 오래됐으면 다시 계산합니다."""
    files = [SUMMARY, *[path(f) for f in FILES]]
    if all(f.exists() for f in files) and min(f.stat().st_mtime for f in files) >= US_CSV.stat().st_mtime:
        return json.loads(SUMMARY.read_text(encoding="utf-8"))
    return run()


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=1, default=float))
