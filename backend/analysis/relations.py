"""단계 4: 지수 사이의 관계 분석 (A 정적 상관 ~ H 공적분).

모든 분석은 로그수익률로 합니다. 수준(로그 가격)은 공적분 검정(H)에만 씁니다.
표본이 config.MIN_OBS 에 못 미치는 분석은 실행하지 않고 '표본 부족으로 생략'으로 남깁니다.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import GraphicalLassoCV
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

import config as cfg
import hmm
import wavelet
from gfevd import connectedness, fit_var, gfevd


def enough(key: str, n: int, summary: dict) -> bool:
    """표본이 최소 기준을 넘는지 확인하고, 모자라면 생략 사유를 기록합니다."""
    if n >= cfg.MIN_OBS[key]:
        return True
    summary["skipped"].append(f"{key}: 표본 부족으로 생략 (필요 {cfg.MIN_OBS[key]}일, 현재 {n}일)")
    return False


# ---------- 정상성 ----------
def stationarity(close: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """ADF(귀무: 단위근 있음)와 KPSS(귀무: 정상)를 수익률과 로그 가격에 각각 적용합니다."""
    rows = []
    for name in ret.columns:
        for kind, s in (("로그수익률", ret[name].dropna()), ("로그가격", np.log(close[name]).dropna())):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # p 값이 표의 범위를 벗어날 때 나오는 안내 등
                adf = adfuller(s, autolag="AIC")
                kp = kpss(s, regression="c", nlags="auto")
            rows.append({"name": name, "series": kind, "adf_stat": adf[0], "adf_p": adf[1], "kpss_stat": kp[0],
                         "kpss_p": kp[1], "stationary": bool(adf[1] < 0.05 and kp[1] > 0.05)})
    return pd.DataFrame(rows)


# ---------- A. 정적 상관 ----------
def static_corr(ret: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """피어슨·스피어만 상관과 계층 군집 순서를 돌려줍니다."""
    pear, spear = ret.corr(method="pearson"), ret.corr(method="spearman")
    dist = squareform((1 - pear).clip(lower=0).to_numpy(), checks=False)
    order = [ret.columns[i] for i in leaves_list(linkage(dist, method="average"))]
    rows = [{"a": a, "b": b, "pearson": pear.loc[a, b], "spearman": spear.loc[a, b]}
            for i, a in enumerate(ret.columns) for b in ret.columns[i + 1:]]
    return pd.DataFrame(rows), order


# ---------- B. 이동 상관 ----------
def rolling_corr(ret: pd.DataFrame) -> pd.DataFrame:
    """코스피 대비 각 지수의 20·60일 이동 상관 (긴 형식)."""
    others = [c for c in ret.columns if c != cfg.MARKET]
    parts = []
    for w in cfg.ROLL_CORR_WINDOWS:
        c = ret[others].rolling(w).corr(ret[cfg.MARKET])
        parts.append(c.stack(future_stack=True).rename(f"corr{w}"))
    out = pd.concat(parts, axis=1).reset_index()
    return out.rename(columns={out.columns[0]: "date", out.columns[1]: "name"})


# ---------- C. 직접 연결 네트워크 ----------
def partial_network(ret: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """GraphicalLassoCV 로 정밀행렬을 추정하고 편상관(다른 변수를 통제한 상관)을 엣지 목록으로 만듭니다."""
    x = ret.dropna()
    z = (x - x.mean()) / x.std()
    model = GraphicalLassoCV(cv=5).fit(z.to_numpy())
    prec = model.precision_
    d = np.sqrt(np.diag(prec))
    pcorr = -prec / np.outer(d, d)
    rows = [{"a": a, "b": b, "partial_corr": pcorr[i, j], "corr": x[a].corr(x[b])}
            for i, a in enumerate(x.columns) for j, b in enumerate(x.columns) if i < j and abs(pcorr[i, j]) > 1e-8]
    edges = pd.DataFrame(rows).sort_values("partial_corr", key=np.abs, ascending=False).reset_index(drop=True)
    return edges, float(model.alpha_)


# ---------- D. DCC-GARCH ----------
def garch_std_resid(ret: pd.DataFrame) -> pd.DataFrame:
    """지수별 GARCH(1,1) 표준화 잔차."""
    out = {}
    for name in ret.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(ret[name].dropna() * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        out[name] = res.std_resid
    return pd.DataFrame(out).dropna()


def dcc_filter(z: np.ndarray, a: float, b: float) -> tuple[np.ndarray, float]:
    """DCC(1,1) 로 날짜별 상관행렬 R_t 와 음의 로그우도(상관 부분)를 계산합니다."""
    t, n = z.shape
    qbar = z.T @ z / t
    q = qbar.copy()
    r_all = np.empty((t, n, n))
    nll = 0.0
    for i in range(t):
        d = np.sqrt(np.diag(q))
        r = q / np.outer(d, d)
        r_all[i] = r
        sign, logdet = np.linalg.slogdet(r)
        nll += logdet + z[i] @ np.linalg.solve(r, z[i]) - z[i] @ z[i]
        q = (1 - a - b) * qbar + a * np.outer(z[i], z[i]) + b * q
    return r_all, 0.5 * nll


def dcc_fit(z: pd.DataFrame) -> tuple[float, float, np.ndarray]:
    """DCC 모수 a, b 를 최대우도로 추정합니다 (a >= 0, b >= 0, a + b < 1)."""
    x = z.to_numpy()
    res = minimize(lambda p: dcc_filter(x, p[0], p[1])[1], x0=[0.02, 0.95], method="SLSQP",
                   bounds=[(1e-6, 0.5), (1e-6, 0.999)],
                   constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[0] - p[1]}])
    a, b = float(res.x[0]), float(res.x[1])
    return a, b, dcc_filter(x, a, b)[0]


# ---------- E. VAR + 그랜저 ----------
def var_lags(y: pd.DataFrame) -> dict:
    """VAR 시차를 AIC 와 BIC 로 고릅니다(최대 5)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = VAR(y.to_numpy()).select_order(cfg.VAR_MAXLAG)
    return {"aic": int(sel.aic), "bic": int(sel.bic)}


def granger(y: pd.DataFrame, lag: int) -> pd.DataFrame:
    """모든 순서쌍에 대해 2변수 그랜저 인과 검정을 하고 FDR(Benjamini-Hochberg)로 보정합니다."""
    rows = []
    for cause in y.columns:
        for effect in y.columns:
            if cause == effect:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = grangercausalitytests(y[[effect, cause]].to_numpy(), maxlag=[lag])
            f, p = res[lag][0]["ssr_ftest"][:2]
            rows.append({"cause": cause, "effect": effect, "lag": lag, "f": f, "p": p})
    out = pd.DataFrame(rows)
    reject, p_adj, *_ = multipletests(out["p"], alpha=cfg.FDR_ALPHA, method="fdr_bh")
    out["p_fdr"], out["significant"] = p_adj, reject
    return out.sort_values("p").reset_index(drop=True)


# ---------- F. 연결성 ----------
def static_connectedness(y: pd.DataFrame, lag: int) -> dict:
    """전체 기간의 Diebold-Yilmaz 연결성 표."""
    coefs, sigma = fit_var(y.to_numpy(), lag)
    theta = gfevd(coefs, sigma, cfg.GFEVD_H)
    c = connectedness(theta)
    names = list(y.columns)
    table = pd.DataFrame(theta * 100, index=names, columns=names)
    summary = pd.DataFrame({"name": names, "to": c["to"], "from": c["from"], "net": c["net"]})
    pair = pd.DataFrame(c["pairwise"], index=names, columns=names)
    pairs = [{"source": a, "target": b, "net": pair.loc[a, b]} for a in names for b in names if pair.loc[a, b] > 0]
    return {"total": float(c["total"]), "table": table, "summary": summary,
            "pairs": pd.DataFrame(pairs).sort_values("net", ascending=False).reset_index(drop=True)}


def rolling_connectedness(y: pd.DataFrame) -> pd.DataFrame:
    """이동 창(250일)으로 전체 연결성과 자산별 NET 을 시계열로 만듭니다. 각 값은 그날까지의 창만 씁니다."""
    x, names, w = y.to_numpy(), list(y.columns), cfg.ROLL_CONN_WINDOW
    rows = []
    for end in range(w, len(y) + 1, cfg.ROLL_CONN_STEP):
        coefs, sigma = fit_var(x[end - w:end], cfg.ROLL_CONN_LAG)
        c = connectedness(gfevd(coefs, sigma, cfg.GFEVD_H))
        rows.append({"date": y.index[end - 1], "total": c["total"], **{f"net_{n}": v for n, v in zip(names, c["net"])}})
    return pd.DataFrame(rows)


# ---------- G. 레짐 ----------
def regime(ret: pd.Series) -> tuple[pd.DataFrame, dict]:
    """코스피 수익률에 2국면 마르코프 전환 모형(분산 전환)을 맞춥니다."""
    r = ret.dropna() * 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = MarkovRegression(r.to_numpy(), k_regimes=2, trend="c", switching_variance=True).fit(disp=False)
    params = dict(zip(res.model.param_names, res.params))
    sig = [float(np.sqrt(params["sigma2[0]"])), float(np.sqrt(params["sigma2[1]"]))]
    high = int(np.argmax(sig))
    out = pd.DataFrame({"date": r.index, "p_high_filtered": res.filtered_marginal_probabilities[:, high],
                        "p_high_smoothed": res.smoothed_marginal_probabilities[:, high]})
    stay = [float(params["p[0->0]"]), 1 - float(params["p[1->0]"])]
    info = {"sigma_low_daily_pct": sig[1 - high], "sigma_high_daily_pct": sig[high],
            "mean_low_pct": float(params[f"const[{1 - high}]"]), "mean_high_pct": float(params[f"const[{high}]"]),
            "stay_low": stay[1 - high], "stay_high": stay[high],
            "share_high": float((out["p_high_smoothed"] > 0.5).mean())}
    return out, info


# ---------- H. 공적분 ----------
def cointegration(close: pd.DataFrame) -> pd.DataFrame:
    """지수 쌍의 로그 가격에 Johansen 검정(상수항, 차분 시차 1)을 적용합니다."""
    rows = []
    for a, b in cfg.COINT_PAIRS:
        res = coint_johansen(np.log(close[[a, b]].dropna()), det_order=0, k_ar_diff=1)
        rank = int((res.lr1 > res.cvt[:, 1]).sum()) if res.lr1[0] > res.cvt[0, 1] else 0
        rows.append({"a": a, "b": b, "trace_r0": res.lr1[0], "crit95_r0": res.cvt[0, 1], "trace_r1": res.lr1[1],
                     "crit95_r1": res.cvt[1, 1], "rank": rank, "cointegrated": rank == 1})
    return pd.DataFrame(rows)


# ---------- 채권지수와 VKOSPI 를 덧붙인 분석 ----------
def adf_kpss(name: str, kind: str, s: pd.Series) -> dict:
    """계열 하나의 ADF, KPSS 검정 결과."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(s, autolag="AIC")
        kp = kpss(s, regression="c", nlags="auto")
    return {"name": name, "series": kind, "adf_stat": adf[0], "adf_p": adf[1], "kpss_stat": kp[0], "kpss_p": kp[1],
            "stationary": bool(adf[1] < 0.05 and kp[1] > 0.05)}


def lag_coef(effect: np.ndarray, cause: np.ndarray) -> float:
    """effect_t = c + a·effect_(t-1) + b·cause_(t-1) 에서 b (표준편차 단위)."""
    e, c = (effect - effect.mean()) / effect.std(), (cause - cause.mean()) / cause.std()
    x = np.column_stack([np.ones(len(e) - 1), e[:-1], c[:-1]])
    return float(np.linalg.lstsq(x, e[1:], rcond=None)[0][2])


def granger_macro(x: pd.DataFrame, lag: int) -> pd.DataFrame:
    """채권·VKOSPI 변수와 주가지수 사이의 양방향 그랜저 검정 (FDR 보정)."""
    stocks = [cfg.MARKET, "코스닥", *cfg.SECTOR_NAMES]
    rows = []
    for mv in cfg.MACRO:
        for st in stocks:
            for cause, effect, direction in ((mv, st, "채권·VKOSPI → 주가"), (st, mv, "주가 → 채권·VKOSPI")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = grangercausalitytests(x[[effect, cause]].to_numpy(), maxlag=[lag])
                f, p = res[lag][0]["ssr_ftest"][:2]
                rows.append({"cause": cause, "effect": effect, "direction": direction, "macro": mv, "lag": lag, "f": f, "p": p,
                             "coef": lag_coef(x[effect].to_numpy(), x[cause].to_numpy())})
    out = pd.DataFrame(rows)
    reject, p_adj, *_ = multipletests(out["p"], alpha=cfg.FDR_ALPHA, method="fdr_bh")
    out["p_fdr"], out["significant"] = p_adj, reject
    return out.sort_values("p").reset_index(drop=True)


def wavelet_pair(a: np.ndarray, b: np.ndarray, dates: pd.DatetimeIndex, thr: np.ndarray) -> tuple[pd.DataFrame, list[dict], dict]:
    """두 계열의 웨이블릿 코히어런스를 주기 구간별로 요약합니다."""
    lo, hi = cfg.WAVELET_BANDS[0][0], cfg.WAVELET_BANDS[-1][1]
    res = wavelet.coherence(a, b, min_period=lo, max_period=hi)
    coh = np.where(res["valid"], res["coh"], np.nan)
    cosph = np.where(res["valid"], np.cos(res["phase"]), np.nan)
    series, rows = {}, []
    for p0, p1 in cfg.WAVELET_BANDS:
        sel = (res["period"] >= p0) & (res["period"] < p1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 끝부분은 값이 없어 평균이 비어 있음
            series[f"{p0}~{p1}일"] = np.nanmean(coh[sel], axis=0)
        c, ph = coh[sel], cosph[sel]
        above = c > thr[sel][:, None]
        rows.append({"band": f"{p0}~{p1}일", "mean_coh": float(np.nanmean(c)), "noise95": float(thr[sel].mean()),
                     "share_above": float(np.nansum(above) / np.isfinite(c).sum()),
                     "cos_phase": float(np.nansum(ph * c) / np.nansum(c)),  # +1 같은 방향, −1 반대 방향
                     "valid_share": float(np.isfinite(c).mean())})
    full = {"period": res["period"], "coh": coh, "phase": np.where(res["valid"], res["phase"], np.nan)}
    return pd.DataFrame(series, index=dates), rows, full


def macro_relations(ret: pd.DataFrame, s: dict) -> None:
    """채권지수와 VKOSPI 를 넣어 A, B, D, E, F, G, I 를 계산하고 요약을 s["M"] 에 넣습니다."""
    out = cfg.OUT_DIR
    level = pd.read_parquet(out / "macro_daily.parquet")
    mret = pd.read_parquet(out / "macro_ret_wide.parquet")
    x = pd.concat([ret, mret], axis=1).dropna()
    kospi, n = x[cfg.MARKET], len(x)
    m: dict = {"n": n, "first": f"{x.index[0]:%Y-%m-%d}", "last": f"{x.index[-1]:%Y-%m-%d}", "dropped_days": int(len(ret) - n)}

    # 정상성
    st = [adf_kpss("VKOSPI", "수준", level["VKOSPI"].dropna()), adf_kpss(cfg.VKOSPI_CHG, "하루 변화", x[cfg.VKOSPI_CHG])]
    for key in cfg.BONDS:
        st += [adf_kpss(key, "로그 총수익지수", np.log(level[key].dropna())), adf_kpss(key, "하루 수익률", x[key])]
    st = pd.DataFrame(st)
    st.to_csv(out / "analysis_stationarity_macro.csv", index=False, encoding="utf-8-sig")
    m["stationarity"] = {f"{r['name']} ({r['series']})": {"adf_p": float(r["adf_p"]), "kpss_p": float(r["kpss_p"]),
                                                          "stationary": bool(r["stationary"])} for r in st.to_dict("records")}

    # A. 정적 상관
    pear, spear = x.corr(), x.corr(method="spearman")
    cm = pd.concat([pear.loc[list(ret.columns) + cfg.MACRO, cfg.MACRO].add_prefix("pearson|"),
                    spear.loc[list(ret.columns) + cfg.MACRO, cfg.MACRO].add_prefix("spearman|")], axis=1)
    cm.reset_index(names="name").to_csv(out / "analysis_corr_macro.csv", index=False, encoding="utf-8-sig")
    sec_v = pear.loc[cfg.SECTOR_NAMES, cfg.VKOSPI_CHG]
    m["A"] = {"kospi": {k: [float(pear.loc[cfg.MARKET, k]), float(spear.loc[cfg.MARKET, k])] for k in cfg.MACRO},
              "kosdaq": {k: float(pear.loc["코스닥", k]) for k in cfg.MACRO},
              "bond_bond": float(pear.loc[list(cfg.BONDS)[0], list(cfg.BONDS)[1]]),
              "vkospi_bond": float(pear.loc[cfg.VKOSPI_CHG, cfg.BOND_MAIN]),
              "sector_vkospi_min": [sec_v.idxmin(), float(sec_v.min())], "sector_vkospi_max": [sec_v.idxmax(), float(sec_v.max())],
              "daily_sd_pct": {k: float(x[k].std() * 100) for k in [cfg.MARKET, *cfg.MACRO]}}

    # B. 이동 상관 (코스피 대비)
    parts = []
    for w in cfg.ROLL_CORR_WINDOWS:
        c = x[cfg.MACRO].rolling(w).corr(kospi)
        parts.append(c.stack(future_stack=True).rename(f"corr{w}"))
    rc = pd.concat(parts, axis=1).reset_index()
    rc = rc.rename(columns={rc.columns[0]: "date", rc.columns[1]: "name"})
    rc.to_parquet(out / "analysis_corr_rolling_macro.parquet", index=False)
    m["B"] = {}
    for k in cfg.MACRO:
        c60 = rc[rc.name == k].set_index("date")["corr60"].dropna()
        m["B"][k] = {"min": [f"{c60.idxmin():%Y-%m-%d}", float(c60.min())], "max": [f"{c60.idxmax():%Y-%m-%d}", float(c60.max())],
                     "last": float(c60.iloc[-1]), "mean": float(c60.mean()), "share_negative": float((c60 < 0).mean())}

    # D. DCC-GARCH (코스피, VKOSPI 변화, 채권)
    cols = [cfg.MARKET, *cfg.MACRO]
    z = {}
    for name in cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(x[name] / x[name].std(), mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        z[name] = res.std_resid
    z = pd.DataFrame(z).dropna()
    a, b, r_all = dcc_fit(z)
    dcc = pd.DataFrame({name: r_all[:, 0, i + 1] for i, name in enumerate(cfg.MACRO)}, index=z.index)
    dcc.reset_index(names="date").to_parquet(out / "analysis_dcc_macro.parquet", index=False)
    m["D"] = {"a": a, "b": b, "persistence": a + b,
              "vars": {k: {"last": float(dcc[k].iloc[-1]), "mean": float(dcc[k].mean()),
                           "min": [f"{dcc[k].idxmin():%Y-%m-%d}", float(dcc[k].min())],
                           "max": [f"{dcc[k].idxmax():%Y-%m-%d}", float(dcc[k].max())],
                           "share_negative": float((dcc[k] < 0).mean())} for k in cfg.MACRO}}

    # E. 그랜저
    gr = granger_macro(x, 1)
    gr.to_csv(out / "analysis_granger_macro.csv", index=False, encoding="utf-8-sig")
    sig = gr[gr.significant]
    m["E"] = {"n_tests": int(len(gr)), "n_significant": int(len(sig)), "lag": 1,
              "by": {f"{mv}|{d}": int(((sig.macro == mv) & (sig.direction == d)).sum()) for mv in cfg.MACRO for d in gr.direction.unique()},
              "n_per_cell": int(len(gr) / (len(cfg.MACRO) * 2)),
              "top": sig.head(10)[["cause", "effect", "f", "p_fdr", "coef"]].round(4).values.tolist()}

    # F. 연결성 (기존 16개 + VKOSPI 변화 + 대표 채권)
    extra = [cfg.VKOSPI_CHG, cfg.BOND_MAIN]
    conn = static_connectedness(x[cfg.SYSTEM + extra], 1)
    conn["summary"].to_parquet(out / "analysis_connectedness_ext_summary.parquet", index=False)
    conn["table"].to_parquet(out / "analysis_connectedness_ext_table.parquet")
    sm, tb = conn["summary"].set_index("name"), conn["table"]
    base = static_connectedness(x[cfg.SYSTEM], 1)["total"]
    m["F"] = {"total": conn["total"], "total_base_same_sample": float(base),
              "vars": {k: {"to": float(sm.to[k]), "from": float(sm["from"][k]), "net": float(sm.net[k]), "own": float(tb.loc[k, k])} for k in extra},
              "vkospi_to_sector_mean": float(tb.loc[cfg.SECTOR_NAMES, cfg.VKOSPI_CHG].mean()),
              "vkospi_to_top": tb.loc[cfg.SYSTEM, cfg.VKOSPI_CHG].sort_values(ascending=False).head(3).round(2).to_dict()}

    # G. 2변수 국면 모형 (코스피 수익률, VKOSPI 변화)
    xg = x[[cfg.MARKET, cfg.VKOSPI_CHG]] * 100
    h = hmm.fit(xg.to_numpy())
    reg = pd.read_parquet(out / "analysis_regime.parquet").set_index("date")
    reg["p_high_filtered_2v"] = pd.Series(h["filtered"], index=xg.index)
    reg["p_high_smoothed_2v"] = pd.Series(h["smoothed"], index=xg.index)
    reg.reset_index().to_parquet(out / "analysis_regime.parquet", index=False)
    both = reg.dropna()
    sd = lambda k, i: float(np.sqrt(h["covs"][k][i, i]))  # noqa: E731
    cr = lambda k: float(h["covs"][k][0, 1] / np.sqrt(h["covs"][k][0, 0] * h["covs"][k][1, 1]))  # noqa: E731
    m["G"] = {"sigma_low_daily_pct": sd(0, 0), "sigma_high_daily_pct": sd(1, 0), "vk_sd_low_pct": sd(0, 1), "vk_sd_high_pct": sd(1, 1),
              "corr_low": cr(0), "corr_high": cr(1), "mean_low_pct": float(h["means"][0][0]), "mean_high_pct": float(h["means"][1][0]),
              "vk_mean_low_pct": float(h["means"][0][1]), "vk_mean_high_pct": float(h["means"][1][1]),
              "stay_low": float(h["trans"][0, 0]), "stay_high": float(h["trans"][1, 1]),
              "share_high": float((both.p_high_smoothed_2v > 0.5).mean()),
              "same_state": float(((both.p_high_smoothed_2v > 0.5) == (both.p_high_smoothed > 0.5)).mean()),
              "corr_filtered": float(both.p_high_filtered_2v.corr(both.p_high_filtered)),
              "only_2v": float(((both.p_high_smoothed_2v > 0.5) & (both.p_high_smoothed <= 0.5)).mean()),
              "only_1v": float(((both.p_high_smoothed_2v <= 0.5) & (both.p_high_smoothed > 0.5)).mean()), "n_iter": h["n_iter"]}

    # I. 웨이블릿 코히어런스 (코스피 vs 채권, 코스피 vs VKOSPI 변화)
    lo, hi = cfg.WAVELET_BANDS[0][0], cfg.WAVELET_BANDS[-1][1]
    thr = wavelet.noise_threshold(n, cfg.WAVELET_SIMS, cfg.SEED, min_period=lo, max_period=hi)
    bands, m["I"], store = [], {"sims": cfg.WAVELET_SIMS, "pairs": {}}, {"noise95": thr}
    for k in extra:
        series, rows, full = wavelet_pair(kospi.to_numpy(), x[k].to_numpy(), x.index, thr)
        series.insert(0, "pair", k)
        bands.append(series.reset_index(names="date"))
        m["I"]["pairs"][k] = rows
        store.update({"period": full["period"], f"coh|{k}": full["coh"], f"phase|{k}": full["phase"]})
    pd.concat(bands, ignore_index=True).to_parquet(out / "analysis_wavelet_bands.parquet", index=False)
    np.savez_compressed(out / "analysis_wavelet.npz", dates=np.array(x.index.strftime("%Y-%m-%d"), dtype=str), **store)
    s["M"] = m


def run() -> dict:
    """단계 4 전체를 실행하고, 결과 파일을 저장하고, 요약 숫자를 돌려줍니다."""
    np.random.seed(cfg.SEED)
    out = cfg.OUT_DIR
    close = pd.read_parquet(out / "index_close_wide.parquet")
    ret = pd.read_parquet(out / "index_ret_wide.parquet").dropna()
    n = len(ret)
    y = ret[cfg.SYSTEM]
    s: dict = {"n_returns": n, "system": cfg.SYSTEM, "skipped": []}

    st = stationarity(close, ret)
    st.to_csv(out / "analysis_stationarity.csv", index=False, encoding="utf-8-sig")
    s["stationarity"] = {"returns_stationary": int(st[(st.series == "로그수익률") & st.stationary].shape[0]),
                         "levels_stationary": int(st[(st.series == "로그가격") & st.stationary].shape[0]),
                         "n": int(ret.shape[1])}

    if enough("A", n, s):
        corr, order = static_corr(ret)
        corr.to_csv(out / "analysis_corr_static.csv", index=False, encoding="utf-8-sig")
        sec = corr[corr.a.isin(cfg.SECTOR_NAMES) & corr.b.isin(cfg.SECTOR_NAMES)]
        hi, lo = sec.loc[sec.pearson.idxmax()], sec.loc[sec.pearson.idxmin()]
        s["A"] = {"order": order, "sector_mean": float(sec.pearson.mean()),
                  "sector_max": [hi.a, hi.b, float(hi.pearson)], "sector_min": [lo.a, lo.b, float(lo.pearson)],
                  "near_one": corr[corr.pearson > 0.97][["a", "b", "pearson"]].round(4).values.tolist()}

    if enough("B", n, s):
        rc = rolling_corr(ret)
        rc.to_parquet(out / "analysis_corr_rolling.parquet", index=False)
        sec60 = rc[rc.name.isin(cfg.SECTOR_NAMES)].groupby("date")["corr60"].mean().dropna()
        s["B"] = {"mean60_min": [f"{sec60.idxmin():%Y-%m-%d}", float(sec60.min())],
                  "mean60_max": [f"{sec60.idxmax():%Y-%m-%d}", float(sec60.max())], "mean60_last": float(sec60.iloc[-1])}

    if enough("C", n, s):
        edges, alpha = partial_network(y)
        edges.to_csv(out / "analysis_partial_edges.csv", index=False, encoding="utf-8-sig")
        strong = edges[edges.partial_corr.abs() >= 0.1]
        s["C"] = {"alpha": alpha, "n_edges": int(len(edges)), "n_possible": len(cfg.SYSTEM) * (len(cfg.SYSTEM) - 1) // 2,
                  "n_strong": int(len(strong)), "top": edges.head(8)[["a", "b", "partial_corr"]].round(3).values.tolist()}

    if enough("D", n, s):
        z = garch_std_resid(ret[[cfg.MARKET] + cfg.SYSTEM])
        a, b, r_all = dcc_fit(z)
        dcc = pd.DataFrame({name: r_all[:, 0, i + 1] for i, name in enumerate(cfg.SYSTEM)}, index=z.index)
        dcc.reset_index(names="date").to_parquet(out / "analysis_dcc.parquet", index=False)
        s["D"] = {"a": a, "b": b, "persistence": a + b,
                  "last": dcc.iloc[-1].round(3).to_dict(), "min": dcc.min().round(3).to_dict()}

    lag = None
    if enough("E", n, s):
        lags = var_lags(y)
        lag = max(lags["bic"], 1)
        gr = granger(y, lags["aic"] if lags["aic"] > 0 else 1)
        gr.to_csv(out / "analysis_granger.csv", index=False, encoding="utf-8-sig")
        sig = gr[gr.significant]
        s["E"] = {"lag_aic": lags["aic"], "lag_bic": lags["bic"], "granger_lag": int(gr.lag.iloc[0]),
                  "n_tests": int(len(gr)), "n_significant": int(len(sig)),
                  "out_degree": sig.cause.value_counts().head(5).to_dict(),
                  "in_degree": sig.effect.value_counts().head(5).to_dict(),
                  "top": sig.head(8)[["cause", "effect", "f", "p_fdr"]].round(4).values.tolist()}

    if enough("F", n, s):
        conn = static_connectedness(y, lag or 1)
        conn["table"].to_parquet(out / "analysis_connectedness_table.parquet")
        conn["summary"].to_parquet(out / "analysis_connectedness_summary.parquet", index=False)
        conn["pairs"].to_parquet(out / "analysis_connectedness_pairs.parquet", index=False)
        net = conn["summary"].set_index("name")["net"].sort_values(ascending=False)
        s["F"] = {"lag": lag or 1, "H": cfg.GFEVD_H, "total": conn["total"], "net": net.round(4).to_dict(),
                  "top_pairs": conn["pairs"].head(8).round(2).values.tolist()}
        if enough("F_rolling", n, s):
            roll = rolling_connectedness(y)
            roll.to_parquet(out / "analysis_connectedness_rolling.parquet", index=False)
            t = roll.set_index("date")["total"]
            s["F"]["rolling"] = {"window": cfg.ROLL_CONN_WINDOW, "step": cfg.ROLL_CONN_STEP, "lag": cfg.ROLL_CONN_LAG,
                                 "min": [f"{t.idxmin():%Y-%m-%d}", float(t.min())],
                                 "max": [f"{t.idxmax():%Y-%m-%d}", float(t.max())], "last": float(t.iloc[-1]),
                                 "mean": float(t.mean())}

    if enough("G", n, s):
        reg, info = regime(ret[cfg.MARKET])
        reg.to_parquet(out / "analysis_regime.parquet", index=False)
        s["G"] = info

    if enough("H", n, s):
        co = cointegration(close)
        co.to_csv(out / "analysis_coint.csv", index=False, encoding="utf-8-sig")
        s["H"] = co.round(2).to_dict(orient="records")

    if enough("I", n, s):
        macro_relations(ret, s)

    (out / "analysis_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return s


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=1, default=float))
