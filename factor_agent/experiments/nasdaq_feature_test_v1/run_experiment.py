# -*- coding: utf-8 -*-
"""NASDAQ 비정형 피처 시험 v1: 진짜 피처 대 날짜를 섞은 가짜 피처.

실행 (어디서든):
    ..\\direction_exp_v1\\.venv\\Scripts\\python run_experiment.py
로컬 파일만 읽고, 이 스크립트 옆에 results.json 을 쓴다.

설계는 실행 전에 고정했다 (REPORT.md 0절). 하이퍼파라미터는 아래 한 벌뿐이다.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("US_DATA_DIR", HERE.parents[1] / "data" / "us"))  # 미국 원자료를 푼 폴더
OUTPUTS = Path(os.environ.get("FACTOR_OUTPUTS_DIR", HERE.parents[1] / "outputs"))
MKT = ROOT / "yfinance" / "data" / "market"
FRED = ROOT / "fred" / "data"
UNS = OUTPUTS / "nasdaq_full_3y_v11"

N_PERM = 30          # 가짜 피처 반복 횟수 (요구: 20회 이상)
N_BOOT = 2000
SEED = 20261224
QS = (0.05, 0.50, 0.95)
MIN_TRAIN = {"3y": 250, "2026": 100}   # 첫 예측 전 최소 학습 일수
LGB = dict(n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=20,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
           random_state=SEED, n_jobs=1, verbose=-1)


# ----------------------------------------------------------------- loading
def load_mkt(name):
    d = json.load(open(MKT / f"{name}.json", encoding="utf-8"))
    df = pd.DataFrame(d["rows"])
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


def load_fred(name):
    d = json.load(open(FRED / f"{name}.json", encoding="utf-8"))
    df = pd.DataFrame(d["observations"])[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def asof_strict(dates, df, col="value"):
    """각 날짜보다 '엄격히 이전' 날짜의 최신 값."""
    left = pd.DataFrame({"date": pd.to_datetime(dates)})
    m = pd.merge_asof(left, df[["date", col]], on="date", allow_exact_matches=False)
    return m[col].to_numpy()


def market_features(ix, vix, dgs):
    """시장 변수. 행 t 의 모든 값은 t-1 종가까지의 정보로만 만든다."""
    d = ix["date"]
    c, o, h, l = ix["close"], ix["open"], ix["high"], ix["low"]
    r = c.pct_change() * 100.0
    M = pd.DataFrame({"date": d})
    for lag in (1, 2, 3, 5):
        M[f"m_ret_l{lag}"] = r.shift(lag)
    M["m_sum5"] = r.rolling(5).sum().shift(1)
    M["m_sum20"] = r.rolling(20).sum().shift(1)
    M["m_vol5"] = r.rolling(5).std().shift(1)
    M["m_vol20"] = r.rolling(20).std().shift(1)
    M["m_volratio"] = M["m_vol5"] / M["m_vol20"]
    M["m_abs_l1"] = r.abs().shift(1)
    M["m_abs20"] = r.abs().rolling(20).mean().shift(1)
    M["m_range_l1"] = ((h - l) / c * 100).shift(1)
    M["m_gap_l1"] = ((o / c.shift(1) - 1) * 100).shift(1)
    M["m_ma20"] = ((c / c.rolling(20).mean() - 1) * 100).shift(1)
    M["m_ma60"] = ((c / c.rolling(60).mean() - 1) * 100).shift(1)
    v0 = asof_strict(d, vix)                                   # 직전 VIX 종가
    vv = vix.copy(); vv["c1"] = vv["value"].diff(); vv["c5"] = vv["value"].diff(5)
    M["m_vix_l1"] = v0
    M["m_vix_chg1"] = asof_strict(d, vv, "c1")
    M["m_vix_chg5"] = asof_strict(d, vv, "c5")
    gg = dgs.copy(); gg["c1"] = gg["value"].diff()
    M["m_dgs10_chg1"] = asof_strict(d, gg, "c1")
    M["m_dow"] = d.dt.dayofweek.astype(float)
    T = pd.DataFrame({"date": d, "ret": r})
    # 기준선 재료 (전부 t-1 까지)
    T["base_abs20"] = r.abs().rolling(20).mean().shift(1)
    for q in QS:
        T[f"base_q{int(q*100):02d}"] = r.rolling(250).quantile(q).shift(1)
    # 7번 항목용: t 부터 5일간 실현 흔들림 (t..t+4 수익률 표준편차)
    T["fwd_vol5"] = r.rolling(5).std().shift(-4)
    return M, T


# ---------------------------------------------------------------- 시점 검증
def timing_checks(ix, vix, dgs, M, uns, h3, h26):
    out = {}
    ixd = set(ix["date"])
    for name, df in (("unstructured", uns), ("head_3y", h3), ("head_2026", h26)):
        dts = pd.to_datetime(df["date"])
        out[f"{name}_rows"] = int(len(df))
        out[f"{name}_dates_all_ixic_trading_days"] = bool(dts.isin(ixd).all())
        out[f"{name}_dates_unique_sorted"] = bool(dts.is_unique and dts.is_monotonic_increasing)
        cut = df["cutoff_ts"].astype(str)
        out[f"{name}_cutoff_same_date_0900"] = bool(
            ((cut.str[:10] == df["date"].astype(str)) & (cut.str[11:19] == "09:00:00")).all())
    # 잘라내기 검사: 원자료를 t-1 에서 끊고 다시 만들어도 행 t 의 시장 변수가 같은가
    rng = np.random.default_rng(SEED)
    samp = pd.to_datetime(h3["date"])
    picks = rng.choice(len(samp), 40, replace=False)
    mcols = [c for c in M.columns if c != "date"]
    maxdiff, n_ok = 0.0, 0
    for p in picks:
        t = samp.iloc[p]
        pos = int(ix.index[ix["date"] == t][0])
        cut_ix = ix.iloc[: pos + 1].copy()
        # t 행의 시가·고가·저가·종가를 망가뜨려도 값이 같아야 한다
        cut_ix.loc[cut_ix.index[-1], ["open", "high", "low", "close"]] = [1.0, 2.0, 0.5, 1.5]
        M2, _ = market_features(cut_ix, vix[vix["date"] < t], dgs[dgs["date"] < t])
        a = M.loc[M["date"] == t, mcols].to_numpy(float)[0]
        b = M2.loc[M2["date"] == t, mcols].to_numpy(float)[0]
        dd = np.nanmax(np.abs(a - b))
        maxdiff = max(maxdiff, float(dd))
        n_ok += int(dd < 1e-9 and (np.isnan(a) == np.isnan(b)).all())
    out["truncation_test_dates"] = int(len(picks))
    out["truncation_test_pass"] = int(n_ok)
    out["truncation_test_max_abs_diff"] = maxdiff
    # 목표는 close(t)/close(t-1)-1 : 직접 다시 계산
    c = ix.set_index("date")["close"]
    t = samp.iloc[100]
    out["target_recomputed_example"] = {
        "date": str(t.date()), "prev_trading_date": str(c.index[c.index.get_loc(t) - 1].date()),
        "ret_pct": float((c.loc[t] / c.iloc[c.index.get_loc(t) - 1] - 1) * 100)}
    return out


# ------------------------------------------------------------------ 모델
def _lin_pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def fit_predict(kind, Xtr, ytr, Xte):
    """한 시점에서 5개 예측: 오를 확률, 절댓값, 5·50·95% 분위수."""
    up = (ytr > 0).astype(int)
    ab = np.abs(ytr)
    if kind == "lgbm":
        if up.min() == up.max():
            p = float(up[0])
        else:
            p = LGBMClassifier(**LGB).fit(Xtr, up).predict_proba(Xte)[0, 1]
        a = LGBMRegressor(**LGB).fit(Xtr, ab).predict(Xte)[0]
        qs = [LGBMRegressor(objective="quantile", alpha=q, **LGB).fit(Xtr, ytr).predict(Xte)[0]
              for q in QS]
    else:
        if up.min() == up.max():
            p = float(up[0])
        else:
            p = _lin_pipe(LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, up).predict_proba(Xte)[0, 1]
        a = _lin_pipe(Ridge(alpha=1.0)).fit(Xtr, ab).predict(Xte)[0]
        qs = [_lin_pipe(QuantileRegressor(quantile=q, alpha=0.01, solver="highs")).fit(Xtr, ytr).predict(Xte)[0]
              for q in QS]
    qs = sorted(qs)   # 분위수 교차 방지
    return [p, a, *qs]


def walk_forward(kind, X, y, start):
    """하루씩 전진하는 확장 창. 행 i 예측에는 행 0..i-1 만 학습에 쓴다."""
    n = len(y)
    out = np.full((n, 5), np.nan)
    for i in range(start, n):
        tr = np.arange(0, i)
        assert tr.max() < i
        out[i] = fit_predict(kind, X[tr], y[tr], X[i:i + 1])
    return out[start:]


# ---------------------------------------------------------------- 평가
def pinball(y, q, a):
    e = y - q
    return np.maximum(a * e, (a - 1) * e)


def day_scores(pred, y):
    """날짜별 점수. 전부 '클수록 좋다'로 맞춘다 (손실은 부호를 뒤집는다)."""
    p, a, q5, q50, q95 = pred.T
    hit = ((p > 0.5).astype(int) == (y > 0).astype(int)).astype(float)
    ae = np.abs(np.abs(y) - a)
    pb = (pinball(y, q5, QS[0]) + pinball(y, q50, QS[1]) + pinball(y, q95, QS[2])) / 3
    cov = ((y >= q5) & (y <= q95)).astype(float)
    return {"dir": hit, "abs": -ae, "q": -pb, "cov": cov, "se": -(np.abs(y) - a) ** 2}


def boot_ci(diff, rng):
    idx = rng.integers(0, len(diff), (N_BOOT, len(diff)))
    m = diff[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def summarize(run, kind, y, base_pred, real_pred, fake_preds, bl, rng):
    """세 목표의 조건별 수치와 판정."""
    n = len(y)
    half = n // 2
    S_base, S_real = day_scores(base_pred, y), day_scores(real_pred, y)
    S_fake = [day_scores(fp, y) for fp in fake_preds]
    # 기준선
    bl_scores = {
        "dir": (y > 0).astype(float),                               # 늘 오른다
        "abs": -np.abs(np.abs(y) - bl["abs20"]),                    # 지난 20일 평균 절댓값
        "q": -(pinball(y, bl["q05"], QS[0]) + pinball(y, bl["q50"], QS[1]) + pinball(y, bl["q95"], QS[2])) / 3,
        "cov": ((y >= bl["q05"]) & (y <= bl["q95"])).astype(float),
        "se": -(np.abs(y) - bl["abs20"]) ** 2,
    }
    scale = {"dir": 100.0, "abs": -1.0, "q": -1.0}    # 표시 단위: 정확도 %, 손실은 양수(작을수록 좋다)
    res = {}
    for tg in ("dir", "abs", "q"):
        b, r = S_base[tg], S_real[tg]
        F = np.array([s[tg] for s in S_fake])          # (perm, day)
        fm = F.mean(axis=1)
        sc = scale[tg]
        fake95_better = float(np.quantile(fm, 0.95))   # '좋은 쪽' 95% 지점 (점수 기준)
        beats = bool(r.mean() > fake95_better)
        pval = float((1 + (fm >= r.mean()).sum()) / (1 + len(fm)))
        halves = []
        for sl in (slice(0, half), slice(half, n)):
            fh = F[:, sl].mean(axis=1)
            halves.append({
                "n": int(len(y[sl])),
                "baseline": float(bl_scores[tg][sl].mean() * sc),
                "market_only": float(b[sl].mean() * sc),
                "real": float(r[sl].mean() * sc),
                "fake_median": float(np.median(fh) * sc),
                "fake_best95": float(np.quantile(fh, 0.95) * sc),
                "real_better_than_fake_median": bool(r[sl].mean() > np.median(fh)),
                "real_better_than_market_only": bool(r[sl].mean() > b[sl].mean()),
            })
        both = halves[0]["real_better_than_fake_median"] and halves[1]["real_better_than_fake_median"]
        verdict = "확인됨" if (beats and both) else ("효과 있음(절반 불일치)" if beats else "확인 못 함")
        # 차이는 '진짜가 좋아진 양'을 +로 적는다 (정확도는 %p, 손실은 줄어든 양)
        k = 100.0 if tg == "dir" else 1.0
        res[tg] = {
            "n": n,
            "baseline": float(bl_scores[tg].mean() * sc),
            "market_only": float(b.mean() * sc),
            "real": float(r.mean() * sc),
            "fake_mean": float(fm.mean() * sc),
            "fake_median": float(np.median(fm) * sc),
            "fake_best95": float(fake95_better * sc),
            "fake_min": float(fm.min() * sc), "fake_max": float(fm.max() * sc),
            "fake_all": [float(v * sc) for v in fm],
            "real_beats_fake95": beats,
            "perm_p": pval,
            "gain_real_minus_market_only": float((r - b).mean() * k),
            "gain_real_minus_market_only_ci95": [v * k for v in boot_ci(r - b, rng)],
            "gain_real_minus_fake_mean": float((r - F.mean(axis=0)).mean() * k),
            "gain_real_minus_fake_mean_ci95": [v * k for v in boot_ci(r - F.mean(axis=0), rng)],
            "gain_real_minus_baseline": float((r - bl_scores[tg]).mean() * k),
            "gain_real_minus_baseline_ci95": [v * k for v in boot_ci(r - bl_scores[tg], rng)],
            "gain_market_only_minus_baseline": float((b - bl_scores[tg]).mean() * k),
            "real_beats_baseline": bool(r.mean() > bl_scores[tg].mean()),
            "real_beats_market_only": bool(r.mean() > b.mean()),
            "halves": halves,
            "verdict": verdict,
        }
    # 보조 수치
    up = (y > 0).astype(int)
    def auc(p):
        return float(roc_auc_score(up, p)) if up.min() != up.max() else None
    res["dir"]["auc"] = {"market_only": auc(base_pred[:, 0]), "real": auc(real_pred[:, 0]),
                         "fake_mean": float(np.mean([auc(fp[:, 0]) for fp in fake_preds]))}
    res["abs"]["rmse"] = {"baseline": float(np.sqrt(-bl_scores["se"].mean())),
                          "market_only": float(np.sqrt(-S_base["se"].mean())),
                          "real": float(np.sqrt(-S_real["se"].mean())),
                          "fake_mean": float(np.mean([np.sqrt(-s["se"].mean()) for s in S_fake]))}
    res["abs"]["spearman_pred_vs_actual"] = {
        "baseline": float(spearmanr(bl["abs20"], np.abs(y))[0]),
        "market_only": float(spearmanr(base_pred[:, 1], np.abs(y))[0]),
        "real": float(spearmanr(real_pred[:, 1], np.abs(y))[0])}
    res["q"]["coverage90"] = {"baseline": float(bl_scores["cov"].mean() * 100),
                              "market_only": float(S_base["cov"].mean() * 100),
                              "real": float(S_real["cov"].mean() * 100),
                              "fake_mean": float(np.mean([s["cov"].mean() for s in S_fake]) * 100)}
    return res


# -------------------------------------------------------- 7번: 위험·불확실성 점수
def risk_vs_size(df, rng):
    cols = ["llm_risk_outlook_mean", "llm_risk_outlook_max", "llm_risk_recap_mean",
            "llm_uncert_outlook_mean", "llm_uncert_outlook_max", "llm_uncert_recap_mean"]
    out = {}
    for c in cols:
        o = {}
        for tgt, lab in ((df["ret"].abs(), "abs_ret_same_day"), (df["fwd_vol5"], "fwd_vol5")):
            m = df[c].notna() & tgt.notna() & df["m_vix_l1"].notna()
            x, t, v, p20 = df.loc[m, c].to_numpy(), tgt[m].to_numpy(), df.loc[m, "m_vix_l1"].to_numpy(), df.loc[m, "m_abs20"].to_numpy()
            rho = float(spearmanr(x, t)[0])
            idx = rng.integers(0, len(x), (N_BOOT, len(x)))
            bs = np.array([spearmanr(x[i], t[i])[0] for i in idx])
            # 시장 전체가 이미 알던 부분(직전 VIX, 지난 20일 평균 절댓값)을 빼고 본 순위 상관
            def resid(a):
                ra = pd.Series(a).rank().to_numpy()
                Z = np.column_stack([np.ones(len(a)), pd.Series(v).rank(), pd.Series(p20).rank()])
                return ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
            rx, rt = resid(x), resid(t)
            pr = float(np.corrcoef(rx, rt)[0, 1])
            bp = np.array([np.corrcoef(rx[i], rt[i])[0, 1] for i in idx])
            o[lab] = {"n": int(m.sum()), "spearman": rho,
                      "ci95": [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))],
                      "partial_given_vix_abs20": pr,
                      "partial_ci95": [float(np.nanquantile(bp, .025)), float(np.nanquantile(bp, .975))]}
        out[c] = o
    m = df["m_vix_l1"].notna()
    out["_reference_vix_l1"] = {
        "abs_ret_same_day": float(spearmanr(df.loc[m, "m_vix_l1"], df.loc[m, "ret"].abs())[0]),
        "fwd_vol5": float(spearmanr(df.loc[m & df["fwd_vol5"].notna(), "m_vix_l1"],
                                    df.loc[m & df["fwd_vol5"].notna(), "fwd_vol5"])[0])}
    return out


# -------------------------------------------------------------------- main
def main():
    t0 = time.time()
    ix = load_mkt("_IXIC")
    vix, dgs = load_fred("VIXCLS"), load_fred("DGS10")
    M, T = market_features(ix, vix, dgs)
    uns = pd.read_csv(UNS / "daily_nasdaq_unstructured.csv", encoding="utf-8-sig")
    h3 = pd.read_csv(UNS / "daily_nasdaq_head_3y.csv", encoding="utf-8-sig")
    h26 = pd.read_csv(UNS / "daily_nasdaq_head_2026.csv", encoding="utf-8-sig")
    results = {"meta": {"run_date": "2026-12-24", "seed": SEED, "n_perm": N_PERM, "n_boot": N_BOOT,
                        "lgbm_params": {k: v for k, v in LGB.items()},
                        "linear": "LogisticRegression(C=1), Ridge(alpha=1), QuantileRegressor(alpha=0.01); median impute + standardize, fit on train only",
                        "min_train": MIN_TRAIN, "return_unit": "percent"}}
    results["timing_checks"] = timing_checks(ix, vix, dgs, M, uns, h3, h26)
    print("timing:", json.dumps(results["timing_checks"], ensure_ascii=False), flush=True)

    mcols = [c for c in M.columns if c != "date"]
    MT = M.merge(T, on="date")
    llm_head = [c for c in h26.columns if c.startswith("head_llm_") or c.startswith("head_tavily")]
    runs = {
        "3y_head10": (h3, [c for c in h3.columns if c.startswith("head_")], MIN_TRAIN["3y"]),
        "2026_head18": (h26, [c for c in h26.columns if c.startswith("head_")], MIN_TRAIN["2026"]),
        "2026_llm_only8": (h26, llm_head, MIN_TRAIN["2026"]),
    }
    rng = np.random.default_rng(SEED)
    for rname, (hdf, ucols, start) in runs.items():
        df = hdf.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.merge(MT, on="date", how="left", validate="one_to_one")
        assert df["ret"].notna().all() and len(df) == len(hdf)
        y = df["ret"].to_numpy(float)
        Xm = df[mcols].to_numpy(float)
        Xu = df[ucols].to_numpy(float)
        n = len(df)
        perms = [np.random.default_rng(SEED + 1000 + k).permutation(n) for k in range(N_PERM)]
        ye = y[start:]
        bl = {"abs20": df["base_abs20"].to_numpy()[start:], "q05": df["base_q05"].to_numpy()[start:],
              "q50": df["base_q50"].to_numpy()[start:], "q95": df["base_q95"].to_numpy()[start:]}
        results[rname] = {
            "features_unstructured": ucols, "features_market": mcols,
            "sample": [str(df["date"].iloc[0].date()), str(df["date"].iloc[-1].date())], "n_rows": n,
            "eval": [str(df["date"].iloc[start].date()), str(df["date"].iloc[-1].date())], "n_eval": int(n - start),
            "eval_half_split_date": str(df["date"].iloc[start + (n - start) // 2].date()),
            "up_share_eval_pct": float((ye > 0).mean() * 100),
            "mean_abs_ret_eval": float(np.abs(ye).mean()),
            "unstructured_nan_share": {c: float(df[c].isna().mean()) for c in ucols},
        }
        for kind in ("lgbm", "linear"):
            tasks = [("base", Xm), ("real", np.hstack([Xm, Xu]))]
            tasks += [(f"fake{k}", np.hstack([Xm, Xu[p]])) for k, p in enumerate(perms)]
            preds = Parallel(n_jobs=-1)(delayed(walk_forward)(kind, X, y, start) for _, X in tasks)
            results[rname][kind] = summarize(rname, kind, ye, preds[0], preds[1], preds[2:], bl, rng)
            for tg in ("dir", "abs", "q"):
                r = results[rname][kind][tg]
                print(f"{rname:16s} {kind:6s} {tg:3s} base={r['baseline']:.3f} mkt={r['market_only']:.3f} "
                      f"real={r['real']:.3f} fake_med={r['fake_median']:.3f} fake95={r['fake_best95']:.3f} "
                      f"p={r['perm_p']:.3f} -> {r['verdict']}  [{time.time()-t0:.0f}s]", flush=True)

    # 7번
    u = uns.copy(); u["date"] = pd.to_datetime(u["date"])
    u = u[u["date"] >= "2026-01-01"].merge(MT, on="date", how="left")
    results["risk_uncert_vs_size_2026"] = risk_vs_size(u, rng)
    for c, o in results["risk_uncert_vs_size_2026"].items():
        print(c, json.dumps(o, ensure_ascii=False), flush=True)

    results["meta"]["seconds"] = round(time.time() - t0, 1)
    json.dump(results, open(HERE / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", results["meta"]["seconds"], "s")


if __name__ == "__main__":
    sys.exit(main())
