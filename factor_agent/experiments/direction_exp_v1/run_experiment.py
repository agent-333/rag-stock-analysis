# -*- coding: utf-8 -*-
"""KOSPI direction experiment v1 (pre-registered design: see REPORT.md section 0).

Run (one command, from anywhere):
    .venv\\Scripts\\python run_experiment.py
Reads local files only. Writes results.json next to this script.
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
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("US_DATA_DIR", HERE.parents[1] / "data" / "us"))  # 미국 원자료를 푼 폴더
OUTPUTS = Path(os.environ.get("FACTOR_OUTPUTS_DIR", HERE.parents[1] / "outputs"))
MKT = ROOT / "yfinance" / "data" / "market"
FRED = ROOT / "fred" / "data"
OUT = OUTPUTS
N_PERM = 30
N_BOOT = 2000
SEED = 20261223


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
    return df.dropna().sort_values("date").reset_index(drop=True)


def load_rows(path):
    df = pd.DataFrame(json.load(open(path, encoding="utf-8"))["rows"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def asof_strict(kdates, df, col):
    """Latest value of df[col] whose date is STRICTLY earlier than each KOSPI date."""
    left = pd.DataFrame({"date": kdates})
    m = pd.merge_asof(left, df[["date", col]], on="date", allow_exact_matches=False)
    return m[col].to_numpy()


# ---------------------------------------------------------------- features
def build():
    k = load_mkt("_KS11")
    kd = k["date"]
    c, o, h, l = k["close"], k["open"], k["high"], k["low"]
    r = c.pct_change()
    T = pd.DataFrame({"date": kd})
    T["c2c"] = r
    T["o2c"] = c / o - 1
    T["r5"] = c.shift(-4) / c.shift(1) - 1  # close(t-1) -> close(t+4)

    # P: KOSPI own history, everything through t-1 (shift(1))
    P = pd.DataFrame(index=k.index)
    for lag in (1, 2, 3, 5):
        P[f"k_ret_l{lag}"] = r.shift(lag)
    P["k_sum5"] = r.rolling(5).sum().shift(1)
    P["k_sum20"] = r.rolling(20).sum().shift(1)
    P["k_vol5"] = r.rolling(5).std().shift(1)
    P["k_vol20"] = r.rolling(20).std().shift(1)
    P["k_volratio"] = P["k_vol5"] / P["k_vol20"]
    P["k_gap_l1"] = (o / c.shift(1) - 1).shift(1)
    P["k_o2c_l1"] = (c / o - 1).shift(1)
    P["k_range_l1"] = ((h - l) / c).shift(1)
    P["k_ma20"] = (c / c.rolling(20).mean() - 1).shift(1)
    P["k_ma60"] = (c / c.rolling(60).mean() - 1).shift(1)
    P["dow"] = kd.dt.dayofweek.astype(float)

    # G: foreign values with date strictly earlier than t.
    # g_ov_* = change between two consecutive KOSPI pre-opens (the new overnight info)
    G = pd.DataFrame(index=k.index)
    us = {"spx": "_GSPC", "ixic": "_IXIC", "sox": "_SOX", "rut": "_RUT", "ewy": "EWY",
          "es": "ES_F", "nq": "NQ_F", "dxy": "DX-Y.NYB", "gold": "GC_F", "copper": "HG_F",
          "n225": "_N225", "twii": "_TWII"}
    for nm, f in us.items():
        lvl = pd.Series(asof_strict(kd, load_mkt(f), "close"))
        G[f"g_ov_{nm}"] = lvl.pct_change()
        if nm in ("spx", "sox", "ewy"):
            G[f"g_r5_{nm}"] = lvl.pct_change(5)
    for nm, f, kind in (("vix", "VIXCLS", "lvl"), ("dgs10", "DGS10", "diff"), ("dgs2", "DGS2", "diff"),
                        ("wti", "DCOILWTICO", "ret"), ("krw", "DEXKOUS", "ret"), ("baa", "BAA10Y", "diff")):
        lvl = pd.Series(asof_strict(kd, load_fred(f), "value"))
        if kind == "lvl":
            G[f"g_{nm}_lvl"] = lvl
            G[f"g_{nm}_chg"] = lvl.diff()
        elif kind == "diff":
            G[f"g_{nm}_chg"] = lvl.diff()
        else:
            G[f"g_{nm}_ret"] = lvl.pct_change()

    # G_lag: what was known at the PREVIOUS pre-open (team framing: predict from close t-1)
    GL = G.shift(1).add_suffix("_lag")

    # MN: morning notes, row date t = known before 09:00 KST on t
    mn = load_rows(OUT / "full_2026_v11" / "daily_kospi_head.json").drop(columns=["cutoff_ts"])
    MN = pd.DataFrame({"date": kd}).merge(mn, on="date", how="left").drop(columns=["date"])
    # FIN: row date t valid from pre-open t (filings applied from next KRX day)
    fin = load_rows(OUT / "fin_fs_3y_v1" / "daily_kospi_fin_head.json").drop(columns=["asof", "fin_ok"])
    FIN = pd.DataFrame({"date": kd}).merge(fin, on="date", how="left").drop(columns=["date"])
    # NQH: US row date d known 09:00 ET on d (= 23:00 KST) -> use latest row with date < t
    nq = load_rows(OUT / "nasdaq_full_3y_v11" / "daily_nasdaq_head_3y.json").drop(columns=["cutoff_ts"])
    NQH = pd.DataFrame({cn: asof_strict(kd, nq, cn) for cn in nq.columns if cn != "date"})
    NQH = NQH.add_prefix("nq_")
    return k, T, {"P": P, "G": G, "GL": GL, "MN": MN, "FIN": FIN, "NQH": NQH}


# ------------------------------------------------------------------ models
def make_model(kind, sample):
    if kind == "lgbm":
        mcs = {"L": 50, "M": 30, "S": 15}[sample]
        return LGBMClassifier(n_estimators=50 if sample == "S" else 100, learning_rate=0.03,
                              num_leaves=4, max_depth=2, min_child_samples=mcs,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                              reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=500))


def walk_forward(X, y, i_start, kind, sample, step, purge):
    """Expanding window. Predict rows i_start.. in blocks of `step`;
    each block's model sees only rows < block_start - purge."""
    n = len(y)
    p = np.full(n, np.nan)
    for b in range(i_start, n, step):
        tr = slice(0, b - purge)
        ytr = y[tr]
        if ytr.min() == ytr.max():
            p[b:b + step] = float(ytr[0])
            continue
        m = make_model(kind, sample)
        m.fit(X[tr], ytr)
        p[b:b + step] = m.predict_proba(X[b:b + step])[:, 1]
    return p


# ----------------------------------------------------------------- metrics
def block_boot_ci(d, block, rng):
    n = len(d)
    if n < 5:
        return [None, None]
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(N_BOOT, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n  # circular blocks
    means = d[idx.reshape(N_BOOT, -1)[:, :n]].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def period_stats(p, y, prev, mask, block, rng, extra=None):
    yy, pp, pv = y[mask], p[mask], prev[mask]
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    pred = (pp > 0.5).astype(int)
    maj = int(yy.mean() >= 0.5)
    ok = (pred == yy).astype(float)
    okm = (yy == maj).astype(float)
    out = {"n": n, "pos_rate": float(yy.mean()), "acc": float(ok.mean()), "majority_acc": float(okm.mean()),
           "prev_acc": float((pv == yy).mean()), "diff_vs_majority": float(ok.mean() - okm.mean()),
           "ci95_diff_vs_majority": block_boot_ci(ok - okm, block, rng),
           "auc": float(roc_auc_score(yy, pp)) if 0 < yy.mean() < 1 else None}
    if extra is not None:
        out["rule_us_sign_acc"] = float((extra[mask] == yy).mean())
    return out


def abstain(p, y, vmask, tmask):
    """Pick coverage on validation (grid 20/30/40/50%), apply the threshold once to test."""
    conf = np.abs(p - 0.5)
    best = None
    for q in (0.5, 0.4, 0.3, 0.2):  # ties -> larger coverage
        tau = np.quantile(conf[vmask], 1 - q)
        m = vmask & (conf >= tau)
        if m.sum() == 0:
            continue
        acc = ((p[m] > 0.5).astype(int) == y[m]).mean()
        if best is None or acc > best[0] + 1e-12:
            best = (acc, q, tau)
    _, q, tau = best
    return q, tau, vmask & (conf >= tau), tmask & (conf >= tau)


def verdict(v, t):
    def beats(s):
        return s["n"] > 0 and s["acc"] > s["majority_acc"] and s["acc"] > s["prev_acc"] and s["acc"] > s["perm_p95"]
    if not (beats(v) and beats(t)):
        return "버릴 것"
    ci_ok = all(s["ci95_diff_vs_majority"][0] is not None and s["ci95_diff_vs_majority"][0] > 0 for s in (v, t))
    return "확인됨" if ci_ok else "조건부"


# ------------------------------------------------------------- one combination
def run_combo(job):
    (sample, target, fs_name, kind, X, y, prev, extra, dates, i_val, i_test, step, purge, block, do_abst) = job
    rng = np.random.default_rng(SEED)
    n = len(y)
    idx = np.arange(n)
    vmask = (idx >= i_val) & (idx < i_test)
    tmask = idx >= i_test
    p = walk_forward(X, y, i_val, kind, sample, step, purge)

    perm = {"val": [], "test": [], "a_val": [], "a_test": []}
    prng = np.random.default_rng(SEED + 1)
    for _ in range(N_PERM):
        Xp = X[prng.permutation(n)]  # shuffle feature dates, keep y order
        pp = walk_forward(Xp, y, i_val, kind, sample, step, purge)
        perm["val"].append(((pp[vmask] > 0.5).astype(int) == y[vmask]).mean())
        perm["test"].append(((pp[tmask] > 0.5).astype(int) == y[tmask]).mean())
        if do_abst:
            _, _, av, at = abstain(pp, y, vmask, tmask)
            perm["a_val"].append(((pp[av] > 0.5).astype(int) == y[av]).mean() if av.sum() else np.nan)
            perm["a_test"].append(((pp[at] > 0.5).astype(int) == y[at]).mean() if at.sum() else np.nan)

    def pm(key):
        a = np.array(perm[key], float)
        a = a[~np.isnan(a)]
        return {"perm_mean": float(a.mean()), "perm_p95": float(np.percentile(a, 95))}

    base = {"sample": sample, "features": fs_name, "model": kind, "n_features": int(X.shape[1]),
            "n_train_initial": int(i_val - purge),
            "val_period": [str(dates[i_val].date()), str(dates[i_test - 1].date())],
            "test_period": [str(dates[i_test].date()), str(dates[-1].date())]}
    res = []
    v = period_stats(p, y, prev, vmask, block, rng, extra); v.update(pm("val"))
    t = period_stats(p, y, prev, tmask, block, rng, extra); t.update(pm("test"))
    # descriptive only (not part of the pre-registered verdict): accuracy by calendar year
    yrs = np.array([d.year for d in dates])
    by_year = {}
    for yr in sorted(set(yrs[vmask | tmask])):
        m = (vmask | tmask) & (yrs == yr)
        yy = y[m]
        by_year[str(yr)] = {"n": int(m.sum()), "acc": float(((p[m] > 0.5).astype(int) == yy).mean()),
                            "majority_acc": float(max(yy.mean(), 1 - yy.mean())),
                            **({"rule_us_sign_acc": float((extra[m] == yy).mean())} if extra is not None else {})}
    res.append({**base, "target": target, "val": v, "test": t, "verdict": verdict(v, t), "by_year": by_year})
    if do_abst:
        q, tau, av, at = abstain(p, y, vmask, tmask)
        v2 = period_stats(p, y, prev, av, block, rng); v2.update(pm("a_val"))
        t2 = period_stats(p, y, prev, at, block, rng); t2.update(pm("a_test"))
        v2["coverage"] = float(av.sum() / vmask.sum()); t2["coverage"] = float(at.sum() / tmask.sum())
        res.append({**base, "target": "T4(" + target + ")", "abstain_target_coverage": q,
                    "abstain_threshold": float(tau), "val": v2, "test": t2,
                    "verdict": verdict(v2, t2) if t2["n"] > 0 else "버릴 것",
                    "note": "val accuracy is optimistic: coverage was chosen on val"})
    return res


# -------------------------------------------------------------------- main
def main():
    t0 = time.time()
    k, T, F = build()
    dates = T["date"]
    c2c, o2c, r5 = T["c2c"].to_numpy(), T["o2c"].to_numpy(), T["r5"].to_numpy()
    up = (c2c > 0).astype(int)
    prev_up = np.roll(up, 1)
    prev_o2c = np.roll((o2c > 0).astype(int), 1)
    prev5 = (pd.Series(k["close"]).shift(1) / pd.Series(k["close"]).shift(6) - 1 > 0).astype(int).to_numpy()
    us_sign = (F["G"]["g_ov_spx"].to_numpy() > 0).astype(int)

    samples = {
        "L": dict(start="2016-07-01", end="2026-12-09", val="2023-01-01", test="2025-01-01", step=63,
                  fsets={"P": ["P"], "P+G": ["P", "G"]}, targets=["T1", "T2a", "T2b", "T3", "T5"],
                  abst=["T1", "T2a", "T2b"]),
        "M": dict(start="2023-12-11", end="2026-12-01", frac=(0.6, 0.8), step=10,
                  fsets={"P+G": ["P", "G"], "P+G+FIN": ["P", "G", "FIN"], "P+G+NQH": ["P", "G", "NQH"]},
                  targets=["T2a", "T5"], abst=[]),
        "S": dict(start="2026-01-02", end="2026-12-09", frac=(0.5, 0.75), step=5,
                  fsets={"P+G": ["P", "G"], "MN": ["MN"], "P+G+MN": ["P", "G", "MN"]},
                  targets=["T2a", "T2b", "T3", "T5"], abst=["T2a", "T2b"]),
    }
    jobs, meta = [], {}
    for sname, cfg in samples.items():
        sel = np.where((dates >= cfg["start"]) & (dates <= cfg["end"]))[0]
        d = dates.iloc[sel].reset_index(drop=True)
        if "frac" in cfg:
            i_val, i_test = int(len(sel) * cfg["frac"][0]), int(len(sel) * cfg["frac"][1])
        else:
            i_val, i_test = int((d < cfg["val"]).sum()), int((d < cfg["test"]).sum())
        # T3 threshold: median |c2c| over the initial training window only, then frozen
        thr = float(np.median(np.abs(c2c[sel[:i_val]])))
        big = (np.abs(c2c) > thr).astype(int)
        meta[sname] = {"n_days": int(len(sel)), "start": str(d.iloc[0].date()), "end": str(d.iloc[-1].date()),
                       "train_end": str(d.iloc[i_val - 1].date()), "val_start": str(d.iloc[i_val].date()),
                       "test_start": str(d.iloc[i_test].date()), "n_train": i_val, "n_val": i_test - i_val,
                       "n_test": int(len(sel) - i_test), "t3_threshold_abs_ret": thr, "refit_every_days": cfg["step"]}
        for tg in cfg["targets"]:
            y, prev, extra, purge, block = {
                "T1": (up, prev_up, None, 0, 10), "T2a": (up, prev_up, us_sign, 0, 10),
                "T2b": ((o2c > 0).astype(int), prev_o2c, us_sign, 0, 10),
                "T3": (big, np.roll(big, 1), None, 0, 10),
                "T5": ((r5 > 0).astype(int), prev5, None, 4, 20)}[tg]
            s = sel[~np.isnan(r5[sel])] if tg == "T5" else sel  # last 4 days have no 5-day answer
            for fname, parts in cfg["fsets"].items():
                # T1 = team framing: info at close t-1 -> swap G for its one-day-lagged copy
                parts2 = ["GL" if (tg == "T1" and q == "G") else q for q in parts]
                X = pd.concat([F[q] for q in parts2], axis=1).to_numpy(float)[s]
                for kind in ("lgbm", "logit"):
                    jobs.append((sname, tg, fname, kind, X, y[s], prev[s], None if extra is None else extra[s],
                                 list(dates.iloc[s]), min(i_val, len(s) - 1), min(i_test, len(s) - 1),
                                 cfg["step"], purge, block, tg in cfg["abst"]))
    print(f"{len(jobs)} fitted combinations, running...", flush=True)
    out = Parallel(n_jobs=-1, verbose=5)(delayed(run_combo)(j) for j in jobs)
    results = [r for rs in out for r in rs]
    payload = {"design": "see REPORT.md section 0 (pre-registered)", "n_perm": N_PERM, "n_boot": N_BOOT,
               "n_combinations_total": len(results), "n_fitted_combinations": len(jobs),
               "samples": meta, "results": results, "runtime_sec": round(time.time() - t0, 1),
               "class_balance_by_year_up_c2c": {str(yr): float(g.mean()) for yr, g in
                                                pd.Series(up[1:], index=dates[1:].dt.year).groupby(level=0)}}
    json.dump(payload, open(HERE / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("combos:", len(results), "runtime:", payload["runtime_sec"])
    rows = []
    for r in results:
        rows.append((r["sample"], r["target"], r["features"], r["model"], r["val"]["n"], r["test"]["n"],
                     *(round(r[p_][m], 3) if r[p_].get(m) is not None else None for p_ in ("val", "test")
                       for m in ("acc", "majority_acc", "prev_acc", "perm_p95")),
                     r["test"].get("ci95_diff_vs_majority"), r["verdict"]))
    df = pd.DataFrame(rows, columns=["s", "target", "feat", "model", "nv", "nt", "v_acc", "v_maj", "v_prev", "v_p95",
                                     "t_acc", "t_maj", "t_prev", "t_p95", "t_ci", "verdict"])
    pd.set_option("display.width", 250, "display.max_rows", 200)
    sys.stdout.reconfigure(encoding="utf-8")
    print(df.to_string())


if __name__ == "__main__":
    main()
