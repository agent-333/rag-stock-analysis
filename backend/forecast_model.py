"""KOSPI 예측 모델: 2026년 1~6월로 학습하고 7~11월을 예측합니다.

두 단계로 나눠 실행합니다. 시험 구간(7~11월)의 정답은 2단계에서만 읽습니다.
  1) python forecast_model.py validate   상반기 안에서 시간 순서대로 검증 → 모델 확정(model_spec.json)
  2) python forecast_model.py test       확정된 모델로 7~11월 예측 → 실제값과 비교

학습 기간을 늘려 같은 절차를 반복할 수 있습니다 (결과는 results_10y 폴더에 따로 저장).
  python forecast_model.py validate --train-start 20160101 --first-origin 20190102 --refit-every 21 --tag 10y
  python forecast_model.py test --train-start 20160101 --tag 10y

예측 대상은 지수 값이 아니라 '앞으로 h거래일 동안의 로그수익률 합'입니다.
예측 = 평균 모델(방향·크기) + 분포 모델(80% 범위) 의 조합으로 만듭니다.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market_features import FEATURES, add_features, build_daily_table

warnings.filterwarnings("ignore")

TRAIN_START, TRAIN_END = "20260101", "20260630"
TEST_START, TEST_END = "20260701", "20261130"
HORIZONS = [1, 5, 20]           # 검증할 예측 기간(거래일)
MIN_TRAIN = 60                  # 검증을 시작하기 전 최소 학습 일수
Q_LO, Q_HI = 0.10, 0.90         # 80% 범위
N_SIM = 4000
RES_DIR = Path(__file__).resolve().parent.parent / "docs" / "forecast" / "results"
X_COLS = list(FEATURES)
MEAN_MODELS = ["zero", "drift", "shrunk", "ar1", "ridge", "lgbm"]
DIST_MODELS = ["const", "ewma", "garch", "boot", "fhs"]
LONG_MEAN_MODELS = ["zero", "drift", "shrunk", "ar1"]   # 20일보다 긴 기간에도 쓸 수 있는 평균 모델
LABELS = {
    "zero": "추세 없음(랜덤워크)", "drift": "상반기 평균 추세", "shrunk": "축소한 추세", "ar1": "AR(1)",
    "ridge": "Ridge 회귀", "lgbm": "LightGBM", "const": "고정 변동성", "ewma": "EWMA 변동성",
    "garch": "GARCH(1,1)", "boot": "블록 부트스트랩", "fhs": "GARCH+부트스트랩",
}


# ---------------------------------------------------------------- 분포(변동성) 모델
def garch_filter(r: np.ndarray, omega: float, alpha: float, beta: float, init: float) -> np.ndarray:
    """GARCH(1,1) 식으로 날마다의 분산을 계산합니다. 길이는 len(r)+1 (마지막 값이 내일의 분산)."""
    s2 = np.empty(len(r) + 1)
    s2[0] = init
    for i, x in enumerate(r):
        s2[i + 1] = omega + alpha * x * x + beta * s2[i]
    return s2


class DistModels:
    """평균을 뺀 '충격'의 분포를 다섯 가지 방법으로 추정합니다."""

    def fit(self, r: np.ndarray) -> "DistModels":
        """학습 구간 수익률 r 로 모수를 정합니다."""
        self.sigma = float(np.std(r, ddof=1))
        self.pool = r - r.mean()
        self.init = float(np.var(r[:20], ddof=1))
        try:
            res = arch_model(r * 100, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
            omega, alpha, beta = res.params["omega"] / 1e4, res.params["alpha[1]"], res.params["beta[1]"]
            if alpha + beta >= 0.999:  # 지속성이 1 이상이면 장기 분산이 정의되지 않으므로 살짝 줄입니다.
                scale = 0.999 / (alpha + beta)
                alpha, beta = alpha * scale, beta * scale
            self.garch = (float(omega), float(alpha), float(beta))
        except Exception:  # 추정 실패 시 EWMA 와 같은 꼴로 대체
            self.garch = (0.0, 0.06, 0.939)
        s2 = garch_filter(r, *self.garch, self.init)
        z = r / np.sqrt(s2[:-1])
        self.z = z - z.mean()  # 평균을 빼 두어야 상승 추세가 '충격'에 섞여 들어가지 않습니다.
        return self

    def predict(self, hist: np.ndarray, h: int, seed: int = 7) -> dict[str, tuple[float, float, float]]:
        """오늘까지의 수익률 hist 로 h일 누적 충격의 (10%, 50%, 90%) 분위수를 돌려줍니다."""
        zq = stats.norm.ppf([Q_LO, 0.5, Q_HI])
        out = {"const": tuple(self.sigma * np.sqrt(h) * zq)}
        ew = self.init
        for x in hist:
            ew = 0.94 * ew + 0.06 * x * x
        out["ewma"] = tuple(np.sqrt(ew * h) * zq)
        omega, alpha, beta = self.garch
        s2_next = garch_filter(hist, omega, alpha, beta, self.init)[-1]
        pers = alpha + beta
        long_run = omega / (1 - pers)
        k = np.arange(h)
        out["garch"] = tuple(np.sqrt(np.sum(long_run + pers ** k * (s2_next - long_run))) * zq)
        rng = np.random.default_rng(seed)
        block = 5
        n_blocks = -(-h // block)
        starts = rng.integers(0, len(self.pool) - block + 1, size=(N_SIM, n_blocks))
        paths = self.pool[(starts[:, :, None] + np.arange(block)).reshape(N_SIM, -1)[:, :h]]
        out["boot"] = tuple(np.quantile(paths.sum(axis=1), [Q_LO, 0.5, Q_HI]))
        s2 = np.full(N_SIM, s2_next)
        total = np.zeros(N_SIM)
        for _ in range(h):
            eps = np.sqrt(s2) * rng.choice(self.z, size=N_SIM)
            total += eps
            s2 = omega + alpha * eps * eps + beta * s2
        out["fhs"] = tuple(np.quantile(total, [Q_LO, 0.5, Q_HI]))
        return out


# ---------------------------------------------------------------- 평균 모델
class MeanModels:
    """h일 누적 수익률의 기댓값을 여섯 가지 방법으로 추정합니다."""

    def fit(self, train: pd.DataFrame, horizons: list[int]) -> "MeanModels":
        """학습 구간 표(train)로 모수를 정합니다. 변수 모델은 기간(h)마다 따로 학습합니다."""
        r = train["ret"].to_numpy()
        self.mu = float(r.mean())
        t_stat = self.mu / (r.std(ddof=1) / np.sqrt(len(r)))
        self.mu_shrunk = self.mu * max(0.0, 1 - 1 / t_stat ** 2) if t_stat != 0 else 0.0
        self.phi = float(np.polyfit(r[:-1], r[1:], 1)[0])
        self.ml: dict[tuple[str, int], object] = {}
        for h in horizons:
            y = train["ret"].rolling(h).sum().shift(-h)
            ok = train[X_COLS].notna().all(axis=1) & y.notna()
            x_train, y_train = train.loc[ok, X_COLS], y[ok]
            if len(y_train) < 30:
                continue
            ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 9), cv=TimeSeriesSplit(4)))
            self.ml[("ridge", h)] = ridge.fit(x_train, y_train)
            for name, kw in (("lgbm", {}), ("lgbm_lo", {"objective": "quantile", "alpha": Q_LO}),
                             ("lgbm_hi", {"objective": "quantile", "alpha": Q_HI})):
                model = LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                                      random_state=0, verbose=-1, **kw)
                self.ml[(name, h)] = model.fit(x_train, y_train)
        return self

    def predict(self, hist: pd.DataFrame, h: int) -> dict[str, float]:
        """오늘까지의 표 hist 로 h일 누적 수익률 기댓값을 돌려줍니다. 계산할 수 없으면 NaN."""
        last = float(hist["ret"].iloc[-1])
        k = np.arange(1, h + 1)
        out = {"zero": 0.0, "drift": self.mu * h, "shrunk": self.mu_shrunk * h,
               "ar1": float(np.sum(self.mu + self.phi ** k * (last - self.mu)))}
        x = hist[X_COLS].iloc[[-1]]
        for name in ("ridge", "lgbm", "lgbm_lo", "lgbm_hi"):
            model = self.ml.get((name, h))
            out[name] = float(model.predict(x)[0]) if model is not None and x.notna().all(axis=1).iloc[0] else np.nan
        return out


# ---------------------------------------------------------------- 예측 기록과 평가
def make_records(d: pd.DataFrame, origins: list[int], horizons: list[int], refit: bool,
                 frozen: tuple[MeanModels, DistModels] | None = None, refit_every: int = 1) -> pd.DataFrame:
    """예측 시점(origins)마다 모든 평균·분포 모델의 예측과 실제값을 한 줄씩 기록합니다.

    refit=True 면 시점마다 그때까지의 자료로 다시 학습합니다(상반기 검증).
    refit=False 면 frozen(상반기로 학습해 고정한 모델)에 새 자료만 넣습니다(7~11월).
    refit_every 는 다시 학습하는 간격(거래일)입니다. 그 사이에는 직전에 학습한 모델에 새 자료만 넣습니다.
    """
    r_all = d["ret"].to_numpy()
    rows = []
    for i, t in enumerate(origins):
        hist = d.iloc[: t + 1]
        if refit and i % refit_every == 0:
            # 변수 모델 학습에는 '정답이 이미 다 나온' 표본만 쓰이도록 MeanModels.fit 이 뒤쪽을 잘라 냅니다.
            mean_m, dist_m = MeanModels().fit(hist, horizons), DistModels().fit(hist["ret"].to_numpy())
        elif not refit:
            mean_m, dist_m = frozen
        for h in horizons:
            if t + h >= len(d):
                continue
            row = {"date": d.index[t], "target_date": d.index[t + h], "h": h, "close": d["close"].iloc[t],
                   "actual": float(r_all[t + 1: t + h + 1].sum())}
            row.update({f"m_{k}": v for k, v in mean_m.predict(hist, h).items()})
            for name, (lo, mid, hi) in dist_m.predict(hist["ret"].to_numpy(), h).items():
                row.update({f"lo_{name}": lo, f"mid_{name}": mid, f"hi_{name}": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    """분위수 예측의 손실(작을수록 좋음)."""
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def dm_pvalue(e_base: np.ndarray, e_model: np.ndarray, h: int) -> float:
    """Diebold-Mariano 검정: 모델의 제곱오차가 기준보다 작다는 가설의 한쪽 p값(작을수록 모델이 낫다)."""
    diff = e_base ** 2 - e_model ** 2
    n = len(diff)
    if n < 10 or np.allclose(diff, 0):
        return float("nan")
    centered = diff - diff.mean()
    var = centered @ centered / n
    for lag in range(1, h):  # 겹치는 예측 기간 때문에 생기는 자기상관 보정(Newey-West)
        var += 2 * (1 - lag / h) * (centered[lag:] @ centered[:-lag]) / n
    if var <= 0:
        return float("nan")
    return float(1 - stats.norm.cdf(diff.mean() / np.sqrt(var / n)))


def evaluate(rec: pd.DataFrame) -> pd.DataFrame:
    """(기간, 평균 모델, 분포 모델) 조합별 성능표를 만듭니다."""
    out = []
    for h, g in rec.groupby("h"):
        y = g["actual"].to_numpy()
        for m in MEAN_MODELS:
            mean = g[f"m_{m}"].to_numpy()
            if np.isnan(mean).all():
                continue
            ok = ~np.isnan(mean)
            err, err0 = y[ok] - mean[ok], y[ok]
            base = {"h": h, "mean": m, "n": int(ok.sum()), "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))), "skill": float(1 - np.mean(err ** 2) / np.mean(err0 ** 2)),
                    "dm_p": dm_pvalue(err0, err, h) if m != "zero" else float("nan"),
                    "dir_acc": float(np.mean(np.sign(mean[ok]) == np.sign(y[ok]))) if m != "zero" else float("nan"),
                    "up_ratio": float(np.mean(y[ok] > 0))}
            dists = DIST_MODELS + (["native"] if m == "lgbm" else [])
            for dist in dists:
                if dist == "native":
                    lo, hi = g["m_lgbm_lo"].to_numpy()[ok], g["m_lgbm_hi"].to_numpy()[ok]
                    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
                else:
                    lo, hi = mean[ok] + g[f"lo_{dist}"].to_numpy()[ok], mean[ok] + g[f"hi_{dist}"].to_numpy()[ok]
                out.append({**base, "dist": dist, "coverage": float(np.mean((y[ok] >= lo) & (y[ok] <= hi))),
                            "width": float(np.mean(hi - lo)),
                            "pinball": (pinball(y[ok], lo, Q_LO) + pinball(y[ok], hi, Q_HI)) / 2})
    return pd.DataFrame(out)


def choose_spec(perf: pd.DataFrame) -> dict:
    """미리 정한 규칙으로 모델을 고릅니다 (7~11월 자료를 보기 전에 확정).

    평균 모델: 추세 없음(zero)을 기본으로 하고, 다른 모델은 5일·20일 두 기간 모두에서
              제곱오차가 더 작고 DM 검정 p<0.10 일 때만 채택합니다. 여럿이면 20일 오차가 가장 작은 것.
    분포 모델: 채택된 평균 모델과 조합했을 때 80% 범위 적중률이 0.80 에 가장 가까운 것
              (세 기간의 |적중률-0.80| 평균). 차이가 0.02 이내면 pinball 손실이 작은 쪽.
    """
    one = perf[perf["dist"] == "const"].set_index(["mean", "h"])
    passed = []
    for m in LONG_MEAN_MODELS[1:]:
        ok = all(one.loc[(m, h), "skill"] > 0 and one.loc[(m, h), "dm_p"] < 0.10 for h in (5, 20))
        if ok:
            passed.append((one.loc[(m, 20), "rmse"], m))
    mean = min(passed)[1] if passed else "zero"
    sub = perf[(perf["mean"] == mean) & perf["dist"].isin(DIST_MODELS)]
    score = sub.assign(gap=(sub["coverage"] - 0.80).abs()).groupby("dist").agg(gap=("gap", "mean"), pinball=("pinball", "mean"))
    best_gap = score["gap"].min()
    dist = score[score["gap"] <= best_gap + 0.02]["pinball"].idxmin()
    return {"mean": mean, "dist": dist, "mean_candidates_passed": [m for _, m in passed],
            "dist_scores": score.round(4).reset_index().to_dict("records"),
            "rule": "평균: zero 기본, 5·20일 모두 skill>0 이고 DM p<0.10 인 모델만 채택 / 분포: 적중률이 0.80 에 가장 가까운 것"}


def results_dir(tag: str) -> Path:
    """결과 폴더. tag 가 있으면 results_{tag} 를 씁니다."""
    return RES_DIR.with_name(f"results_{tag}") if tag else RES_DIR


def stage_validate(train_start: str = TRAIN_START, first_origin: str = "", refit_every: int = 1, tag: str = "") -> None:
    """학습 구간 안에서 시간 순서대로 검증하고 모델을 확정합니다."""
    RES_DIR = results_dir(tag)
    d = add_features(build_daily_table(train_start, TRAIN_END)).iloc[1:]  # 첫날은 수익률이 없음
    first = int((d.index < pd.Timestamp(first_origin)).sum()) if first_origin else 0
    origins = list(range(max(MIN_TRAIN - 1, first), len(d) - 1))
    rec = make_records(d, origins, HORIZONS, refit=True, refit_every=refit_every)
    perf = evaluate(rec)
    spec = choose_spec(perf)
    by_year = pd.concat([evaluate(g).assign(year=y) for y, g in rec.groupby(rec["date"].dt.year)], ignore_index=True)
    spec["refit_every"] = refit_every
    spec.update({"train_start": d.index[0].strftime("%Y-%m-%d"), "train_end": d.index[-1].strftime("%Y-%m-%d"),
                 "n_train": int(len(d)), "first_origin": d.index[origins[0]].strftime("%Y-%m-%d")})
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rec.to_csv(RES_DIR / "validation_records.csv", index=False, encoding="utf-8-sig")
    perf.to_csv(RES_DIR / "validation_performance.csv", index=False, encoding="utf-8-sig")
    by_year.to_csv(RES_DIR / "validation_performance_by_year.csv", index=False, encoding="utf-8-sig")
    (RES_DIR / "model_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(perf[perf["dist"].isin(["const", "native"])].round(4).to_string(index=False))
    print(perf[perf["mean"] == spec["mean"]].round(4).to_string(index=False))
    print(json.dumps(spec, ensure_ascii=False, indent=1))


def stage_test(train_start: str = TRAIN_START, tag: str = "") -> None:
    """확정된 모델로 7~11월을 예측하고 실제값과 비교합니다."""
    RES_DIR = results_dir(tag)
    spec = json.loads((RES_DIR / "model_spec.json").read_text(encoding="utf-8"))
    d = add_features(build_daily_table(train_start, TEST_END)).iloc[1:]
    n_train = int((d.index <= pd.Timestamp(TRAIN_END)).sum())
    train = d.iloc[:n_train]
    mean_m, dist_m = MeanModels().fit(train, HORIZONS), DistModels().fit(train["ret"].to_numpy())
    params = {"mu_daily": mean_m.mu, "mu_shrunk_daily": mean_m.mu_shrunk, "phi": mean_m.phi, "sigma_daily": dist_m.sigma,
              "garch_omega": dist_m.garch[0], "garch_alpha": dist_m.garch[1], "garch_beta": dist_m.garch[2]}

    # (A) 6월 30일 고정 예측: 그날까지의 정보만으로 이후 모든 거래일을 예측
    origin = n_train - 1
    close0 = float(d["close"].iloc[origin])
    hist_r = train["ret"].to_numpy()
    fixed = []
    for h in range(1, len(d) - origin):
        means = mean_m.predict(train, h)
        dists = dist_m.predict(hist_r, h)
        row = {"date": d.index[origin + h], "h": h, "actual": float(d["close"].iloc[origin + h])}
        for m in LONG_MEAN_MODELS:
            for dist in DIST_MODELS:
                lo, mid, hi = dists[dist]
                row[f"{m}_{dist}_lo"] = close0 * np.exp(means[m] + lo)
                row[f"{m}_{dist}_mid"] = close0 * np.exp(means[m] + mid)
                row[f"{m}_{dist}_hi"] = close0 * np.exp(means[m] + hi)
        fixed.append(row)
    fixed = pd.DataFrame(fixed)
    fixed.to_csv(RES_DIR / "fixed_origin_forecast.csv", index=False, encoding="utf-8-sig")

    key = f"{spec['mean']}_{spec['dist']}"
    month_end = fixed.groupby(fixed["date"].dt.strftime("%Y-%m")).tail(1)
    fixed_summary = {"origin": d.index[origin].strftime("%Y-%m-%d"), "origin_close": close0, "model": key, "months": [], "by_model": {}}
    for _, row in month_end.iterrows():
        fixed_summary["months"].append({
            "month": row["date"].strftime("%Y-%m"), "date": row["date"].strftime("%Y-%m-%d"), "h": int(row["h"]),
            "pred": round(row[f"{key}_mid"], 1), "lo": round(row[f"{key}_lo"], 1), "hi": round(row[f"{key}_hi"], 1),
            "actual": round(row["actual"], 1), "error_pct": round((row[f"{key}_mid"] / row["actual"] - 1) * 100, 1),
            "inside": bool(row[f"{key}_lo"] <= row["actual"] <= row[f"{key}_hi"])})
    for m in LONG_MEAN_MODELS:
        for dist in DIST_MODELS:
            k = f"{m}_{dist}"
            ape = (fixed[f"{k}_mid"] / fixed["actual"] - 1).abs()
            fixed_summary["by_model"][k] = {
                "mape_all_days_pct": round(float(ape.mean() * 100), 2),
                "mape_month_end_pct": round(float(ape[month_end.index].mean() * 100), 2),
                "coverage_all_days": round(float(((fixed["actual"] >= fixed[f"{k}_lo"]) & (fixed["actual"] <= fixed[f"{k}_hi"])).mean()), 3),
                "final_pred": round(float(fixed[f"{k}_mid"].iloc[-1]), 1), "final_lo": round(float(fixed[f"{k}_lo"].iloc[-1]), 1),
                "final_hi": round(float(fixed[f"{k}_hi"].iloc[-1]), 1)}

    # (B) 매일 갱신 예측: 모수는 상반기로 고정, 입력만 그날까지의 자료로 갱신
    origins = list(range(origin, len(d) - 1))
    rec = make_records(d, origins, HORIZONS, refit=False, frozen=(mean_m, dist_m))
    perf = evaluate(rec)
    rec.to_csv(RES_DIR / "test_rolling_records.csv", index=False, encoding="utf-8-sig")
    perf.to_csv(RES_DIR / "test_rolling_performance.csv", index=False, encoding="utf-8-sig")

    test = d.iloc[n_train:]
    r_test = test["ret"]
    summary = {
        "spec": spec, "params": params, "fixed": fixed_summary,
        "test_period": {"start": test.index[0].strftime("%Y-%m-%d"), "end": test.index[-1].strftime("%Y-%m-%d"), "n_days": int(len(test))},
        "test_actual": {"first_close": float(test["close"].iloc[0]), "last_close": float(test["close"].iloc[-1]),
                        "max_close": float(test["close"].max()), "min_close": float(test["close"].min()),
                        "return_pct": float((test["close"].iloc[-1] / close0 - 1) * 100),
                        "mean_daily_pct": float(r_test.mean() * 100), "std_daily_pct": float(r_test.std() * 100),
                        "up_day_ratio": float((r_test > 0).mean()),
                        "month_end": {k.strftime("%Y-%m"): round(float(v), 1) for k, v in test["close"].resample("ME").last().items()}},
        "features_available_in_test": bool(test[X_COLS].notna().all(axis=1).mean() > 0.9),
    }
    (RES_DIR / "test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(perf[perf["dist"].isin(["const", "native"])].round(4).to_string(index=False))
    print(perf[perf["mean"] == spec["mean"]].round(4).to_string(index=False))


def main() -> int:
    """단계 이름(validate 또는 test)을 받아 실행합니다."""
    parser = argparse.ArgumentParser(description="KOSPI 예측 모델 검증·시험")
    parser.add_argument("stage", choices=["validate", "test"])
    parser.add_argument("--train-start", default=TRAIN_START, help="학습 시작일 YYYYMMDD")
    parser.add_argument("--first-origin", default="", help="검증 예측을 시작할 날짜 YYYYMMDD (비우면 학습 60일 뒤)")
    parser.add_argument("--refit-every", type=int, default=1, help="검증에서 다시 학습하는 간격(거래일)")
    parser.add_argument("--tag", default="", help="결과 폴더 꼬리표 (예: 10y → results_10y)")
    args = parser.parse_args()
    if args.stage == "validate":
        stage_validate(args.train_start, args.first_origin, args.refit_every, args.tag)
    else:
        stage_test(args.train_start, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
