"""장 시작 전에 아는 값만으로 '예측용' 입력변수를 만들고, 실제 예측력을 검증합니다.

실행: python backend/index_prediction_inputs.py   (먼저 index_correlation.py 를 실행해 daily_panel.csv 를 만들어 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 predict_inputs.csv, predict_inputs_corr.csv, predict_scores.csv,
      predict_ablation.csv, predict_daily.csv

- 입력변수를 만드는 가중치는 학습 기간(2016~2022)에서만 정합니다.
- 예측 모델은 매달 첫 거래일에, 그 전까지의 자료로만 다시 학습합니다.
- 모델 종류는 검증 기간(2023~2024)으로 고르고 평가 기간(2025-01 이후)은 결과만 적습니다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from index_correlation import OUT, block_ci, r_of, split, zscore

warnings.filterwarnings("ignore")

# 재료 묶음. 유가(WTI)와 Baa 스프레드는 공표가 늦어 실제 예측 때 제때 구하기 어려우므로 쓰지 않습니다.
US_INDEX = ["pre_us_spx", "pre_us_nasdaq", "pre_us_dow", "pre_us_russell"]
MACRO = ["pre_us_us10y", "pre_us_us2y", "pre_us_dxy", "pre_us_gold", "pre_us_copper"]
KR_PREV = ["pre_kr_kospi_ret", "pre_kr_kosdaq_ret", "pre_kr_kospi_ret5", "pre_kr_usdkrw", "pre_kr_vkospi",
           "pre_kr_kospi_foreign", "pre_kr_kospi_indiv", "pre_kr_ktb_yield"]
VOL = ["pre_kr_vol20", "pre_kr_vkospi_level", "pre_us_vix_level", "pre_kr_kospi_range"]
DIRECTION = ["P1_ewy_premium", "P2_us_index", "P3_us_chip", "P4_us_fear", "P5_macro", "P6_kr_prev"]
INPUTS = DIRECTION + ["P7_volatility"]
TARGETS = ["kospi_ret", "kospi_gap", "kospi_intraday", "kospi_abs"]


def blend(z: pd.DataFrame, t: pd.Series) -> pd.Series:
    """여러 재료를 학습 기간의 릿지 회귀 가중치로 하나의 값으로 합칩니다."""
    d = pd.concat([z, t.rename("_y")], axis=1).dropna()
    tr = split(d, "train")
    fit = Ridge(alpha=10).fit(tr[z.columns], tr["_y"])
    return pd.Series(fit.predict(d[z.columns]), index=d.index)


def make_inputs(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """예측용 입력변수 7개(P1~P6 방향, P7 움직임의 크기). 모두 학습 기간 기준으로 표준화합니다."""
    z = zscore(x)
    s = pd.DataFrame({"P1_ewy_premium": z["pre_mix_ewy_premium"], "P2_us_index": z[US_INDEX].mean(axis=1, skipna=False),
                      "P3_us_chip": z["pre_mix_sox_minus_spx"], "P4_us_fear": z["pre_us_vix"],
                      "P5_macro": blend(z[MACRO], y["kospi_ret"]), "P6_kr_prev": blend(z[KR_PREV], y["kospi_ret"]),
                      "P7_volatility": blend(z[VOL], y["kospi_abs"])}, index=x.index)
    return (s - split(s, "train").mean()) / split(s, "train").std()


def new_model(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    return LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=42, n_jobs=4, verbose=-1)


def walk_forward(x: pd.DataFrame, t: pd.Series, kind: str, start: str = "2023-01-01") -> pd.Series:
    """매달 그 달 이전의 자료로만 다시 학습해 그 달을 예측합니다."""
    d = pd.concat([x, t.rename("_y")], axis=1).dropna()
    out = []
    for month, te in d.loc[start:].groupby(d.loc[start:].index.to_period("M")):
        tr = d.loc[d.index < month.start_time]
        if kind == "mean":
            out.append(pd.Series(tr["_y"].mean(), index=te.index))
        else:
            out.append(pd.Series(new_model(kind).fit(tr[x.columns], tr["_y"]).predict(te[x.columns]), index=te.index))
    return pd.concat(out)


def score(pred: pd.Series, base: pd.Series, t: pd.Series, signed: bool) -> dict:
    """상관, 과거 평균 대비 오차 감소율(R2), 방향 적중률. base 는 '과거 평균'으로만 한 예측입니다."""
    d = pd.concat([pred, base, t], axis=1, keys=["p", "b", "y"], sort=True).dropna()
    out = {"n": len(d), "corr": d["p"].corr(d["y"]), "r2_vs_mean": 1 - ((d.y - d.p) ** 2).sum() / ((d.y - d.b) ** 2).sum()}
    if signed:
        out |= {"hit": float((np.sign(d.p) == np.sign(d.y)).mean()), "up_days": float((d.y > 0).mean())}
        big = d[d.p.abs() >= d.p.abs().median()]
        out["hit_strong_half"] = float((np.sign(big.p) == np.sign(big.y)).mean())
    return out


def main() -> None:
    p = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    y = p.filter(regex="^target_").rename(columns=lambda c: c.removeprefix("target_"))
    x = make_inputs(p.filter(regex="^pre_"), y)
    x.to_csv(OUT / "predict_inputs.csv", encoding="utf-8-sig", index_label="date")

    rows = [{"input": c, "target": t, **{k: r_of(split(x[c], k), y[t]) for k in ("train", "valid", "test")},
             "test_ci95": np.round(block_ci(split(x[c], "test"), split(y[t], "test")), 3).tolist()} for t in TARGETS for c in INPUTS]
    pd.DataFrame(rows).to_csv(OUT / "predict_inputs_corr.csv", index=False, encoding="utf-8-sig")

    scores, ablation, daily = [], [], {}
    for t in TARGETS:
        signed = t != "kospi_abs"
        base = walk_forward(x, y[t], "mean")
        spx = walk_forward(p[["pre_us_spx"]].where(x.notna().all(axis=1)), y[t], "ridge")
        preds = {"S&P500 하나만": spx, "입력변수 7개 · 릿지": walk_forward(x, y[t], "ridge"), "입력변수 7개 · LightGBM": walk_forward(x, y[t], "lgbm")}
        for name, pr in preds.items():
            for per in ("valid", "test"):
                s = score(split(pr, per), base, y[t], signed)
                if per == "test":
                    s["ci95"] = np.round(block_ci(split(pr, per), split(y[t], per)), 3).tolist()
                    s |= {f"corr_{yr}": r_of(pr.loc[yr], y[t]) for yr in ("2025", "2026")}
                    s["corr_calm"] = r_of(split(pr, per)[y[t].abs() <= 0.05], y[t])
                scores.append({"target": t, "model": name, "period": per, **s})
            daily[f"{t}|{name}"] = pr
        # 하나씩 빼 보고 얼마나 나빠지는지 (릿지)
        for c in INPUTS:
            pr = walk_forward(x.drop(columns=c), y[t], "ridge")
            ablation.append({"target": t, "removed": c, **{k: r_of(split(pr, k), y[t]) - r_of(split(preds["입력변수 7개 · 릿지"], k), y[t])
                                                        for k in ("valid", "test")}})
    pd.DataFrame(scores).to_csv(OUT / "predict_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ablation).to_csv(OUT / "predict_ablation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily).join(y[TARGETS].add_prefix("actual_")).to_csv(OUT / "predict_daily.csv", encoding="utf-8-sig", index_label="date")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
