"""새 입력변수(장 전 값)로 만든 예측을 기존 예측 모델(forecast_model.py)과 같은 날짜로 비교합니다.

실행: python backend/index_prediction_compare.py   (먼저 index_prediction_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 compare_daily.csv, compare_scores.csv

- 두 모델 모두 매달 첫 거래일에, 그 전까지의 자료로만 다시 학습합니다. 기존 모델의 코드는 고치지 않고 불러다 씁니다.
- 기존 모델은 전날 장 마감까지의 한국 자료를 쓰고, 새 모델은 그날 아침까지의 미국 자료도 씁니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from forecast_model import X_COLS, DistModels, MeanModels
from index_correlation import OUT, block_ci, split
from index_prediction_inputs import DIRECTION, walk_forward
from market_features import add_features, build_daily_table

NEW = DIRECTION[:5]                       # P1~P5
ABS_OF_Q90 = np.sqrt(2 / np.pi) / stats.norm.ppf(0.9)   # 정규분포의 90% 지점을 '평균 움직임 크기'로 바꾸는 값


def old_model(start: str = "2023-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """기존 모델의 하루 앞 예측(방향과 크기)을 대상 날짜별로 만듭니다."""
    d = add_features(build_daily_table("20160101", "20261211")).iloc[1:]
    rows, month = [], None
    for i in range(int((d.index < start).sum()), len(d)):
        hist = d.iloc[:i]
        if d.index[i].to_period("M") != month:
            month = d.index[i].to_period("M")
            mean_m, dist_m = MeanModels().fit(hist, [1]), DistModels().fit(hist["ret"].to_numpy())
        m, q = mean_m.predict(hist, 1), dist_m.predict(hist["ret"].to_numpy(), 1)
        rows.append({"date": d.index[i], "기존 · 평균 추세": m["drift"], "기존 · 릿지": m["ridge"], "기존 · LightGBM": m["lgbm"],
                     "크기|기존 · EWMA": q["ewma"][2] * ABS_OF_Q90, "크기|기존 · GARCH": q["garch"][2] * ABS_OF_Q90})
    return pd.DataFrame(rows).set_index("date"), d


def main() -> None:
    p = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    x = pd.read_csv(OUT / "predict_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True).dropna()
    ret, size = p["target_kospi_ret"], p["target_kospi_abs"]
    out, d = old_model()
    out["새 변수 P1~P5"] = walk_forward(x[NEW], ret, "ridge")
    out["기존 변수 + P1~P5"] = walk_forward(d[X_COLS].shift(1).join(x[NEW]), ret, "ridge")
    out["크기|새 변수 P7"] = walk_forward(x[["P7_volatility"]], size, "ridge")
    ew = pd.Series(np.nan, index=ret.index)      # 기존 EWMA 변동성(전날까지)과 P7 을 함께 쓴 크기 예측
    s2 = ret.iloc[1:21].var()
    for day, r in ret.iloc[1:].items():
        ew[day], s2 = np.sqrt(s2), 0.94 * s2 + 0.06 * r * r
    out["크기|EWMA + P7"] = walk_forward(x[["P7_volatility"]].join(ew.rename("ewma")), size, "ridge")
    out = out.dropna().join(ret.rename("actual"))
    out.to_csv(OUT / "compare_daily.csv", encoding="utf-8-sig", index_label="date")
    rows = []
    for c in out.columns.drop("actual"):
        for per in ("valid", "test"):
            g = split(out, per)
            y = g["actual"].abs() if c.startswith("크기|") else g["actual"]
            row = {"model": c, "period": per, "n": len(g), "corr": g[c].corr(y), "mae_pct": float((y - g[c]).abs().mean() * 100),
                   "rmse_pct": float(np.sqrt(((y - g[c]) ** 2).mean()) * 100), "ci95": np.round(block_ci(g[c], y), 3).tolist()}
            if not c.startswith("크기|"):
                row["hit"] = float((np.sign(g[c]) == np.sign(y)).mean())
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "compare_scores.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
