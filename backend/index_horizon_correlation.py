"""장 전 입력변수(P1~P7)와 1~10일 뒤 코스피의 상관을 분석합니다.

실행: python backend/index_horizon_correlation.py   (먼저 index_prediction_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 horizon_corr.csv, horizon_model.csv, horizon_scan.csv

1일째 = 변수를 아는 그날(전일 종가 → 당일 종가). 목표는 네 가지입니다.
- cum   : 1일째부터 h일째까지의 수익률 합
- day   : h일째 하루만의 수익률
- after : 1일째를 뺀 2~h일째의 수익률 합 (첫날 효과가 남은 것인지 가려냅니다)
- size  : 1~h일째 하루 움직임(절대값)의 평균
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from index_correlation import OUT, block_ci, r_of, split
from index_prediction_inputs import DIRECTION, INPUTS

H = range(1, 11)
BLOCK = 20      # 10일 누적끼리는 날짜가 겹치므로 20일씩 묶어 오차 범위를 구합니다.


def targets(ret: pd.Series) -> dict[tuple[str, int], pd.Series]:
    """(종류, h) 별 목표. 자료가 끝나 h일을 다 채우지 못하는 날은 빈 값입니다."""
    lead = pd.DataFrame({k: ret.shift(1 - k) for k in H})
    out = {}
    for h in H:
        out["cum", h] = lead.loc[:, 1:h].sum(axis=1, skipna=False)
        out["day", h] = lead[h]
        if h > 1:
            out["after", h] = lead.loc[:, 2:h].sum(axis=1, skipna=False)
        out["size", h] = lead.loc[:, 1:h].abs().mean(axis=1, skipna=False)
    return out


def period(s: pd.Series, which: str, h: int) -> pd.Series:
    """기간을 나눌 때, 목표가 다음 기간으로 넘어가는 마지막 h-1일은 뺍니다."""
    g = split(s, which)
    return g if which == "test" or h == 1 else g.iloc[: -(h - 1)]


def walk_forward(x: pd.DataFrame, t: pd.Series, h: int, start: str = "2023-01-01") -> pd.DataFrame:
    """매달 다시 학습. 학습에는 그 달이 시작하기 전에 정답이 모두 나온 날만 씁니다."""
    d = x.join(t.rename("_y"))
    d = d[x.notna().all(axis=1)]
    out = []
    for m, te in d.loc[start:].groupby(d.loc[start:].index.to_period("M")):
        tr = d.loc[d.index < m.start_time]
        tr = (tr.iloc[: -(h - 1)] if h > 1 else tr).dropna()
        fit = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(tr[x.columns], tr["_y"])
        out.append(pd.DataFrame({"pred": fit.predict(te[x.columns]), "base": tr["_y"].mean(), "y": te["_y"]}, index=te.index))
    return pd.concat(out).dropna()


def main() -> None:
    p = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    x = pd.read_csv(OUT / "predict_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    tg = targets(p["target_kospi_ret"])

    rows = []
    for (kind, h), t in tg.items():
        for c in INPUTS:
            s = pd.concat([x[c], t], axis=1, keys=["x", "y"]).dropna()
            te = split(s, "test")
            rows.append({"input": c, "kind": kind, "h": h, "n_test": len(te), **{k: r_of(period(s["x"], k, h), s["y"]) for k in ("train", "valid", "test")},
                         "test_spearman": te["x"].corr(te["y"], method="spearman"),
                         **dict(zip(("lo", "hi"), block_ci(te["x"], te["y"], block=BLOCK)))})
    pd.DataFrame(rows).to_csv(OUT / "horizon_corr.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (kind, h), t in tg.items():
        cols = ["P7_volatility"] if kind == "size" else DIRECTION[:5]
        w = walk_forward(x[cols], t, h)
        for per in ("valid", "test"):
            g = period(w, per, h)
            row = {"kind": kind, "h": h, "period": per, "n": len(g), "corr": g["pred"].corr(g["y"]),
                   "r2_vs_mean": 1 - ((g.y - g.pred) ** 2).sum() / ((g.y - g.base) ** 2).sum(),
                   **dict(zip(("lo", "hi"), block_ci(g["pred"], g["y"], block=BLOCK)))}
            if kind != "size":
                row |= {"hit": (np.sign(g.pred) == np.sign(g.y)).mean(), "up": (g.y > 0).mean()}
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "horizon_model.csv", index=False, encoding="utf-8-sig")

    # 장 전 변수 전체에서 2일째 이후와 관계있는 것이 있는지 (여러 번 검정한 것을 보정)
    rows = []
    for c in p.filter(regex="^pre_"):
        for k in H:
            d = pd.concat([p[c], tg["day", k]], axis=1, keys=["x", "y"]).dropna()
            a = split(d, "train")
            r, pv = stats.spearmanr(a["x"], a["y"])
            rows.append({"variable": c, "day": k, "train": r, "p": pv, **{q: split(d, q)["x"].corr(split(d, q)["y"], method="spearman") for q in ("valid", "test")}})
    scan = pd.DataFrame(rows)
    scan["p_fdr"] = multipletests(scan["p"], method="fdr_bh")[1]
    scan["holds"] = (scan.p_fdr < 0.05) & (np.sign(scan.train) == np.sign(scan.valid)) & (np.sign(scan.train) == np.sign(scan.test)) & (scan.valid.abs() >= .05) & (scan.test.abs() >= .05)
    scan.to_csv(OUT / "horizon_scan.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
