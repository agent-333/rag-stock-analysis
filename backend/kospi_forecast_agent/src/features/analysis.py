"""변수 관계 분석과 변수 조합 선정. 반드시 '첫 예측 시점 이전' 자료만 받습니다."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import grangercausalitytests


def feature_stats(train: pd.DataFrame, target: str, horizon: int, max_lag: int = 10, granger_lag: int = 5) -> pd.DataFrame:
    """변수별 Spearman 상관(이후 1일·H일 수익률), 시차 교차상관(1~10일), Granger p 값, VIF."""
    r = train[target]
    fwd1 = r.shift(-1)
    fwdh = r.rolling(horizon).sum().shift(-horizon)
    x = (train - train.mean()) / train.std()
    rows = []
    for i, col in enumerate(train.columns):
        ok1, okh = fwd1.notna(), fwdh.notna()
        ccf = [train[col].shift(k).corr(r) for k in range(1, max_lag + 1)]  # x_{t-k} 와 r_t
        best = int(np.nanargmax(np.abs(ccf)))
        if col == target:
            p_granger = np.nan
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = grangercausalitytests(train[[target, col]].dropna().to_numpy(), maxlag=granger_lag)
            p_granger = min(1.0, min(res[k][0]["ssr_ftest"][1] for k in res) * granger_lag)  # Bonferroni 보정
        rows.append({
            "feature": col, "spearman_fwd1": spearmanr(train[col][ok1], fwd1[ok1])[0],
            f"spearman_fwd{horizon}": spearmanr(train[col][okh], fwdh[okh])[0],
            "ccf_max_abs": float(np.abs(ccf[best])), "ccf_best_lag": best + 1, "granger_p": p_granger,
            "vif": float(variance_inflation_factor(x.to_numpy(), i)),
        })
    return pd.DataFrame(rows)


def select_feature_sets(stats: pd.DataFrame, target: str, refine: bool = False) -> dict[str, list[str]]:
    """변수 조합을 만듭니다. 타겟 수익률은 항상 포함합니다.

    - all_N: 전부 (N = 변수 수)
    - granger_sig: Granger p < 0.05 인 변수 (2개 미만이면 p 가 작은 순서로 3개)
    - low_vif_core: VIF 가 5 를 넘는 변수를 뺀 조합. 넘는 변수가 없으면 VIF 가 가장 큰 두 변수를 뺍니다 (타겟은 유지)
    - ccf_top3 (재탐색 때만): 시차 교차상관이 큰 3개
    """
    others = stats[stats.feature != target]
    sig = others[others.granger_p < 0.05].feature.tolist()
    if len(sig) < 2:
        sig = others.sort_values("granger_p").feature.head(3).tolist()
    low = others[others.vif <= 5].feature.tolist()
    if len(low) == len(others) or not low:  # 모두 기준 안이면, VIF 가 가장 큰 두 변수를 빼서 '핵심' 조합을 만듭니다.
        low = others.sort_values("vif").feature.head(max(2, len(others) - 2)).tolist()
    sets = {f"all_{len(stats)}": [target] + others.feature.tolist(), "granger_sig": [target] + sig, "low_vif_core": [target] + low}
    if refine:
        sets["ccf_top3"] = [target] + others.sort_values("ccf_max_abs", ascending=False).feature.head(3).tolist()
    return sets
