"""데이터 점검과 전처리: 결측·이상치 점검, ADF 단위근 검정, 모델 입력 행렬 만들기.

정상성 판정과 차분 여부는 '첫 예측 시점 이전' 자료로만 정합니다(미래 정보 누출 방지).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def adf_pvalue(series: pd.Series) -> float:
    """ADF 검정 p 값 (귀무가설: 단위근이 있다 = 비정상)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(adfuller(series.dropna(), autolag="AIC")[1])


def audit(df: pd.DataFrame, cfg: dict, train_end: int) -> dict:
    """자료 상태를 점검합니다. train_end 는 첫 예측 시점의 행 번호(그 앞까지만 검정에 사용)."""
    target, feats = cfg["data"]["target_col"], list(cfg["data"]["features"])
    train = df.iloc[:train_end]
    gaps = pd.Series(df.index).diff().dt.days.dropna()
    z = (train[feats] - train[feats].mean()) / train[feats].std()
    adf = {"log_" + target: adf_pvalue(np.log(train[target]))}
    adf.update({f: adf_pvalue(train[f]) for f in feats})
    alpha = cfg["adf_alpha"]
    return {
        "n_rows": int(len(df)), "first": f"{df.index[0]:%Y-%m-%d}", "last": f"{df.index[-1]:%Y-%m-%d}",
        "train_rows": int(train_end), "missing": {c: int(v) for c, v in df.isna().sum().items()},
        "monotonic": bool(df.index.is_monotonic_increasing), "max_gap_days": int(gaps.max()),
        "outliers_5sd": {f: int((z[f].abs() > 5).sum()) for f in feats},
        "adf_p": {k: round(v, 4) for k, v in adf.items()},
        "nonstationary": [k for k, v in adf.items() if v > alpha],
        "difference": [f for f in feats if adf[f] > alpha],  # 비정상으로 나온 입력 변수는 1차 차분
    }


def model_matrix(df: pd.DataFrame, cfg: dict, difference: list[str]) -> pd.DataFrame:
    """모델 입력 표를 만듭니다. 타겟 로그수익률이 첫 열이고, 비정상 변수는 1차 차분합니다.

    차분은 과거 값만 쓰므로 누출이 없습니다. 첫 행은 차분 때문에 버립니다.
    """
    feats = list(cfg["data"]["features"])
    tf = cfg["data"]["target_feature"]
    order = [tf] + [f for f in feats if f != tf]
    out = df[order].copy()
    for f in difference:
        out[f] = out[f].diff()
    return out.iloc[1:]  # 차분 여부와 관계없이 첫 행을 버려 행 번호를 일정하게 합니다.
