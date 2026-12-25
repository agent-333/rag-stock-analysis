"""로그수익률 변환과 원지수 복원."""
from __future__ import annotations

import numpy as np


def log_returns(close: np.ndarray) -> np.ndarray:
    """r_t = ln(y_t / y_{t-1}). 첫 값은 NaN."""
    close = np.asarray(close, dtype=float)
    out = np.full(close.shape, np.nan)
    out[1:] = np.log(close[1:] / close[:-1])
    return out


def cumulative_future_returns(ret: np.ndarray, horizon: int) -> np.ndarray:
    """각 시점 t 에서 t+1 ~ t+h 누적 로그수익률 (h=1..H). 미래가 없는 곳은 NaN. 모양 (T, H)."""
    ret = np.asarray(ret, dtype=float)
    t = len(ret)
    out = np.full((t, horizon), np.nan)
    csum = np.concatenate([[0.0], np.nancumsum(ret)])  # csum[k] = ret[0..k-1] 의 합
    for h in range(1, horizon + 1):
        out[: t - h, h - 1] = csum[h + 1: t + 1] - csum[1: t - h + 1]
    return out


def restore_index(base_close: np.ndarray | float, cum_log_return: np.ndarray) -> np.ndarray:
    """기준일 종가 y_t 와 누적 로그수익률로 원지수를 복원합니다: y_{t+h} = y_t * exp(누적 로그수익률)."""
    base = np.asarray(base_close, dtype=float)
    cum = np.asarray(cum_log_return, dtype=float)
    if cum.ndim > base.ndim:  # (N,) 기준가와 (N, H) 또는 (N, H, Q) 수익률
        base = base.reshape(base.shape + (1,) * (cum.ndim - base.ndim))
    return base * np.exp(cum)
