"""Adaptive Conformal Inference(ACI): 지나간 예측의 오차만으로 구간 폭을 날마다 보정합니다.

시점 k 의 h 일 앞 예측을 보정할 때 쓰는 오차는 '정답이 이미 나온' 예측(k-h 이전 시점)의 것뿐입니다.
"""
from __future__ import annotations

import numpy as np


def aci_adjust(lo: np.ndarray, hi: np.ndarray, actual: np.ndarray, h: int, coverage: float, gamma: float,
               window: int, min_scores: int) -> tuple[np.ndarray, np.ndarray]:
    """한 모델·한 예측 기간(h)의 구간 [lo, hi] 를 시간 순서대로 보정합니다.

    lo, hi, actual: 길이 n (연속된 거래일의 예측 시점 순서). actual 은 누적 로그수익률의 실제값.
    점수 s = max(lo - y, y - hi) 의 과거 분위수 Q 만큼 구간을 넓히거나(양수) 좁힙니다(음수).
    목표 미포함률 alpha 는 지난 예측이 빗나가면 줄이고(구간 확대) 맞으면 늘립니다.
    """
    n = len(lo)
    target = 1.0 - coverage
    alpha = target
    scores: list[float] = []
    out_lo, out_hi = lo.copy(), hi.copy()
    for k in range(n):
        j = k - h  # 시점 k 에서 정답이 막 확인된 예측
        if j >= 0:
            miss = float(actual[j] < out_lo[j] or actual[j] > out_hi[j])
            alpha = float(np.clip(alpha + gamma * (target - miss), 0.001, 0.999))
            scores.append(max(lo[j] - actual[j], actual[j] - hi[j]))
        if len(scores) >= min_scores:
            q = float(np.quantile(scores[-window:], 1.0 - alpha))
            out_lo[k], out_hi[k] = lo[k] - q, hi[k] + q
    return out_lo, out_hi
