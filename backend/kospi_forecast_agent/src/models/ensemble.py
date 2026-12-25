"""예측 기간별·분위수별 온라인 앙상블 (CRPS Learning + BOA).

방법: Berrisch & Ziel (2023, Journal of Econometrics) "CRPS learning".
- 모든 실험(모델 × 입력 기간 × 변수 조합)을 '전문가'로 보고, 그 분위수 예측을 가중 평균합니다.
- 가중치는 예측 기간 h 와 분위수 수준마다 따로 둡니다. 같은 모델이라도 D+1 과 D+10, 중앙값과 꼬리에서 성적이 다르기 때문입니다.
- 가중치는 Bernstein Online Aggregation(BOA, Wintenberger 2017)으로 날마다 고칩니다. 손실은 분위수(pinball) 손실의 기울기입니다.
- 시점 k 의 h 일 앞 예측에 쓰는 가중치는 '정답이 이미 나온' 예측(k-h 이전 시점)의 손실만으로 정합니다(미래 정보 누출 방지).
- h 일 앞 예측은 정답이 h 일 늦게 나오고 이웃한 날의 손실이 서로 겹칩니다. 그래서 학습 속도를 1/h 로 줄입니다(늦은 피드백 보정).
- 손실은 분위수 방향으로 평균해 씁니다(CRPS learning 의 분위수 평활 가운데 가장 강한 형태). 표본이 250일 안팎이라 꼬리 분위수만의 손실은 잡음이 큽니다.
"""
from __future__ import annotations

import numpy as np


def crps_boa(expert_q: np.ndarray, actual: np.ndarray, h: int, quantiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """한 예측 기간(h)의 전문가 예측을 시간 순서대로 결합합니다.

    expert_q: (n, K, Q) 연속된 거래일 n 개 시점의 전문가 K 개, 분위수 Q 개 예측 (누적 로그수익률).
    actual:   (n,) 실제 누적 로그수익률. 아직 모르는 값은 NaN.
    돌려주는 값: 결합 예측 (n, Q) 과 그때 쓴 가중치 (n, K, Q).
    """
    n, k_exp, n_q = expert_q.shape
    tau = np.asarray(quantiles, dtype=float)
    log_k = np.log(k_exp)
    regret = np.zeros((k_exp, n_q))    # 누적 (2차 보정) 후회
    var = np.zeros((k_exp, n_q))       # 후회 제곱의 합
    bound = np.zeros((k_exp, n_q))     # 지금까지 가장 큰 |후회|
    eta = np.zeros((k_exp, n_q))
    w = np.full((k_exp, n_q), 1.0 / k_exp)
    combined = np.empty((n, n_q))
    weights = np.empty((n, k_exp, n_q))
    for k in range(n):
        j = k - h  # 시점 k 에서 정답이 막 확인된 예측
        if j >= 0 and np.isfinite(actual[j]):
            x, mix = expert_q[j], combined[j]
            grad = (actual[j] < mix).astype(float) - tau          # pinball 손실의 기울기 (Q,)
            r = grad[None, :] * (mix[None, :] - x)                # 결합 예측의 손실 - 전문가의 손실 (선형화)
            r = np.repeat(r.mean(axis=1, keepdims=True), n_q, axis=1)  # 분위수 방향 평활
            bound = np.maximum(bound, np.abs(r))
            var += r ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                eta = np.minimum(np.where(bound > 0, 1.0 / (2.0 * bound), 0.0),
                                 np.where(var > 0, np.sqrt(log_k / var), 0.0)) / h  # 늦은 피드백 보정
            regret += r * (1.0 - eta * r)
            score = eta * regret
            score -= score.max(axis=0, keepdims=True)
            raw = eta * np.exp(score)
            total = raw.sum(axis=0, keepdims=True)
            w = np.where(total > 0, raw / np.where(total > 0, total, 1.0), 1.0 / k_exp)
        weights[k] = w
        combined[k] = (w * expert_q[k]).sum(axis=0)
    return combined, weights


def combine(expert_q: np.ndarray, actual: np.ndarray, horizons: np.ndarray, quantiles: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """예측 기간마다 crps_boa 를 따로 돌립니다.

    expert_q: (H, n, K, Q), actual: (H, n). 돌려주는 값: 결합 예측 (H, n, Q, 정렬됨), 가중치 (H, n, K) (분위수 평균).
    """
    out, wts = [], []
    for i, h in enumerate(horizons):
        c, w = crps_boa(expert_q[i], actual[i], int(h), np.asarray(quantiles))
        out.append(np.sort(c, axis=-1))  # 분위수가 뒤집히지 않게 정렬
        wts.append(w.mean(axis=-1))
    return np.stack(out), np.stack(wts)
