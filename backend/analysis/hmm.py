"""여러 변수를 함께 넣는 2국면 가우스 은닉 마르코프 모형(HMM)을 직접 구현합니다.

statsmodels 의 MarkovRegression 은 변수 하나만 받으므로, 코스피 수익률과 VKOSPI 변화를 함께 넣기 위해 만들었습니다.
모수는 EM(Baum-Welch)으로 추정하고, 필터 확률(그날까지 정보)과 평활 확률(전체 기간 정보)을 함께 돌려줍니다.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal


def _emission(x: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """국면별 관측 확률밀도 (행=날짜, 열=국면)."""
    return np.column_stack([multivariate_normal.pdf(x, means[k], covs[k], allow_singular=True) for k in range(len(means))])


def _forward_backward(b: np.ndarray, trans: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """크기를 맞춘 전방-후방 계산. 돌려주는 값: 필터 확률, 평활 확률, 전이 기대횟수, 로그우도."""
    t, k = b.shape
    alpha, scale = np.empty((t, k)), np.empty(t)
    a = start * b[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for i in range(1, t):
        a = (alpha[i - 1] @ trans) * b[i]
        scale[i] = a.sum()
        alpha[i] = a / scale[i]
    beta = np.ones((t, k))
    for i in range(t - 2, -1, -1):
        beta[i] = trans @ (b[i + 1] * beta[i + 1]) / scale[i + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = (alpha[:-1, :, None] * trans[None] * (b[1:] * beta[1:])[:, None, :] / scale[1:, None, None]).sum(axis=0)
    return alpha, gamma, xi, float(np.log(scale).sum())


def fit(x: np.ndarray, n_iter: int = 300, tol: float = 1e-7) -> dict:
    """2국면 가우스 HMM 을 맞춥니다. 국면 1 이 변동성이 큰 쪽이 되도록 정렬합니다.

    x: (날짜, 변수) 배열. 첫 번째 변수의 분산으로 '고변동성 국면'을 정합니다.
    """
    x = np.asarray(x, float)
    t, d = x.shape
    big = np.abs(x[:, 0] - x[:, 0].mean()) > np.quantile(np.abs(x[:, 0] - x[:, 0].mean()), 0.8)  # 시작값: 크게 움직인 날
    means = np.array([x[~big].mean(axis=0), x[big].mean(axis=0)])
    covs = np.array([np.cov(x[~big].T), np.cov(x[big].T)]).reshape(2, d, d)
    trans, start, prev = np.array([[0.98, 0.02], [0.05, 0.95]]), np.array([0.8, 0.2]), -np.inf
    for it in range(n_iter):
        alpha, gamma, xi, ll = _forward_backward(_emission(x, means, covs), trans, start)
        if ll - prev < tol:
            break
        prev = ll
        start = gamma[0]
        trans = xi / xi.sum(axis=1, keepdims=True)
        for k in range(2):
            w = gamma[:, k]
            means[k] = w @ x / w.sum()
            c = x - means[k]
            covs[k] = (c * w[:, None]).T @ c / w.sum() + 1e-10 * np.eye(d)
    alpha, gamma, _, ll = _forward_backward(_emission(x, means, covs), trans, start)
    if covs[0][0, 0] > covs[1][0, 0]:  # 국면 1 = 고변동성
        means, covs, alpha, gamma = means[::-1], covs[::-1], alpha[:, ::-1], gamma[:, ::-1]
        trans, start = trans[::-1, ::-1], start[::-1]
    return {"means": means, "covs": covs, "trans": trans, "start": start, "filtered": alpha[:, 1], "smoothed": gamma[:, 1],
            "loglik": ll, "n_iter": it + 1}
