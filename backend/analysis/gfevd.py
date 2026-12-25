"""Diebold-Yilmaz 연결성: VAR + 일반화 예측오차 분산분해(GFEVD, Pesaran-Shin).

표기: theta[i, j] = 변수 i 의 H 일 앞 예측오차 분산 가운데 변수 j 의 충격이 설명하는 몫.
행 합이 1 이 되도록 정규화한 뒤, 대각선을 뺀 값으로 TO / FROM / NET 을 계산합니다.
"""
from __future__ import annotations

import numpy as np


def fit_var(y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """상수항이 있는 VAR(p) 를 최소제곱으로 추정합니다.

    y: (T, N) 배열. 돌려주는 값: coefs (p, N, N) 과 잔차 공분산 sigma (N, N).
    coefs[k] 는 y_t = c + sum_k coefs[k] @ y_{t-k-1} + e_t 의 계수입니다.
    """
    t, n = y.shape
    x = np.hstack([np.ones((t - p, 1))] + [y[p - k - 1:t - k - 1] for k in range(p)])
    target = y[p:]
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    resid = target - x @ beta
    sigma = resid.T @ resid / (t - p - n * p - 1)
    coefs = np.stack([beta[1 + k * n:1 + (k + 1) * n].T for k in range(p)])
    return coefs, sigma


def ma_coefs(coefs: np.ndarray, horizon: int) -> np.ndarray:
    """VAR 계수에서 이동평균 계수 Psi_0 .. Psi_{H-1} 을 구합니다. Psi_0 = I."""
    p, n, _ = coefs.shape
    psi = np.zeros((horizon, n, n))
    psi[0] = np.eye(n)
    for h in range(1, horizon):
        for k in range(1, min(h, p) + 1):
            psi[h] += coefs[k - 1] @ psi[h - k]
    return psi


def gfevd(coefs: np.ndarray, sigma: np.ndarray, horizon: int) -> np.ndarray:
    """행 합을 1 로 정규화한 일반화 예측오차 분산분해 표 (N, N) 를 돌려줍니다."""
    psi = ma_coefs(coefs, horizon)
    n = sigma.shape[0]
    num = np.zeros((n, n))
    den = np.zeros(n)
    for h in range(horizon):
        ps = psi[h] @ sigma
        num += ps ** 2  # (e_i' Psi_h Sigma e_j)^2
        den += np.einsum("ij,ij->i", ps, psi[h])  # e_i' Psi_h Sigma Psi_h' e_i
    theta = num / np.diag(sigma)[None, :] / den[:, None]
    return theta / theta.sum(axis=1, keepdims=True)


def connectedness(theta: np.ndarray) -> dict:
    """정규화한 분해 표에서 전체 연결성과 TO / FROM / NET, 쌍별 순 파급을 계산합니다(단위 %).

    pairwise[i, j] > 0 이면 i 가 j 에게 준 영향이 받은 영향보다 큽니다.
    """
    n = theta.shape[0]
    off = theta - np.diag(np.diag(theta))
    to = off.sum(axis=0) * 100  # 열 합: j 가 남에게 준 몫
    frm = off.sum(axis=1) * 100  # 행 합: i 가 남에게서 받은 몫
    return {"total": off.sum() / n * 100, "to": to, "from": frm, "net": to - frm, "pairwise": (theta.T - theta) * 100}
