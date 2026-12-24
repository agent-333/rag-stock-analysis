"""웨이블릿 코히어런스(주기별 동조화)를 직접 구현합니다.

방법: Morlet 웨이블릿 변환 뒤 시간·주기 방향으로 평활한 교차 스펙트럼으로 코히어런스를 계산합니다
(Torrence & Webster 1999, Grinsted 외 2004 의 방식).
코히어런스는 0~1 사이 값이고, 특정 주기에서 두 계열이 얼마나 함께 움직이는지를 날짜별로 보여 줍니다.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

W0 = 6.0  # Morlet 웨이블릿의 중심 주파수
FOURIER_FACTOR = 4 * np.pi / (W0 + np.sqrt(2 + W0 ** 2))  # 스케일 -> 주기 (약 1.033)


def make_scales(min_period: float, max_period: float, dj: float = 0.125) -> np.ndarray:
    """주기 범위를 2의 거듭제곱 간격(dj)으로 나눈 스케일 목록."""
    s0, s1 = min_period / FOURIER_FACTOR, max_period / FOURIER_FACTOR
    return s0 * 2 ** (np.arange(int(np.floor(np.log2(s1 / s0) / dj)) + 1) * dj)


def cwt(x: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """표준화한 계열의 Morlet 연속 웨이블릿 변환 (행=스케일, 열=시간). 시간 간격은 1(하루)입니다."""
    n = len(x)
    z = (x - x.mean()) / x.std()
    size = 2 ** int(np.ceil(np.log2(n)) + 1)  # 끝부분 영향을 줄이려고 0 을 덧붙임
    xf = np.fft.fft(z, size)
    k = 2 * np.pi * np.fft.fftfreq(size)
    out = np.empty((len(scales), n), dtype=complex)
    for i, s in enumerate(scales):
        psi = np.pi ** -0.25 * np.sqrt(2 * np.pi * s) * np.exp(-0.5 * (s * k - W0) ** 2) * (k > 0)
        out[i] = np.fft.ifft(xf * psi)[:n]
    return out


def smooth(w: np.ndarray, scales: np.ndarray, dj: float) -> np.ndarray:
    """시간 방향(스케일에 비례한 가우스 창)과 스케일 방향(상자 창)으로 평활합니다."""
    n = w.shape[1]
    size = 2 ** int(np.ceil(np.log2(n)) + 1)
    k = 2 * np.pi * np.fft.fftfreq(size)
    out = np.empty_like(w)
    for i, s in enumerate(scales):
        f = np.exp(-0.5 * (s * k) ** 2)
        res = np.fft.ifft(np.fft.fft(w[i], size) * f)[:n]
        out[i] = res if np.iscomplexobj(out) else res.real
    width = max(1, int(round(0.6 / dj)))
    if np.iscomplexobj(out):
        return uniform_filter1d(out.real, width, axis=0, mode="nearest") + 1j * uniform_filter1d(out.imag, width, axis=0, mode="nearest")
    return uniform_filter1d(out, width, axis=0, mode="nearest")


def coherence(x: np.ndarray, y: np.ndarray, min_period: float = 4, max_period: float = 256, dj: float = 0.125) -> dict:
    """두 계열의 웨이블릿 코히어런스.

    돌려주는 값: period(주기, 일), coh(행=주기, 열=시간, 0~1), phase(라디안, 0 이면 같은 방향, ±π 이면 반대 방향),
    valid(끝부분 영향이 없는 구간이면 True).
    """
    scales = make_scales(min_period, max_period, dj)
    wx, wy = cwt(np.asarray(x, float), scales), cwt(np.asarray(y, float), scales)
    inv = (1 / scales)[:, None]
    sx = smooth(np.abs(wx) ** 2 * inv, scales, dj).real
    sy = smooth(np.abs(wy) ** 2 * inv, scales, dj).real
    sxy = smooth(wx * np.conj(wy) * inv, scales, dj)
    coh = np.clip(np.abs(sxy) ** 2 / (sx * sy), 0, 1)
    t = np.arange(len(x))
    edge = np.minimum(t, len(x) - 1 - t)[None, :]
    valid = edge >= np.sqrt(2) * scales[:, None]  # 영향 원뿔(cone of influence) 안쪽
    return {"period": scales * FOURIER_FACTOR, "coh": coh, "phase": np.angle(sxy), "valid": valid}


def noise_threshold(n: int, sims: int, seed: int, q: float = 0.95, **kw) -> np.ndarray:
    """서로 무관한 두 백색잡음의 코히어런스 분포에서 주기별 q 분위수를 구합니다(우연 수준의 기준선)."""
    rng = np.random.default_rng(seed)
    keep = []
    for _ in range(sims):
        r = coherence(rng.standard_normal(n), rng.standard_normal(n), **kw)
        keep.append(np.where(r["valid"], r["coh"], np.nan))
    stack = np.stack(keep)  # (sims, 주기, 시간)
    return np.nanquantile(stack.transpose(1, 0, 2).reshape(stack.shape[1], -1), q, axis=1)
