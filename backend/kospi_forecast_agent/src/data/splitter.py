"""Rolling Window 분할과 학습 표본 만들기.

원칙: 예측 시점 t 에서 모델이 볼 수 있는 것은 0..t 행뿐입니다.
학습 표본 (입력 창이 s 에서 끝나고, 정답이 s+1..s+H) 은 s+H <= t 인 것만 씁니다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class RollingPlan:
    """평가 구간의 예측 시점(행 번호) 목록."""

    origins: np.ndarray  # 준비(warmup) + 평가 + 평가 이후(holdout) 시점, 하루 간격
    n_warmup: int
    n_holdout: int = 0   # 평가가 끝난 뒤의 시점 수. 모델 선정에 쓰지 않고 실사례 검증에만 씁니다.

    @property
    def test_origins(self) -> np.ndarray:
        return self.origins[self.n_warmup: len(self.origins) - self.n_holdout]


def rolling_plan(n_rows: int, horizon: int, n_test: int, warmup: int, last_test: int | None = None) -> RollingPlan:
    """n_test 개 시점을 평가하고, 그 앞 warmup 개는 ACI 준비에 씁니다.

    last_test 는 마지막 평가 시점의 행 번호입니다. 주지 않으면 정답 D+H 가 모두 있는 마지막 날입니다.
    그 뒤부터 자료의 마지막 날까지는 holdout 시점으로, 예측만 해 두고 평가(모델 선정)에는 쓰지 않습니다.
    """
    newest = n_rows - 1 - horizon  # 정답이 모두 있는 마지막 예측 시점
    last = newest if last_test is None else min(int(last_test), newest)
    first = last - (n_test + warmup) + 1
    if first < 0:
        raise ValueError("자료가 부족합니다.")
    return RollingPlan(np.arange(first, n_rows), warmup, n_rows - 1 - last)


def history(matrix: np.ndarray, t: int) -> np.ndarray:
    """시점 t 까지의 자료(0..t 행)만 돌려줍니다. 모델의 fit 에는 이것만 넘깁니다."""
    return matrix[: t + 1]


def make_samples(hist: np.ndarray, lookback: int, horizon: int, target_idx: int = 0,
                 max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """hist(0..t 행) 안에서만 학습 표본을 만듭니다.

    X: (n, lookback, F) 입력 창,  Y: (n, H) 창 끝 다음 날부터의 누적 로그수익률.
    창 끝 s 의 정답은 s+H 행까지 필요하므로 s <= len(hist)-1-H 인 표본만 생깁니다.
    """
    t = len(hist)
    n = t - lookback - horizon + 1
    if n <= 0:
        return np.empty((0, lookback, hist.shape[1])), np.empty((0, horizon))
    windows = sliding_window_view(hist, lookback, axis=0).transpose(0, 2, 1)[:n]  # (n, L, F)
    r = hist[:, target_idx]
    csum = np.concatenate([[0.0], np.cumsum(r)])
    ends = np.arange(lookback - 1, lookback - 1 + n)  # 각 창의 마지막 행 번호 s
    y = np.stack([csum[ends + h + 1] - csum[ends + 1] for h in range(1, horizon + 1)], axis=1)
    if max_samples and n > max_samples:
        windows, y = windows[-max_samples:], y[-max_samples:]
    return np.ascontiguousarray(windows), y


def last_window(hist: np.ndarray, lookback: int) -> np.ndarray:
    """예측에 쓰는 마지막 입력 창 (1, lookback, F)."""
    return hist[-lookback:][None]


STAT_NAMES = ("last", "mean5", "mean", "std")


def summarize(windows: np.ndarray) -> np.ndarray:
    """입력 창을 표 형태 변수로 요약합니다: 변수마다 마지막 값, 최근 5일 평균, 창 평균, 창 표준편차. (n, 4F)."""
    return np.concatenate([windows[:, -1, :], windows[:, -5:, :].mean(axis=1), windows.mean(axis=1), windows.std(axis=1)],
                          axis=1)


def summary_groups(n_features: int) -> np.ndarray:
    """summarize 의 각 열이 몇 번째 원래 변수에서 나왔는지."""
    return np.tile(np.arange(n_features), len(STAT_NAMES))
