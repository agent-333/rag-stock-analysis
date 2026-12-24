"""모든 예측 모델의 공통 인터페이스."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ModelUnavailable(RuntimeError):
    """필요한 패키지가 없어 모델을 쓸 수 없을 때. 메시지에 설치 방법을 적습니다."""


class BaseForecaster(ABC):
    """D+1 ~ D+H 누적 로그수익률의 분위수를 예측하는 모델.

    - fit(hist): hist 는 예측 시점 t 까지의 입력 행렬 (t+1, F). 첫 열이 타겟 로그수익률입니다.
      표준화, 표본 만들기 등은 모두 이 안에서 hist 만으로 합니다(미래 정보 누출 방지).
    - predict_quantiles(windows): (n, lookback, F) -> (n, H, Q) 누적 로그수익률 분위수.
    - get_feature_importance(): {"h1": {변수: 값}, "hH": {변수: 값}} (합이 1 이 되도록 정규화).
    """

    family = "base"
    name = "base"

    def __init__(self, lookback: int, horizon: int, quantiles: list[float], feature_names: list[str],
                 max_samples: int = 1000, seed: int = 42, **kwargs) -> None:
        self.lookback, self.horizon = lookback, horizon
        self.quantiles = np.asarray(quantiles, dtype=float)
        self.feature_names = list(feature_names)
        self.max_samples, self.seed = max_samples, seed
        self.kwargs = kwargs

    @abstractmethod
    def fit(self, hist: np.ndarray) -> "BaseForecaster":
        ...

    @abstractmethod
    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def get_feature_importance(self) -> dict[str, dict[str, float]]:
        ...

    # ---- 도우미 ----
    def _normalize(self, values: np.ndarray) -> dict[str, float]:
        """변수별 영향력을 합이 1 이 되게 바꿉니다."""
        v = np.clip(np.asarray(values, dtype=float), 0, None)
        total = v.sum()
        v = v / total if total > 0 else np.zeros_like(v)
        return {n: float(x) for n, x in zip(self.feature_names, v)}

    def _importance(self, per_horizon: np.ndarray) -> dict[str, dict[str, float]]:
        """per_horizon: (H, F) 영향력 -> D+1 과 D+H 만 뽑아 돌려줍니다."""
        return {"h1": self._normalize(per_horizon[0]), f"h{self.horizon}": self._normalize(per_horizon[-1])}

    @staticmethod
    def monotone(q: np.ndarray) -> np.ndarray:
        """분위수가 뒤집히지 않게 정렬합니다 (q05 <= q10 <= q50 <= q90 <= q95)."""
        return np.sort(q, axis=-1)
