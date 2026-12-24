"""시계열 파운데이션 모델(Chronos-3, TimesFM 3.0) 래퍼.

패키지가 없으면 ModelUnavailable 을 내고, 실험은 이 모델만 건너뛴 채 계속됩니다.
  pip install "chronos-forecasting>=3.0" "timesfm[torch]>=3.0"
처음 쓸 때 Hugging Face 에서 가중치를 내려받습니다 (chronos-3-small 311MB, timesfm-3.0 약 1.3GB).

두 모델 모두 재학습 없이(zero-shot) 씁니다.
- 넣는 값: 창의 시작을 100 으로 둔 지수 경로(양수)와, 같은 길이의 다른 변수들(과거 값만 아는 공변량).
- 받는 값: D+1~D+H 지수 수준의 분위수 -> 마지막 관측값으로 나눠 로그를 취해 누적 로그수익률 분위수로 바꿉니다.

주의
- TimesFM 3.0 가중치는 비상업·비운영 용도로만 쓸 수 있습니다(timesfm-non-commercial-license-v1.0).
- 두 모델이 미리 학습한 자료에 우리 평가 기간의 시장 자료가 들어 있었는지는 알 수 없습니다.
"""
from __future__ import annotations

import os

import numpy as np

from src.models.base import BaseForecaster, ModelUnavailable

# 모델 크기는 환경 변수로 바꿀 수 있습니다. 예: CHRONOS_MODEL=amazon/chronos-3-base
CHRONOS_MODEL = os.getenv("CHRONOS_MODEL", "amazon/chronos-3-small")
TIMESFM_MODEL = os.getenv("TIMESFM_MODEL", "google/timesfm-3.0-pytorch")
_LOADED: dict[str, object] = {}   # 한 번 읽은 모델은 실험 사이에 다시 읽지 않습니다


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class _ZeroShot(BaseForecaster):
    """재학습이 없는 모델 공통. 변수 영향력은 LOCO(공변량 하나의 정보를 지우고 예측이 얼마나 달라지는지)로 잽니다."""

    zero_shot = True  # 실행기가 여러 시점을 묶어 예측해도 된다는 표시

    def fit(self, hist: np.ndarray) -> "_ZeroShot":
        self.eval_windows_ = np.stack([hist[-self.lookback - k: len(hist) - k] for k in range(0, 60, 5)])
        return self

    @staticmethod
    def _level(windows: np.ndarray) -> np.ndarray:
        """타겟 로그수익률(첫 열)을 창 시작 = 100 인 지수 경로로 바꿉니다. (n, lookback)"""
        return (100.0 * np.exp(np.cumsum(windows[:, :, 0], axis=1))).astype(np.float32)

    def _to_log_return(self, level_q: np.ndarray, last: np.ndarray) -> np.ndarray:
        """지수 수준 분위수 (n, H, Q) -> 누적 로그수익률 분위수."""
        return self.monotone(np.log(np.clip(level_q, 1e-6, None) / last[:, None, None]))

    def get_feature_importance(self) -> dict:
        mid = len(self.quantiles) // 2
        base = self.predict_quantiles(self.eval_windows_)[:, :, mid]
        diffs = []
        for j in range(len(self.feature_names)):
            if j == 0:
                diffs.append(np.zeros(self.horizon))
                continue
            w = self.eval_windows_.copy()
            w[:, :, j] = w[:, :, j].mean()  # 공변량 j 의 정보를 지움
            diffs.append(np.abs(self.predict_quantiles(w)[:, :, mid] - base).mean(axis=0))
        return self._importance(np.stack(diffs, axis=1))


class Chronos3Forecaster(_ZeroShot):
    family, name = "chronos3", "Chronos-3"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            from chronos import Chronos3Pipeline
        except ImportError as exc:
            raise ModelUnavailable('chronos-forecasting 3.0 이상이 없습니다. 설치: pip install "chronos-forecasting>=3.0"') from exc
        if CHRONOS_MODEL not in _LOADED:
            _LOADED[CHRONOS_MODEL] = Chronos3Pipeline.from_pretrained(CHRONOS_MODEL, device_map=_device())
        self.pipe_ = _LOADED[CHRONOS_MODEL]

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        level = self._level(windows)
        inputs = [{"target": level[i],
                   "past_covariates": {n: windows[i, :, j].astype(np.float32) for j, n in enumerate(self.feature_names) if j > 0}}
                  for i in range(len(windows))]
        # cross_learning=False: 한 창의 예측이 같이 넣은 다른 창에 영향받지 않게 합니다.
        # clip_nonnegative, snap_integers: 수요 예측용 보정이라 지수에는 쓰지 않습니다.
        quantiles, _ = self.pipe_.predict_quantiles(
            inputs, prediction_length=self.horizon, quantile_levels=[float(q) for q in self.quantiles],
            cross_learning=False, clip_nonnegative=False, snap_integers=False)
        q = np.stack([np.asarray(x, dtype=float).reshape(-1, self.horizon, len(self.quantiles))[0] for x in quantiles])
        return self._to_log_return(q, level[:, -1])


class TimesFMForecaster(_ZeroShot):
    family, name = "timesfm", "TimesFM 3.0"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            from timesfm3 import TimesFM3Forecaster
        except ImportError as exc:
            raise ModelUnavailable('timesfm 3.0 이상이 없습니다. 설치: pip install "timesfm[torch]>=3.0"') from exc
        if TIMESFM_MODEL not in _LOADED:
            _LOADED[TIMESFM_MODEL] = TimesFM3Forecaster.from_pretrained(TIMESFM_MODEL, device=_device())
        self.model_ = _LOADED[TIMESFM_MODEL]

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        """TimesFM 은 10%~90% 분위수만 내놓습니다. 5% 와 95% 는 정규 근사로 넓힙니다."""
        level = self._level(windows)
        covs = [np.ascontiguousarray(windows[i, :, 1:].T, dtype=np.float32) for i in range(len(windows))]
        has_cov = windows.shape[2] > 1
        outs = list(self.model_.predict_batch(
            contexts=[level[i] for i in range(len(windows))], horizon=self.horizon,
            past_only_covariates=covs if has_cov else None, return_quantiles=True))
        q = np.stack([np.asarray(o.quantiles, dtype=float).reshape(-1, self.horizon, 9)[0] for o in outs])  # (n, H, 9): 10%..90%
        logq = np.log(np.clip(q, 1e-6, None) / level[:, -1][:, None, None])
        q10, q50, q90 = logq[:, :, 0], logq[:, :, 4], logq[:, :, 8]
        k = 1.6449 / 1.2816  # 정규분포에서 5% 와 10% 분위수의 비
        want = {0.05: q50 - k * (q50 - q10), 0.10: q10, 0.50: q50, 0.90: q90, 0.95: q50 + k * (q90 - q50)}
        out = np.stack([want[round(float(x), 2)] for x in self.quantiles], axis=-1)
        return self.monotone(out)
