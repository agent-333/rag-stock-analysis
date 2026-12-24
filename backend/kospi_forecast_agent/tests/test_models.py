"""모든 모델의 출력 모양 (N, H, 5), 분위수 단조성, 누수 없음 검증. 패키지가 없는 모델은 건너뜁니다."""
import numpy as np
import pytest

from src.data.loader import load_config
from src.data.splitter import history
from src.models.aci import aci_adjust
from src.models.registry import available_models

CFG = load_config()
MODELS, SKIPPED = available_models(CFG)
H = CFG["horizon"]
NAMES = [f"x{i}" for i in range(7)]


def synthetic(n: int = 420, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.02, size=(n, 7))
    m[1:, 0] += 0.3 * m[:-1, 1]  # 변수 1 이 타겟을 하루 앞섭니다
    return m


def make(key: str, lookback: int = 30):
    return MODELS[key](lookback, CFG["horizon"], CFG["quantiles"], NAMES, max_samples=300, seed=1, epochs=2, batch_size=64)


@pytest.mark.parametrize("key", sorted(MODELS))
def test_shape_and_monotonic_quantiles(key):
    m = synthetic()
    model = make(key).fit(history(m, 380))
    windows = np.stack([m[t - 29: t + 1] for t in range(381, 386)])
    q = model.predict_quantiles(windows)
    assert q.shape == (5, H, 5)
    assert np.isfinite(q).all()
    assert np.all(np.diff(q, axis=-1) >= -1e-12)  # q05 <= q10 <= q50 <= q90 <= q95
    imp = model.get_feature_importance()
    assert set(imp) == {"h1", f"h{H}"} and all(len(v) == 7 for v in imp.values())


@pytest.mark.parametrize("key", [k for k in ("var", "ridge", "lgbm") if k in MODELS])
def test_future_rows_do_not_change_fit(key):
    m = synthetic()
    m2 = m.copy()
    m2[381:] *= 50.0  # 예측 시점 이후만 바꿉니다
    w = m[351:381][None]
    a = make(key).fit(history(m, 380)).predict_quantiles(w)
    b = make(key).fit(history(m2, 380)).predict_quantiles(w)
    assert np.array_equal(a, b)


def test_aci_uses_only_realized_outcomes():
    rng = np.random.default_rng(3)
    n, h = 120, 7
    y = rng.normal(0, 1, n)
    lo, hi = np.full(n, -0.5), np.full(n, 0.5)
    lo1, hi1 = aci_adjust(lo, hi, y, h, 0.9, 0.02, 120, 10)
    y2 = y.copy()
    y2[60:] += 100.0  # 60 번째 이후의 실제값을 바꾸면, 60+h 번째 이전의 구간은 그대로여야 합니다.
    lo2, hi2 = aci_adjust(lo, hi, y2, h, 0.9, 0.02, 120, 10)
    assert np.array_equal(lo1[:60 + h], lo2[:60 + h]) and np.array_equal(hi1[:60 + h], hi2[:60 + h])
    assert not np.array_equal(hi1[60 + h:], hi2[60 + h:])
    assert np.mean((y[30:] >= lo1[30:]) & (y[30:] <= hi1[30:])) > 0.8  # 좁게 시작한 구간이 넓어져 목표에 가까워짐


def test_unavailable_models_are_reported_not_fatal():
    for key, reason in SKIPPED.items():
        assert "pip install" in reason
