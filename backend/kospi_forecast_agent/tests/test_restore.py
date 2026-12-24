"""로그수익률 변환과 원지수 복원 검증."""
import numpy as np

from src.data.transforms import cumulative_future_returns, log_returns, restore_index


def test_restore_is_exact():
    rng = np.random.default_rng(0)
    close = 2500 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    ret = log_returns(close)
    cum = cumulative_future_returns(ret, 7)
    t = np.arange(1, len(close) - 7)
    restored = restore_index(close[t], cum[t])  # (N, 7)
    actual = np.stack([close[t + h] for h in range(1, 8)], axis=1)
    assert np.max(np.abs(restored - actual) / actual) < 1e-12


def test_cumulative_returns_have_no_future_at_the_end():
    ret = log_returns(np.linspace(100, 200, 50))
    cum = cumulative_future_returns(ret, 7)
    assert np.isnan(cum[-1]).all() and np.isnan(cum[-7, -1]) and not np.isnan(cum[-8]).any()


def test_restore_broadcasts_quantiles():
    base = np.array([100.0, 200.0])
    q = np.zeros((2, 7, 5))
    q[..., -1] = np.log(1.1)
    out = restore_index(base, q)
    assert out.shape == (2, 7, 5) and np.isclose(out[1, 3, -1], 220.0) and np.isclose(out[0, 0, 0], 100.0)
