"""미래 정보 누출이 없는지 검증."""
import numpy as np

from src.data.splitter import history, last_window, make_samples, rolling_plan


def test_samples_never_use_rows_after_t():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(300, 7))
    t, lookback, h = 200, 30, 7
    x, y = make_samples(history(m, t), lookback, h)
    # 마지막 표본: 입력 창은 t-h 에서 끝나고 정답은 t 에서 끝납니다.
    assert np.array_equal(x[-1], m[t - h - lookback + 1: t - h + 1])
    assert np.isclose(y[-1, -1], m[t - h + 1: t + 1, 0].sum())
    assert np.isclose(y[-1, 0], m[t - h + 1, 0])
    # 미래(t+1 이후)를 바꿔도 학습 표본과 예측 입력은 그대로여야 합니다.
    m2 = m.copy()
    m2[t + 1:] += 100.0
    x2, y2 = make_samples(history(m2, t), lookback, h)
    assert np.array_equal(x, x2) and np.array_equal(y, y2)
    assert np.array_equal(last_window(history(m, t), lookback), last_window(history(m2, t), lookback))


def test_rolling_plan_is_daily_and_has_targets():
    plan = rolling_plan(n_rows=1000, horizon=7, n_test=250, warmup=40)
    assert len(plan.origins) == 297 and len(plan.test_origins) == 250 and plan.n_holdout == 7
    assert np.all(np.diff(plan.origins) == 1)  # 하루씩 전진
    assert plan.test_origins[-1] + 7 == 999  # 마지막 평가 예측의 D+7 정답이 자료 안에 있음


def test_rolling_plan_holds_out_the_tail():
    # 마지막 평가 시점을 정하면, 그 뒤부터 자료 끝까지는 평가에 쓰지 않는 holdout 시점입니다.
    plan = rolling_plan(n_rows=1000, horizon=10, n_test=250, warmup=40, last_test=950)
    assert plan.test_origins[-1] == 950 and len(plan.test_origins) == 250
    assert plan.origins[-1] == 999 and plan.n_holdout == 49
    assert plan.origins[0] == 950 - 290 + 1


def test_external_feature_uses_only_earlier_dates(tmp_path):
    import pandas as pd

    from src.data.loader import external_feature

    us = pd.DataFrame({"date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]),
                       "close": [100.0, 110.0, 121.0, 133.1]})
    path = tmp_path / "us.csv"
    us.to_csv(path, index=False)
    kr = pd.Series(pd.to_datetime(["2026-01-06", "2026-01-07", "2026-01-09"]))
    out = external_feature(kr, {"file": str(path), "source": "close"})
    # 1/7 한국 거래일에는 1/6 미국 종가까지만(1/5 -> 1/6), 1/9 에는 1/8 까지(1/6 -> 1/8, 이틀 치)
    assert np.isnan(out[0]) and np.isclose(out[1], np.log(1.1)) and np.isclose(out[2], np.log(1.21))
    us2 = us.copy()
    us2.loc[us2.date >= "2026-01-07", "close"] *= 5  # 1/7 이후 미국 값을 바꿔도 1/7 한국 거래일의 값은 그대로
    us2.to_csv(path, index=False)
    assert np.isclose(external_feature(kr, {"file": str(path), "source": "close"})[1], np.log(1.1))


def test_ensemble_weights_use_only_realized_outcomes():
    from src.models.ensemble import crps_boa

    rng = np.random.default_rng(5)
    n, h, q = 150, 10, np.array([0.05, 0.10, 0.50, 0.90, 0.95])
    y = rng.normal(0, 1, n)
    good = np.quantile(rng.normal(0, 1, 5000), q)[None, None, :].repeat(n, 0)       # 잘 맞는 전문가
    bad = good + 3.0                                                                  # 치우친 전문가
    experts = np.concatenate([good, bad], axis=1)
    c1, w1 = crps_boa(experts, y, h, q)
    y2 = y.copy()
    y2[80:] += 50.0  # 80 번째 이후의 실제값을 바꾸면, 80+h 번째 이전의 결합 예측은 그대로여야 합니다.
    c2, w2 = crps_boa(experts, y2, h, q)
    assert np.array_equal(c1[:80 + h], c2[:80 + h]) and not np.array_equal(c1[80 + h:], c2[80 + h:])
    assert np.allclose(w1.sum(axis=1), 1.0)
    assert w1[-1, 0].mean() > 0.75  # 잘 맞는 전문가 쪽으로 가중치가 옮겨 갑니다 (h=10 은 학습 속도를 1/10 로 줄여 천천히 옮김)


def test_max_samples_keeps_most_recent():
    m = np.arange(200 * 2, dtype=float).reshape(200, 2)
    x, _ = make_samples(m, 30, 7, max_samples=50)
    full, _ = make_samples(m, 30, 7)
    assert len(x) == 50 and np.array_equal(x, full[-50:])
