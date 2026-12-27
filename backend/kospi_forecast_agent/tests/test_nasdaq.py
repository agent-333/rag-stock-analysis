"""NASDAQ 예측: 검증·평가 구간 나누기와 미국 거래일 달력."""
import numpy as np
import pandas as pd

import nasdaq_config
import nasdaq_export
from src.data.splitter import rolling_plan


def test_folds_do_not_overlap_and_leave_a_gap():
    """검증과 평가는 겹치지 않고, 그 사이에 예측 기간(25일)만큼 떨어져 있어야 합니다 (검증의 정답이 평가 구간과 겹치지 않게)."""
    horizon = 25
    n_test = nasdaq_config.N_VALID + horizon + nasdaq_config.N_TEST
    plan = rolling_plan(2400, horizon, n_test, nasdaq_config.WARMUP, last_test=2300)
    f = nasdaq_config.folds(plan)
    assert len(f["valid"]) == nasdaq_config.N_VALID and len(f["test"]) == nasdaq_config.N_TEST
    assert f["valid"][-1] + horizon < f["test"][0]            # 검증의 마지막 정답 날짜 < 평가의 첫 예측 시점
    assert f["test"][-1] == 2300
    assert f["valid"][0] == plan.origins[0] + nasdaq_config.WARMUP


def test_us_trading_days_skip_weekends_and_holidays():
    """자료가 끝난 뒤의 달력에는 주말과 미국 휴장일이 없어야 합니다."""
    close = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-08", "2026-12-09"]))
    days = nasdaq_export.us_trading_days(close, extra=40)
    assert len(days) == 42 and days.is_monotonic_increasing and days.is_unique
    assert (days.day_of_week < 5).all()
    assert not days.isin(pd.to_datetime(nasdaq_export.US_HOLIDAYS)).any()
    assert days[2] == pd.Timestamp("2026-12-10")
    assert pd.Timestamp("2026-12-24") in days and pd.Timestamp("2026-12-28") in days


def test_export_check_accepts_the_agreed_format_and_rejects_a_broken_one(capsys):
    """양식 점검: 약속한 열·h 1~10·분위수 순서면 통과, 분위수 순서가 뒤집히면 실패."""
    cols = nasdaq_export.ef.COLUMNS
    rows = [{"base_date": "2026-12-09", "h": h, "target_date": f"2026-12-{9 + h:02d}", "q05": 90.0, "q10": 95.0, "q50": 100.0, "q90": 105.0,
             "q95": 110.0, "model": "m", "garch_vol": 20.0, "p_high": 0.5} for h in range(1, 11)]
    good = pd.DataFrame(rows)[cols]
    assert nasdaq_export.check(good)
    bad = good.copy()
    bad.loc[0, "q05"] = 999.0
    assert not nasdaq_export.check(bad)
    assert np.isfinite(good[nasdaq_export.ef.QS].to_numpy()).all()
