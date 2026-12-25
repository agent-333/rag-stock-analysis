"""예상 EPS 블록(fin/forward_block.py) 시험.

앞쪽은 작은 가짜 자료로 규칙을 확인하고, 뒤쪽은 캐시(fin.extract forward)가 있어야 돈다.
실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_forward_block.py -q
"""
from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import pytest

from fin import forward_block as fwd

DAYS = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-01-05", periods=90)]


def _obs(x, lbase=None, skip=()):
    """기준일 DAYS[i]의 값이 다음 거래일 세션에 쓸 수 있게 되는 관측. skip에 든 위치는 리포트가 없던 날."""
    n = len(x)
    lbase = [0.0] * n if lbase is None else lbase
    rows = [(DAYS[i + 1], DAYS[i], x[i], lbase[i]) for i in range(n) if i not in skip]
    return pd.DataFrame(rows, columns=["session", "basis", "x", "lbase"])


# ------------------------------------------------------------------ 기준 연도 이익이 바뀐 날
def test_base_year_change_is_removed_from_the_index():
    """EPS 증가율이 +6% 뛰었는데 역산 EPS는 그대로면 기준(전년 이익)이 바뀐 것이다. 수정으로 세지 않는다."""
    x = np.array([0.50] * 10 + [0.56] * 10)
    lbase = np.array([5.60] * 10 + [5.54] * 10)            # 역산 EPS − 증가율 = 전년 이익(로그)
    c, breaks = fwd.log_eps_index(x, lbase)
    assert breaks == [10]
    assert abs(c[19] - c[9]) < 1e-9                         # 예상 EPS는 그대로


def test_first_disagreeing_observation_is_held_until_the_next_one_confirms():
    x = np.array([0.50] * 10 + [0.56])
    lbase = np.array([5.60] * 10 + [5.54])
    c, breaks = fwd.log_eps_index(x, lbase)
    assert math.isnan(c[10]) and breaks == []               # 아직 기준 변경인지 역산값 오류인지 모른다
    c2, breaks2 = fwd.log_eps_index(np.append(x, 0.56), np.append(lbase, 0.54 + 5.0))
    assert breaks2 == [10] and not math.isnan(c2[10])


def test_single_outlier_of_implied_eps_does_not_shift_the_index():
    """역산 EPS만 하루 3.5% 튀면(반올림·시점 어긋남) 정밀 값(증가율)을 그대로 쓴다."""
    x = np.linspace(0.50, 0.59, 10)
    lbase = np.array([5.60] * 10)
    lbase[5] += 0.035
    c, breaks = fwd.log_eps_index(x, lbase)
    assert breaks == []
    assert np.allclose(np.diff(c), 0.01)


def test_real_revision_keeps_the_index_moving():
    """증가율과 역산 EPS가 같이 뛰면 진짜 수정이다."""
    x = np.array([0.50] * 5 + [0.64] * 5)
    c, breaks = fwd.log_eps_index(x, np.array([5.60] * 10))
    assert breaks == [] and c[9] - c[0] == pytest.approx(0.14)


# ------------------------------------------------------------------ 수정 폭 칸
def test_revision_windows_follow_basis_dates():
    x = 0.01 * np.arange(70)                                # 거래일마다 +1%
    f = fwd.features(DAYS[:72], _obs(x))
    s = DAYS[70]                                            # 기준일 DAYS[69] 값이 이 세션에 쓰인다
    assert f.loc[s, "rev_1w"] == pytest.approx(0.05)
    assert f.loc[s, "rev_1m"] == pytest.approx(0.20)
    assert f.loc[s, "rev_3m"] == pytest.approx(0.60)
    assert f.loc[s, "rev_1w_abs"] == pytest.approx(0.05) and f.loc[s, "rev_1m_abs"] == pytest.approx(0.20)
    assert f.loc[s, "age"] == 1 and f.loc[s, "new"] == 1


def test_absolute_columns_ignore_direction():
    x = -0.01 * np.arange(30)
    f = fwd.features(DAYS[:32], _obs(x))
    s = DAYS[30]
    assert f.loc[s, "rev_1w"] == pytest.approx(-0.05) and f.loc[s, "rev_1w_abs"] == pytest.approx(0.05)


def test_session_without_new_report_keeps_values_and_ages():
    """리포트가 없던 날을 0으로 찍지 않는다. 앞 값의 수정 폭을 그대로 두고 나이만 늘린다."""
    x = 0.01 * np.arange(30)
    f = fwd.features(DAYS[:32], _obs(x, skip={25, 26}))
    a, b, c = DAYS[25], DAYS[26], DAYS[27]                  # 기준일 24까지 → 세션 25. 26·27 세션에는 새 값 없음
    assert f.loc[a, "new"] == 1 and f.loc[a, "age"] == 1
    assert f.loc[b, "new"] == 0 and f.loc[b, "age"] == 2 and f.loc[c, "age"] == 3
    assert f.loc[b, "rev_1w"] == pytest.approx(f.loc[a, "rev_1w"]) and f.loc[c, "rev_1w"] == pytest.approx(0.05)
    d = DAYS[28]                                            # 기준일 27 값이 들어옴: 5거래일 전 기준일 22와 비교
    assert f.loc[d, "new"] == 1 and f.loc[d, "rev_1w"] == pytest.approx(0.05)


def test_reference_older_than_slack_gives_missing_value():
    """비교할 과거 값이 창보다 3거래일 넘게 오래됐으면 수정 폭을 비운다(창이 늘어난 값을 내지 않는다)."""
    x = 0.01 * np.arange(30)
    f = fwd.features(DAYS[:32], _obs(x, skip=set(range(15, 25))))
    s = DAYS[26]                                            # 기준일 25: 5거래일 전(20)부터 3일 더 거슬러도(17) 값이 없다
    assert math.isnan(f.loc[s, "rev_1w"])


def test_revision_change_is_this_week_minus_last_week():
    x = np.concatenate([0.01 * np.arange(10), 0.09 + 0.03 * np.arange(1, 11)])   # +1%/일 → +3%/일
    f = fwd.features(DAYS[:22], _obs(x))
    s = DAYS[20]                                            # 기준일 19: 이번 주 +15%, 지난주(기준일 14) +11%... 아래 계산
    this_week = x[19] - x[14]
    last_week = x[14] - x[9]
    assert f.loc[s, "rev_1w_chg"] == pytest.approx(this_week - last_week)


def test_revision_columns_are_missing_before_enough_history():
    x = 0.01 * np.arange(10)
    f = fwd.features(DAYS[:12], _obs(x))
    assert math.isnan(f.loc[DAYS[3], "rev_1w"]) and not math.isnan(f.loc[DAYS[6], "rev_1w"])
    assert math.isnan(f.loc[DAYS[10], "rev_1m"]) and math.isnan(f.loc[DAYS[10], "rev_1w_chg"])
    assert math.isnan(f.loc[DAYS[0 + 1], "age"]) is False    # 첫 값이 들어온 세션부터 나이는 있다


def test_base_change_does_not_appear_in_revision_columns():
    x = np.concatenate([0.50 + 0.001 * np.arange(20), 0.56 + 0.001 * np.arange(20, 40)])
    lbase = np.array([5.60] * 20 + [5.54] * 20)
    f = fwd.features(DAYS[:42], _obs(x, lbase))
    held, confirmed = DAYS[21], DAYS[22]                    # 기준일 20(첫 어긋남)·21(확인)
    assert f.loc[held, "new"] == 0 and f.loc[held, "age"] == 2                 # 확인 전에는 앞 값을 쓴다
    assert f.loc[confirmed, "rev_1w"] == pytest.approx(0.005, abs=1e-9)        # +6%가 수정으로 들어오지 않는다
    assert f.loc[DAYS[40], "rev_1m"] == pytest.approx(0.020, abs=1e-9)


# ------------------------------------------------------------------ 큰 회사 발표 뒤 변화
def _events(rows):
    return pd.DataFrame(rows, columns=["ann_dt", "t1"])


def test_announcement_window_spans_three_trading_days_after_announcement():
    x = np.zeros(30)
    x[11:] += 0.08                                          # 발표일(DAYS[10]) 다음 날 +8%
    x[13:] += 0.02                                          # 발표 3거래일 뒤 +2%
    x[15:] += 0.05                                          # 창 밖
    f = fwd.features(DAYS[:32], _obs(x), events=_events([(DAYS[10], DAYS[10])]))
    assert math.isnan(f.loc[DAYS[10], "rev_ann3d"])                    # 발표 전
    assert f.loc[DAYS[11], "rev_ann3d"] == pytest.approx(0.0)          # 발표일 기준 값까지: 아직 안 고쳐짐
    assert f.loc[DAYS[12], "rev_ann3d"] == pytest.approx(0.08)         # 기준일 11까지
    assert f.loc[DAYS[14], "rev_ann3d"] == pytest.approx(0.10)         # 기준일 13 = 발표 + 3거래일
    assert f.loc[DAYS[20], "rev_ann3d"] == pytest.approx(0.10)         # 창이 끝난 뒤에는 고정


def test_announcement_window_moves_to_the_latest_event():
    x = np.zeros(40)
    x[11:] += 0.08
    x[26:] += 0.03
    ev = _events([(DAYS[10], DAYS[10]), (DAYS[25], DAYS[25])])
    f = fwd.features(DAYS[:42], _obs(x), events=ev)
    assert f.loc[DAYS[24], "rev_ann3d"] == pytest.approx(0.08)
    assert f.loc[DAYS[30], "rev_ann3d"] == pytest.approx(0.03)


# ------------------------------------------------------------------ 캐시 필요
needs_cache = pytest.mark.skipif(not (fwd.CACHE / "fwd_ibks.json").exists(), reason="예상 EPS 캐시 없음: python -m fin.extract forward")


@pytest.fixture(scope="module")
def built():
    return fwd.build()


@needs_cache
def test_only_base_change_of_2026_is_the_fiscal_2025_actuals_switch(built):
    """EPS 증가율이 121.0 → 135.7로 뛴 2026-04-01(기준일): 2025년 이익이 확정치로 바뀐 날."""
    _, info = built
    assert info["base_changes"] == ["20260401"]


@needs_cache
def test_base_change_day_is_not_a_revision(built):
    tab, _ = built
    naive = math.log(1 + 1.357) - math.log(1 + 1.210)       # 증가율만 보면 +6.4%
    week = tab.loc["20260407", "rev_1w"]                    # 기준일 4/03, 비교 기준일 3/27
    assert naive > 0.06 and 0.0 < week < 0.045              # 역산 EPS로 본 같은 구간 변화는 +2% 안팎


@needs_cache
def test_samsung_q1_announcement_window(built):
    """삼성전자 1분기 잠정실적(4/7) 전날 기준 증가율 145.7 → 3거래일 뒤(4/10) 180.1."""
    tab, _ = built
    want = math.log(1 + 1.801) - math.log(1 + 1.457)
    assert tab.loc["20260415", "rev_ann3d"] == pytest.approx(want, abs=1e-6)


@needs_cache
def test_sessions_match_disclosure_block(built):
    tab, _ = built
    assert tab.index[0] == "20260102" and tab.index[-1] == "20261201" and len(tab) == 224
    assert (tab.index > tab["asof"]).all()


@needs_cache
def test_truncation_invariance_random_20(built):
    tab, _ = built
    random.seed(11)
    for s in random.sample(list(tab.index[10:]), 20):
        cut, _ = fwd.build(until=tab.loc[s, "asof"], last_session=s)
        a, b = cut.loc[s, list(fwd.COLUMNS)], tab.loc[s, list(fwd.COLUMNS)]
        assert ((a - b).abs().fillna(0) < 1e-12).all() and (a.isna() == b.isna()).all(), s
