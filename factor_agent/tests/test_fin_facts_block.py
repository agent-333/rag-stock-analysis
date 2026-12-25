"""회사 사실 블록(fin/facts_block.py) 시험.

앞쪽은 작은 가짜 자료로 규칙을 확인하고, 뒤쪽은 캐시(fin.extract disclosure)가 있어야 돈다.
실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_facts_block.py -q
"""
from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import pytest

from fin import facts_block as fct

DAYS = ["20260330", "20260331", "20260401", "20260402", "20260403", "20260406", "20260407"]
CAPS = pd.DataFrame({"A": 50.0, "B": 30.0, "C": 10.0, "D": 6.0, "E": 3.0, "F": 1.0}, index=DAYS)   # 상위 2사 = A, B. 나머지 시총 20
COLS = ["code", "quarter", "filed", "src", "revenue", "revenue_py", "op", "op_py", "ni", "ni_py", "ni_owner", "ni_owner_py"]
N = np.nan
S = "20260402"


def _f(rows):
    return pd.DataFrame(rows, columns=COLS)


#        code  분기      접수       종류      매출  작년   영업  작년  순이익 작년 지배 작년
FOUR = [("C", "2026Q1", "20260401", "prelim", 1000, 800, 150, 100, 100, 10, 30, 20),    # 영업↑ 순이익↑ (지배주주 기준)
        ("D", "2026Q1", "20260401", "prelim", 500, 500, 30, 100, 5, 10, N, N),          # 영업↓ 순이익↓ (전체 기준)
        ("E", "2026Q1", "20260401", "prelim", 100, 100, 20, 10, 1, 5, N, N),            # 영업↑ 순이익↓
        ("F", "2026Q1", "20260401", "prelim", 50, 40, -5, 10, 4, 2, N, N)]              # 영업 적자전환, 순이익↑


def test_only_filings_before_session_date_are_used():
    f = fct.features(DAYS, _f([("C", "2026Q1", "20260402", "prelim", 1000, 800, 150, 100, 100, 10, 30, 20)]), CAPS, financial=set())
    assert f.loc["20260402", "cov_ex2"] == 0 and math.isnan(f.loc["20260402", "ni_yoy_ex2"])      # 당일 공시는 아직 모른다
    assert f.loc["20260403", "cov_ex2"] == pytest.approx(0.5)


def test_net_income_growth_is_a_sum_and_uses_owner_share_when_given():
    f = fct.features(DAYS, _f(FOUR), CAPS, financial=set())
    assert f.loc[S, "ni_yoy_ex2"] == pytest.approx(40 / 37 - 1)          # C는 지배주주 30/20, 나머지는 전체 순이익
    assert f.loc[S, "ni_op_gap_ex2"] == pytest.approx(40 / 37 - 195 / 220)   # 같은 회사들의 영업이익 증가율과의 차이
    assert f.loc[S, "cov_ex2"] == pytest.approx(1.0) and f.loc[S, "cov_ni_ex2"] == pytest.approx(1.0)


def test_shares_are_cap_weighted_among_reporting_companies():
    f = fct.features(DAYS, _f(FOUR), CAPS, financial=set())
    assert f.loc[S, "ni_up_ex2"] == pytest.approx(11 / 20)               # C(10)와 F(1)의 순이익이 늘었다
    assert f.loc[S, "split_up_dn_ex2"] == pytest.approx(3 / 20)          # E: 영업↑ 순이익↓
    assert f.loc[S, "split_dn_up_ex2"] == pytest.approx(1 / 20)          # F: 영업↓ 순이익↑
    assert f.loc[S, "loss_ex2"] == pytest.approx(1 / 20)                 # F만 영업적자


def test_revenue_and_margin_leave_out_financial_companies():
    f = fct.features(DAYS, _f(FOUR), CAPS, financial=set())
    assert f.loc[S, "rev_yoy_ex2"] == pytest.approx(1650 / 1440 - 1)
    assert f.loc[S, "margin_chg_ex2"] == pytest.approx(195 / 1650 - 220 / 1440)
    g = fct.features(DAYS, _f(FOUR), CAPS, financial={"D"})
    assert g.loc[S, "rev_yoy_ex2"] == pytest.approx(1150 / 940 - 1)
    assert g.loc[S, "margin_chg_ex2"] == pytest.approx(165 / 1150 - 120 / 940)
    assert g.loc[S, "ni_yoy_ex2"] == pytest.approx(40 / 37 - 1)          # 순이익 칸에는 금융사도 들어간다


def test_values_are_blank_until_a_tenth_of_the_rest_has_reported():
    f = fct.features(DAYS, _f(FOUR[3:]), CAPS, financial=set())           # F만 발표: 나머지 시총의 5%
    assert f.loc[S, "cov_ex2"] == pytest.approx(0.05)
    for c in ("ni_yoy_ex2", "ni_op_gap_ex2", "ni_up_ex2", "split_up_dn_ex2", "split_dn_up_ex2", "loss_ex2", "rev_yoy_ex2", "margin_chg_ex2"):
        assert math.isnan(f.loc[S, c]), c


def test_company_without_net_income_is_left_out_of_net_income_columns_only():
    rows = [("C", "2026Q1", "20260401", "prelim", 1000, 800, 150, 100, N, N, N, N), *FOUR[1:]]
    f = fct.features(DAYS, _f(rows), CAPS, financial=set())
    assert f.loc[S, "cov_ex2"] == pytest.approx(1.0) and f.loc[S, "cov_ni_ex2"] == pytest.approx(0.5)
    assert f.loc[S, "ni_yoy_ex2"] == pytest.approx(10 / 17 - 1)          # D 5/10, E 1/5, F 4/2
    assert f.loc[S, "ni_op_gap_ex2"] == pytest.approx(10 / 17 - 45 / 120)    # 영업이익도 같은 세 회사만
    assert f.loc[S, "rev_yoy_ex2"] == pytest.approx(1650 / 1440 - 1)     # 매출 칸에는 C가 들어간다


def test_top_two_never_enter_and_excluded_company_is_dropped():
    big = ("A", "2026Q1", "20260401", "prelim", 9e6, 1e6, 9e5, 1e5, 9e5, 1e5, N, N)
    f = fct.features(DAYS, _f([big, *FOUR]), CAPS, financial=set())
    assert f.loc[S, "ni_yoy_ex2"] == pytest.approx(40 / 37 - 1)
    g = fct.features(DAYS, _f(FOUR), CAPS, financial=set(), exclude={"E"})
    assert g.loc[S, "split_up_dn_ex2"] == 0 and g.loc[S, "ni_up_ex2"] == pytest.approx(11 / 17)


def test_net_income_carrier_is_left_out_of_net_income_columns_only():
    """순이익에 상위 2사 이익의 지분 몫이 들어가는 회사(SK 유형)는 순이익 칸에서만 뺀다."""
    f = fct.features(DAYS, _f(FOUR), CAPS, financial=set(), exclude_ni={"E"})
    assert f.loc[S, "ni_yoy_ex2"] == pytest.approx(39 / 32 - 1)          # C 30/20, D 5/10, F 4/2
    assert f.loc[S, "split_up_dn_ex2"] == 0 and f.loc[S, "cov_ni_ex2"] == pytest.approx(17 / 20)
    assert f.loc[S, "rev_yoy_ex2"] == pytest.approx(1650 / 1440 - 1) and f.loc[S, "cov_ex2"] == pytest.approx(1.0)


def test_sk_is_left_out_of_net_income_columns_by_default():
    assert "034730" in fct.PARAMS["exclude_ni"] and "402340" in fct.PARAMS["exclude"]


def test_later_filing_replaces_earlier_one():
    rows = [("C", "2026Q1", "20260331", "prelim", 1000, 800, 150, 100, N, N, N, N),
            ("C", "2026Q1", "20260402", "regular", 1000, 800, 150, 100, 100, 10, 30, 20)]
    f = fct.features(DAYS, _f(rows), CAPS, financial=set())
    assert f.loc["20260402", "cov_ni_ex2"] == 0 and math.isnan(f.loc["20260402", "ni_yoy_ex2"])
    assert f.loc["20260403", "ni_yoy_ex2"] == pytest.approx(0.5)


def test_growth_is_blank_when_last_year_sum_is_not_positive():
    rows = [("C", "2026Q1", "20260401", "prelim", 1000, 800, 150, 100, 30, -50, N, N)]
    f = fct.features(DAYS, _f(rows), CAPS, financial=set())
    assert math.isnan(f.loc[S, "ni_yoy_ex2"]) and math.isnan(f.loc[S, "ni_op_gap_ex2"])
    assert f.loc[S, "ni_up_ex2"] == pytest.approx(1.0)                   # 방향(흑자전환)은 정해진다


# ------------------------------------------------------------------ 캐시 필요
needs_cache = pytest.mark.skipif(not (fct.CACHE / "dis_filings.json").exists(), reason="공시 캐시 없음")


@pytest.fixture(scope="module")
def built():
    return fct.build()


@needs_cache
def test_sessions_match_other_blocks(built):
    tab, _ = built
    assert tab.index[0] == "20260102" and tab.index[-1] == "20261201" and len(tab) == 224


@needs_cache
def test_shares_and_coverage_stay_in_range(built):
    tab, _ = built
    for c in ("ni_up_ex2", "split_up_dn_ex2", "split_dn_up_ex2", "loss_ex2", "cov_ex2", "cov_ni_ex2"):
        v = tab[c].dropna()
        assert ((v >= 0) & (v <= 1 + 1e-9)).all(), c
    assert (tab.cov_ni_ex2 <= tab.cov_ex2 + 1e-9).all()
    assert tab.cov_ex2.notna().all()


@needs_cache
def test_coverage_is_nearly_complete_at_season_end(built):
    tab, _ = built
    for d in ("20260331", "20260630", "20260930", "20261201"):
        assert tab.loc[d, "cov_ex2"] > 0.9, d


@needs_cache
def test_same_filings_as_earnings_block():
    """공시 선택(연결 우선, 단위 보호, 원화)은 실적 숫자 블록과 같은 표에서 나온다."""
    from fin import earnings_block as ern
    pairs, _, _ = ern._load_pairs(ern.CACHE)
    fil, _, _ = ern._load_filings(ern.CACHE)
    both = fil.dropna(subset=["op", "op_py"])
    assert len(both) == len(pairs) and (both[["code", "quarter", "filed", "src"]].values == pairs[["code", "quarter", "filed", "src"]].values).all()


@needs_cache
def test_truncation_invariance_random_20(built):
    """그날까지의 자료만으로 다시 계산해도 같은 값이 나온다."""
    tab, _ = built
    days = list(tab.index)
    rng = random.Random(7)
    for s in rng.sample(days[5:], 20):
        asof = tab.loc[s, "asof"]
        part, _ = fct.build(until=asof, last_session=s)
        a, b = part.loc[s, list(fct.COLUMNS)].astype(float), tab.loc[s, list(fct.COLUMNS)].astype(float)
        assert np.allclose(a.values, b.values, equal_nan=True), s
