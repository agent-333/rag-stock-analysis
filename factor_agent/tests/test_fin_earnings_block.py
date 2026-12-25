"""실적 숫자 블록(fin/earnings_block.py) 시험.

앞쪽은 작은 가짜 자료로 규칙을 확인하고, 뒤쪽은 캐시(fin.extract disclosure)가 있어야 돈다.
실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_earnings_block.py -q
"""
from __future__ import annotations

import math
import random

import pandas as pd
import pytest

from fin import earnings_block as ern

DAYS = ["20260330", "20260331", "20260401", "20260402", "20260403", "20260406", "20260407"]
CAPS = pd.DataFrame({"A": 50.0, "B": 30.0, "C": 10.0, "D": 6.0, "E": 3.0, "F": 1.0}, index=DAYS)   # 상위 2사 = A, B


def _pairs(rows):
    return pd.DataFrame(rows, columns=["code", "quarter", "filed", "op", "op_py", "src"])


PREV = [(c, "2025Q4", "20260210", op, py, "regular") for c, op, py in
        [("A", 300, 100), ("B", 200, 100), ("C", 110, 100), ("D", 50, 100), ("E", 100, 100), ("F", 10, 10)]]


def test_only_filings_before_session_date_enter_the_sum():
    f = ern.features(DAYS, _pairs(PREV + [("C", "2026Q1", "20260402", 150, 100, "prelim")]), CAPS)
    assert math.isnan(f.loc["20260402", "op_yoy_ex2"])                   # 당일 공시는 아직 모른다
    assert f.loc["20260403", "op_yoy_ex2"] == pytest.approx(0.5)


def test_total_and_ex_top2_growth_are_sums_not_averages():
    cur = [("A", "2026Q1", "20260401", 400, 100, "prelim"), ("C", "2026Q1", "20260401", 150, 100, "prelim"),
           ("D", "2026Q1", "20260401", 30, 100, "prelim")]
    f = ern.features(DAYS, _pairs(PREV + cur), CAPS)
    s = "20260402"
    assert f.loc[s, "op_yoy_all"] == pytest.approx(580 / 300 - 1)
    assert f.loc[s, "op_yoy_ex2"] == pytest.approx(180 / 200 - 1)        # A는 상위 2사라 뺀다
    assert f.loc[s, "cov_cap"] == pytest.approx(0.66)
    assert f.loc[s, "improved_ex2"] == pytest.approx(10 / 16)            # C(시총 10) 개선, D(6) 악화


def test_excluded_company_is_out_of_every_sum_and_of_coverage():
    """영업이익이 다른 상장사 이익의 지분 몫인 회사(SK스퀘어 유형)는 대상에서 통째로 뺀다."""
    cur = [("A", "2026Q1", "20260401", 400, 100, "prelim"), ("C", "2026Q1", "20260401", 150, 100, "prelim"),
           ("D", "2026Q1", "20260401", 30, 100, "prelim"), ("E", "2026Q1", "20260401", 9000, 100, "regular")]
    f = ern.features(DAYS, _pairs(PREV + cur), CAPS, exclude={"E"})
    s = "20260402"
    assert f.loc[s, "op_yoy_all"] == pytest.approx(580 / 300 - 1)        # E의 9000은 들어가지 않는다
    assert f.loc[s, "op_yoy_ex2"] == pytest.approx(180 / 200 - 1)
    assert f.loc[s, "cov_cap"] == pytest.approx(66 / 97)                 # 분모에서도 E(시총 3)를 뺀다
    assert f.loc[s, "prev_op_yoy_ex2"] == pytest.approx(170 / 210 - 1)   # 직전 분기도 같은 대상: C 110/100, D 50/100, F 10/10
    g = ern.features(DAYS, _pairs(PREV + cur), CAPS, exclude=set())
    assert g.loc[s, "op_yoy_ex2"] == pytest.approx(9180 / 300 - 1)


def test_sk_square_is_excluded_by_default():
    assert "402340" in ern.PARAMS["exclude"]


def test_ex_top2_is_missing_until_enough_of_the_rest_has_reported():
    f = ern.features(DAYS, _pairs(PREV + [("F", "2026Q1", "20260401", 20, 10, "prelim")]), CAPS)
    assert math.isnan(f.loc["20260402", "op_yoy_ex2"])                   # 나머지 시총 20 중 1(5%)뿐
    assert f.loc["20260402", "cov_cap"] == pytest.approx(0.01)


def test_regular_report_replaces_prelim_once_filed():
    cur = [("C", "2026Q1", "20260401", 150, 100, "prelim"), ("C", "2026Q1", "20260403", 140, 100, "regular")]
    f = ern.features(DAYS, _pairs(PREV + cur), CAPS)
    assert f.loc["20260403", "op_yoy_ex2"] == pytest.approx(0.5)
    assert f.loc["20260406", "op_yoy_ex2"] == pytest.approx(0.4)


def test_change_compares_same_companies_with_previous_quarter():
    cur = [("C", "2026Q1", "20260401", 150, 100, "prelim"), ("D", "2026Q1", "20260401", 30, 100, "prelim")]
    f = ern.features(DAYS, _pairs(PREV + cur), CAPS)
    now = 180 / 200 - 1
    before = (110 + 50) / 200 - 1                                        # 같은 두 회사의 직전 분기
    assert f.loc["20260402", "op_yoy_ex2_chg"] == pytest.approx(now - before)


def test_previous_quarter_final_values_are_always_available():
    f = ern.features(DAYS, _pairs(PREV), CAPS)
    s = "20260401"
    assert f.loc[s, "prev_op_yoy_all"] == pytest.approx(770 / 510 - 1)
    assert f.loc[s, "prev_op_yoy_ex2"] == pytest.approx(270 / 310 - 1)
    assert math.isnan(f.loc[s, "op_yoy_all"]) and f.loc[s, "cov_cap"] == 0.0


def test_growth_is_missing_when_last_year_sum_is_not_positive():
    cur = [("C", "2026Q1", "20260401", 150, -100, "prelim"), ("D", "2026Q1", "20260401", 30, 50, "prelim")]
    f = ern.features(DAYS, _pairs(PREV + cur), CAPS)
    assert math.isnan(f.loc["20260402", "op_yoy_ex2"])                   # 작년 합계 −50: 증가율이 뜻이 없다


def test_prelim_far_from_last_years_reported_value_is_dropped():
    """잠정의 전년동기 값이 작년에 보고된 값과 5배 넘게 다르면 단위 오기로 보고 쓰지 않는다."""
    ref = pd.DataFrame([("C", "2025Q1", 100.0), ("D", "2025Q1", 100.0)], columns=["code", "quarter", "op"])
    raw = _pairs([("C", "2026Q1", "20260401", 15000, 10000, "prelim"), ("D", "2026Q1", "20260401", 30, 99, "prelim")])
    kept = ern.drop_unit_errors(raw, ref)
    assert list(kept.code) == ["D"]


# ------------------------------------------------------------------ 캐시 필요
needs_cache = pytest.mark.skipif(not (ern.CACHE / "dis_filings.json").exists(), reason="공시 캐시 없음")


@pytest.fixture(scope="module")
def built():
    return ern.build()


@needs_cache
def test_sessions_match_other_blocks(built):
    tab, _ = built
    assert tab.index[0] == "20260102" and tab.index[-1] == "20261201" and len(tab) == 224


@needs_cache
def test_samsung_and_hynix_are_the_excluded_two(built):
    _, info = built
    assert set(info["top2_last"]) == {"005930", "000660"}


@needs_cache
def test_known_unit_error_is_dropped(built):
    """CJ CGV 2025년 4분기 잠정은 억원 표기에 백만원 값이 들어가 100배다."""
    _, info = built
    assert ("079160", "2025Q4") in {(c, q) for c, q, _ in info["dropped_unit"]}


@needs_cache
def test_coverage_is_nearly_complete_at_season_end(built):
    tab, _ = built
    for s in ("20260331", "20260630", "20260930"):
        assert tab.loc[s, "cov_cap"] > 0.90


@needs_cache
def test_truncation_invariance_random_20(built):
    tab, _ = built
    random.seed(5)
    for s in random.sample(list(tab.index[5:]), 20):
        cut, _ = ern.build(until=tab.loc[s, "asof"], last_session=s)
        a, b = cut.loc[s, list(ern.COLUMNS)], tab.loc[s, list(ern.COLUMNS)]
        assert ((a - b).abs().fillna(0) < 1e-12).all() and (a.isna() == b.isna()).all(), s
