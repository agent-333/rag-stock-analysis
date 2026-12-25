"""회사 단위 사실 규칙(fin/facts.py): 기준값 없이 부호와 주어진 숫자만으로 정해지는 것만 낸다."""
import math

import pytest

from fin import facts as F

E8 = 1e8


def rec(rev, rev0, op, op0, ni, ni0, own=None, own0=None, days=90, nm="연결재무제표기준영업(잠정)실적(공정공시)"):
    v = lambda x: None if x is None else x * E8
    return {"revenue": v(rev), "revenue_yoy_base": v(rev0), "op": v(op), "op_yoy_base": v(op0), "ni": v(ni), "ni_yoy_base": v(ni0),
            "ni_owner": v(own), "ni_owner_yoy_base": v(own0), "report_nm": nm,
            "period_start": "2026-07-01", "period_end": "2026-09-30" if days == 90 else "2026-07-31"}


@pytest.mark.parametrize("cur,prev,name", [(120, 100, "증가"), (80, 100, "감소"), (100, 100, "같음"), (50, -30, "흑자전환"),
                                            (-50, 30, "적자전환"), (-10, -30, "적자축소"), (-40, -30, "적자확대"), (None, 5, "값없음"),
                                            (5, float("nan"), "값없음"), (0, -5, "적자축소"), (10, 0, "증가")])
def test_direction_is_decided_by_signs_only(cur, prev, name):
    assert F.direction(cur, prev) == name


def test_growth_rate_is_blank_when_base_is_not_positive_or_current_is_loss():
    assert F.yoy(120, 100) == pytest.approx(0.2)
    assert F.yoy(50, -30) is None and F.yoy(-50, 30) is None and F.yoy(5, 0) is None and F.yoy(None, 3) is None


def test_operating_up_net_loss_is_flagged_as_split():          # F06 LG에너지솔루션 2026년 3분기
    f = F.company_facts(rec(96434, 60654, 7560, 6013, -2969, 5361))
    assert (f["op_dir"], f["ni_dir"], f["split"]) == ("증가", "적자전환", "영업↑순이익↓")
    assert f["op_yoy"] == pytest.approx(7560 / 6013 - 1) and f["ni_yoy"] is None
    assert f["sign_differ"] is True and f["margin_chg_pp"] == pytest.approx((7560 / 96434 - 6013 / 60654) * 100)


def test_net_income_uses_owner_share_when_given():             # F14 삼성SDI 2026년 1분기
    f = F.company_facts(rec(35764, 31768, -1556, -4341, 561, -2160, own=-281, own0=-2205))
    assert (f["op_dir"], f["ni_basis"], f["ni_dir"], f["ni_all_dir"]) == ("적자축소", "지배주주", "적자축소", "흑자전환")
    assert f["split"] is None and f["still_loss"] is True


def test_missing_net_income_gives_no_split():                  # 1차 공시(매출·영업이익만)
    f = F.company_facts(rec(100, 90, 10, 5, None, None))
    assert f["ni_dir"] == "값없음" and f["split"] is None and f["sign_differ"] is None


def test_financial_company_gets_no_revenue_based_values():
    f = F.company_facts(rec(224614, 264672, 17703, 10316, 7486, 6598), financial=True)
    assert f["financial"] is True and f["rev_yoy"] is None and f["margin_now"] is None and f["margin_chg_pp"] is None
    assert f["op_dir"] == "증가"


def test_non_quarter_document_and_separate_basis_are_marked():
    f = F.company_facts(rec(10, 9, 1, 1, 1, 1, days=30, nm="영업(잠정)실적(공정공시)"))
    assert f["period_ok"] is False and f["basis"] == "별도"
    assert F.company_facts(rec(10, 9, 1, 1, 1, 1))["period_ok"] is True


def test_no_field_is_nan():
    f = F.company_facts(rec(None, None, 5, float("nan"), None, None))
    assert all(not (isinstance(v, float) and math.isnan(v)) for v in f.values())
