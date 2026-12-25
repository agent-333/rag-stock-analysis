"""1단계 평가: 회사 한 곳의 숫자에 테마 규칙(E1·E3)을 그대로 적용하는 부분."""
from pathlib import Path

from fin.eval_stage1 import company_inputs, rule_answer, verdict
from fin.rules_label import load_rubric

RB = load_rubric(Path(__file__).parents[1] / "fin_agent/fin/rules/rubric_fin_v1.yaml")


def g(rev, rev0, op, op0):
    return {"매출": {"당기_억원": rev, "전년동기_억원": rev0}, "영업이익": {"당기_억원": op, "전년동기_억원": op0}}


def test_growth_used_when_base_margin_is_2pct_or_more():
    i = company_inputs(g(110, 100, 20, 10), RB)
    assert abs(i["profit_sum_yoy"] - 1.0) < 1e-9
    assert i["improved_n"] == 1 and i["breadth_usable"]


def test_tiny_or_negative_base_uses_delta_over_revenue():
    assert company_inputs(g(110, 100, 20, 1), RB)["profit_sum_yoy"] is None
    i = company_inputs(g(110, 100, 5, -10), RB)
    assert i["profit_sum_yoy"] is None and abs(i["profit_delta_over_base_rev"] - 0.15) < 1e-9


def test_verdict_mapping():
    assert verdict(1.0, 0.5) == "개선"
    assert verdict(-0.5, -1.0) == "악화"
    assert verdict(0.5, -0.5) == "혼재"
    assert verdict(0.0, 0.0) == "중립"
    assert verdict(None, 0.5) == "보류"


def test_revenue_up_profit_down_is_worse():
    a = rule_answer(g(83261, 48250, 7528, 8997), RB)
    assert a["E1"]["label"] == "나쁨" and a["E3"]["label"] == "크게 나쁨" and a["판정"] == "악화"
