"""판정 출력 채점: verdict 1점, 보류 문항 hold_reason 1점, 필수 꼬리표 항목당 1점. 필수 밖 꼬리표는 감점 없음."""
from fin.eval_judge_score import schema_errors, score_one

SCHEMA = {"required": ["verdict", "qualifiers"], "additionalProperties": False,
          "properties": {"verdict": {"enum": ["개선", "악화", "판단보류"]},
                         "qualifiers": {"type": "array", "uniqueItems": True, "items": {"enum": ["쏠림", "둔화"]}}}}


def exp(v, q=(), h=None):
    return {"verdict": v, "qualifiers_필수": list(q), "hold_reason": h}


def test_full_marks_and_extra_tag_not_penalised():
    s = score_one({"verdict": "개선", "qualifiers": ["쏠림", "둔화"], "hold_reason": None}, exp("개선", ["쏠림"]))
    assert (s["점수"], s["만점"]) == (2, 2)


def test_hold_item_scores_hold_reason():
    s = score_one({"verdict": "판단보류", "qualifiers": [], "hold_reason": "값없음"}, exp("판단보류", [], "반영비율부족"))
    assert (s["점수"], s["만점"]) == (1, 2) and s["hold_reason_일치"] == 0


def test_missing_answer_is_zero():
    s = score_one(None, exp("악화", ["둔화"]))
    assert (s["점수"], s["만점"]) == (0, 2)


def test_schema_errors():
    assert schema_errors({"verdict": "개선", "qualifiers": []}, SCHEMA) == []
    e = schema_errors({"verdict": "상향", "qualifiers": ["쏠림", "쏠림"], "x": 1}, SCHEMA)
    assert len(e) == 3
    assert schema_errors({"verdict": "개선"}, SCHEMA) == ["필수 키 없음: qualifiers"]


def test_extra_tags_are_listed():
    s = score_one({"verdict": "개선", "qualifiers": ["쏠림", "둔화"], "hold_reason": None}, exp("개선", ["쏠림"]))
    assert s["필수_밖_꼬리표"] == ["둔화"]
    assert score_one(None, exp("개선"))["필수_밖_꼬리표"] == []


def test_missing_tags_are_listed():
    s = score_one({"verdict": "개선", "qualifiers": ["둔화"], "hold_reason": None}, exp("개선", ["쏠림", "둔화"]))
    assert s["빠진_꼬리표"] == ["쏠림"] and s["필수_밖_꼬리표"] == []
    assert score_one(None, exp("개선", ["쏠림"]))["빠진_꼬리표"] == ["쏠림"]


def test_topic_match_is_reported_but_not_scored():
    e = {**exp("개선"), "topic": "실적"}
    s = score_one({"verdict": "개선", "qualifiers": [], "hold_reason": None, "topic": "시즌"}, e)
    assert s["topic_일치"] == 0 and (s["점수"], s["만점"]) == (1, 1)
    assert score_one({"verdict": "개선", "qualifiers": [], "topic": "실적"}, e)["topic_일치"] == 1
    assert score_one({"verdict": "개선", "qualifiers": []}, exp("개선"))["topic_일치"] is None
