"""재무 에이전트 LangGraph 골격(fin/graph.py) 시험. 입력 캐시(fin.extract)가 있어야 돈다.

실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_graph.py -q
"""
from __future__ import annotations

import json

import pytest

from fin import graph as fg
from fin.build import build_fin_theme
from fin.inputs import Paths

pytestmark = pytest.mark.skipif(not (Paths().cache / "theme_caps.parquet").exists(), reason="fin_cache 없음")
D = "2026-07-30"


def _key(r):
    return (r["theme_id"], r["element"])


@pytest.fixture(scope="module")
def off():
    return fg.run(D, mode="off")


def test_off_mode_gives_same_rows_as_direct_build(off):
    """그래프를 거쳐도 규칙 라벨 표는 직접 만든 것과 같다(판정 칸은 빈칸)."""
    want, _ = build_fin_theme(D, D)
    got = off["rows"]
    assert len(got) == len(want) == 12
    assert json.dumps(got, ensure_ascii=False, default=str, sort_keys=True) == json.dumps(
        sorted(want, key=_key), ensure_ascii=False, default=str, sort_keys=True)
    assert all(r["label"] is None and r["mode"] == "off" for r in got)
    assert off["errors"] == []


def test_stub_mode_fills_judgement_with_rule_label():
    out = fg.run(D, mode="stub")
    ok = [r for r in out["rows"] if r["status"] == "ok"]
    assert ok and all(r["label"] == r["label_rule"] and r["score"] == r["score_rule"] for r in ok)
    assert all(r["mode"] == "stub" and r["n_runs_agree"] == 3 and r["model"] == "stub" for r in ok)
    hold = [r for r in out["rows"] if r["status"] != "ok"]
    assert hold and all(r["label"] is None for r in hold)          # 입력이 없는 요소는 판정하지 않는다


def test_replay_reuses_cached_judgements(tmp_path):
    first = fg.run(D, mode="stub", cache_dir=tmp_path)
    again = fg.run(D, mode="replay", cache_dir=tmp_path)
    assert [(r["label"], r["score"]) for r in again["rows"]] == [(r["label"], r["score"]) for r in first["rows"]]
    assert all(r["mode"] == "replay" for r in again["rows"] if r["status"] == "ok")


def test_replay_miss_falls_back_to_rule_label_only(tmp_path):
    out = fg.run(D, mode="replay", cache_dir=tmp_path)             # 빈 캐시
    assert all(r["label"] is None and r["mode"] == "off" for r in out["rows"])
    assert out["errors"] == []


def test_live_without_judge_falls_back_and_records_errors():
    """LLM을 못 부르면 멈추지 않고 규칙 라벨만 남긴다."""
    out = fg.run(D, mode="live")
    assert len(out["rows"]) == 12 and all(r["label"] is None and r["mode"] == "off" for r in out["rows"])
    assert len(out["errors"]) == sum(r["status"] == "ok" for r in out["rows"])


def test_live_takes_median_of_three_and_holds_when_all_differ():
    calls = {"n": 0}

    def judge(task):
        calls["n"] += 1
        if task["element"] == "E1":
            return ["좋음", "중립", "나쁨"][calls["n"] % 3]         # 셋이 모두 다름
        return "좋음"

    out = fg.run(D, mode="live", judge=judge, max_workers=1)
    by = {(_key(r)): r for r in out["rows"]}
    assert by[("kr_semi", "E3")]["label"] == "좋음" and by[("kr_semi", "E3")]["n_runs_agree"] == 3
    assert by[("kr_semi", "E3")]["score"] == 0.5 and by[("kr_semi", "E3")]["mode"] == "live"
    assert by[("kr_semi", "E1")]["label"] == "보류" and by[("kr_semi", "E1")]["score"] is None


def test_label_outside_rubric_is_rejected():
    out = fg.run(D, mode="live", judge=lambda task: "예상 상회")
    assert all(r["label"] is None and r["mode"] == "off" for r in out["rows"])
    assert out["errors"] and all(e["kind"] == "check" for e in out["errors"])


def test_rerun_on_same_thread_does_not_accumulate():
    app = fg.build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}
    a = app.invoke(fg.initial_state(D, "stub"), cfg)
    b = app.invoke(fg.initial_state(D, "stub"), cfg)
    assert len(a["rows"]) == len(b["rows"]) == 12
    assert len(a["judged"]) == len(b["judged"]) == 8          # 비우지 않으면 두 번째에 16개로 쌓인다


def test_dates_do_not_share_state():
    other = fg.run("2026-09-16", mode="off")
    again = fg.run(D, mode="off")
    assert len(other["rows"]) == 12
    assert json.dumps(again["rows"], ensure_ascii=False, default=str) == json.dumps(fg.run(D, mode="off")["rows"], ensure_ascii=False, default=str)


def test_write_node_saves_json(tmp_path):
    out = fg.run(D, mode="off", out_dir=tmp_path)
    doc = json.loads((tmp_path / f"fin_theme_{D}_off.json").read_text(encoding="utf-8"))
    assert doc["n_rows"] == 12 and doc["rows"][0]["session_date"] == D and out["written"].endswith("_off.json")
