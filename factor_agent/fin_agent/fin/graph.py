"""재무 에이전트(S7c) LangGraph 골격. 설계 v2 4절.

    START → prepare → load_inputs → theme_metrics ─Send→ judge(테마 × 요소) ─┐
                                                  └──(판정할 것 없음)──────┴→ convert_check → write → END

모드
- off    : 규칙 라벨만. 판정 칸(label, score)은 빈칸
- stub   : LLM 자리에 규칙 라벨을 그대로 넣는다(흐름·저장 확인용)
- replay : 입력 해시로 저장해 둔 판정을 다시 쓴다. 없으면 그 칸은 규칙 라벨만
- live   : 판정 함수(judge)를 3번 불러 다수 라벨을 쓴다. 셋이 모두 다르면 보류.
           판정 함수가 없거나 오류가 나거나 기준표 밖 라벨을 내면 그 칸은 규칙 라벨만 남기고 errors에 적는다

날짜마다 따로 실행한다(날짜끼리 상태를 공유하지 않는다). 병렬 judge가 쓰는 키에는 리듀서가 있고,
같은 thread로 다시 돌려도 쌓이지 않게 prepare가 Overwrite로 비운다.

사용: python -m fin.graph 2026-07-30 off outputs/fin_v1/graph
"""
from __future__ import annotations

import hashlib
import json
import operator
import sys
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from fin.build import RUBRIC, fin_theme_row, sessions_between
from fin.inputs import Paths, compute
from fin.rules_label import load_rubric

MODES = ("off", "stub", "replay", "live")
N_RUNS = 3
PROMPT_VERSION = "fin_judge_v0"   # 판정 프롬프트는 아직 없다. 캐시 열쇠에만 쓴다
HOLD = "보류"


class FinState(TypedDict, total=False):
    as_of: str                    # 세션 날짜 'YYYY-MM-DD'
    index_target: str
    mode: str
    cache_dir: str | None
    out_dir: str | None
    labels: dict[str, float]      # 기준표의 라벨 → 점수
    inputs: list[dict]            # 테마 × 요소 입력 칸
    base_rows: list[dict]         # 규칙 라벨까지 붙은 행
    judged: Annotated[list[dict], operator.add]   # 병렬 judge가 쓴다
    errors: Annotated[list[dict], operator.add]
    rows: list[dict]
    written: str | None


def initial_state(as_of: str, mode: str = "off", cache_dir=None, out_dir=None, index_target: str = "KOSPI") -> FinState:
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나")
    return {"as_of": as_of, "index_target": index_target, "mode": mode,
            "cache_dir": str(cache_dir) if cache_dir else None, "out_dir": str(out_dir) if out_dir else None}


def _key(r: dict) -> tuple[str, str]:
    return r["theme_id"], r["element"]


def input_hash(row: dict) -> str:
    """같은 입력이면 같은 열쇠: 테마, 요소, 입력 칸 값, 기준표·프롬프트 버전."""
    body = json.dumps([row["index_target"], row["theme_id"], row["element"], row["inputs"], row["rubric_version"],
                       PROMPT_VERSION], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ 노드
def prepare(state: FinState) -> dict:
    rb = load_rubric(RUBRIC)
    return {"labels": dict(rb["labels"]), "judged": Overwrite([]), "errors": Overwrite([]), "rows": [], "written": None}


def load_inputs(state: FinState) -> dict:
    paths = Paths()
    sess = sessions_between(paths, state["as_of"], state["as_of"])
    if not sess:
        raise ValueError(f"{state['as_of']}은 거래일이 아니거나 자료 범위 밖")
    rows, _ = compute(paths, sess, load_rubric(RUBRIC))     # 노드 안에서 DuckDB 연결을 따로 연다
    return {"inputs": [r for r in rows if r["index_target"] == state["index_target"]]}


def theme_metrics(state: FinState) -> dict:
    rb = load_rubric(RUBRIC)
    return {"base_rows": [fin_theme_row(r, rb, "off") for r in state["inputs"]]}


def fan_out(state: FinState):
    if state["mode"] == "off":
        return "convert_check"
    sends = [Send("judge", {"task": {k: r[k] for k in ("index_target", "theme_id", "element", "inputs", "label_rule",
                                                       "score_rule", "rule_reason", "rubric_version")},
                            "mode": state["mode"], "cache_dir": state.get("cache_dir"), "labels": state["labels"]})
             for r in state["base_rows"] if r["status"] == "ok"]     # 입력이 없는 요소(보류)는 판정하지 않는다
    return sends or "convert_check"


def _err(task: dict, kind: str, message: str) -> dict:
    return {"errors": [{"node": "judge", "theme_id": task["theme_id"], "element": task["element"], "kind": kind, "message": message}]}


def judge(payload: dict, config) -> dict:
    task, mode, cache_dir = payload["task"], payload["mode"], payload.get("cache_dir")
    h = input_hash(task)
    cache = Path(cache_dir) / f"{h}.json" if cache_dir else None
    if mode == "replay":
        if cache is None or not cache.exists():
            return {}
        hit = json.loads(cache.read_text(encoding="utf-8"))
        return {"judged": [{**hit, "theme_id": task["theme_id"], "element": task["element"], "mode": "replay"}]}
    if mode == "stub":
        res = {"label": task["label_rule"], "n_runs_agree": N_RUNS, "model": "stub"}
    else:
        fn: Callable[[dict], str] | None = (config.get("configurable") or {}).get("judge")
        if fn is None:
            return _err(task, "llm", "판정 함수가 연결되지 않음")
        try:
            runs = [fn(task) for _ in range(N_RUNS)]
        except Exception as ex:   # noqa: BLE001  LLM 오류는 종류를 가리지 않고 규칙 라벨로 물러난다
            return _err(task, "llm", f"{type(ex).__name__}: {ex}")
        allowed = set(payload["labels"]) | {HOLD}
        bad = [x for x in runs if x not in allowed]
        if bad:
            return _err(task, "check", f"기준표에 없는 라벨: {bad[0]}")
        top, n = Counter(runs).most_common(1)[0]
        res = {"label": top if n >= 2 else HOLD, "n_runs_agree": n,
               "model": (config.get("configurable") or {}).get("model", "judge")}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({**res, "input_hash": h, "prompt_version": PROMPT_VERSION}, ensure_ascii=False), encoding="utf-8")
    return {"judged": [{**res, "prompt_version": PROMPT_VERSION, "theme_id": task["theme_id"], "element": task["element"], "mode": mode}]}


def convert_check(state: FinState) -> dict:
    """판정을 행에 붙이고 라벨을 점수로 바꾼다. 판정이 없는 칸은 규칙 라벨만 남는다(mode = off)."""
    by = {_key(j): j for j in state.get("judged", [])}
    labels = state["labels"]
    rows = []
    for r in sorted(state["base_rows"], key=_key):
        j = by.get(_key(r))
        if j:
            r = {**r, "label": j["label"], "score": labels.get(j["label"]), "n_runs_agree": j["n_runs_agree"],
                 "model": j["model"], "prompt_version": j.get("prompt_version"), "mode": j["mode"]}
        rows.append(r)
    return {"rows": rows}


def write(state: FinState) -> dict:
    if not state.get("out_dir"):
        return {"written": None}
    out = Path(state["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fin_theme_{state['as_of']}_{state['mode']}.json"
    doc = {"mode": state["mode"], "session_date": state["as_of"], "n_rows": len(state["rows"]),
           "errors": state.get("errors", []), "rows": state["rows"]}
    path.write_text(json.dumps(doc, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    return {"written": str(path)}


# ------------------------------------------------------------------ 조립
def build_graph(checkpointer: Any = None):
    g = StateGraph(FinState)
    for name, fn in (("prepare", prepare), ("load_inputs", load_inputs), ("theme_metrics", theme_metrics),
                     ("judge", judge), ("convert_check", convert_check), ("write", write)):
        g.add_node(name, fn)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "load_inputs")
    g.add_edge("load_inputs", "theme_metrics")
    g.add_conditional_edges("theme_metrics", fan_out, ["judge", "convert_check"])
    g.add_edge("judge", "convert_check")
    g.add_edge("convert_check", "write")
    g.add_edge("write", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run(as_of: str, mode: str = "off", cache_dir=None, out_dir=None, judge: Callable[[dict], str] | None = None,
        max_workers: int | None = None) -> dict:
    """하루치를 실행하고 {rows, errors, written}을 돌려준다."""
    cfg: dict = {"configurable": {"thread_id": f"fin:{mode}:{as_of}:{uuid.uuid4().hex[:8]}", "judge": judge}}
    if max_workers:
        cfg["max_concurrency"] = max_workers
    out = build_graph().invoke(initial_state(as_of, mode, cache_dir, out_dir), cfg)
    return {"rows": out["rows"], "errors": out.get("errors", []), "written": out.get("written")}


if __name__ == "__main__":
    day, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "off")
    res = run(day, mode, out_dir=sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps({"session_date": day, "mode": mode, "rows": len(res["rows"]), "errors": len(res["errors"]),
                      "labels": Counter(r["label_rule"] for r in res["rows"]), "written": res["written"]}, ensure_ascii=False))
