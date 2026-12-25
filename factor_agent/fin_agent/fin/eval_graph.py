"""KOSPI · NASDAQ 공용 재무 해석 LangGraph 에이전트.

흐름:
  START
   → collect_diagnose (시장 어댑터: KOSPI 또는 NASDAQ)
   → [조건부] early_season_adjust (집계 부족) / read_disclosures (선택) / evaluate_llm
   → evaluate_llm (구독 Claude CLI Opus 5.5 또는 Anthropic API)
   → fact_check (코드 수치·부호·결측·금지어 검수)
      ├─ 통과           → save_outputs → END
      ├─ 불합격(≤2회)   → evaluate_llm (구체적 위반 피드백과 재작성)
      └─ 초과 / 오류    → safe_fallback → save_outputs → END
"""
from __future__ import annotations

import csv
import json
import operator
import uuid
from collections.abc import Callable
from pathlib import Path
from fin._paths import OUTPUTS_DIR
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from fin.eval_fact_check import build_safe_fallback, verify_evaluation
from fin.eval_llm import DEFAULT_CACHE_ROOT, call_evaluator_llm
from fin.eval_schema import (
    AXIS_LABELS_KO,
    AXIS_ORDER,
    LLM_SCORE_COLS,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    DisclosureNote,
    FactCheckResult,
    MarketEvaluationOutput,
    MarketName,
    MarketSnapshot,
    build_head_row,
)

DEFAULT_OUT_BASE = OUTPUTS_DIR / "fin_v1"

AdapterFn = Callable[[str], MarketSnapshot]
DisclosureReaderFn = Callable[[MarketSnapshot], list[DisclosureNote]]


class EvalGraphState(TypedDict, total=False):
    market: MarketName
    as_of: str
    out_dir: str | None
    cache_dir: str | None
    backend: str
    model: str
    max_retries: int
    enable_disclosure_read: bool

    snapshot: MarketSnapshot
    disclosure_notes: Annotated[list[DisclosureNote], operator.add]
    draft_output: MarketEvaluationOutput | None
    llm_meta: dict[str, Any]
    check_result: FactCheckResult | None
    verify_feedback: list[str]
    retry_count: int

    final_output: MarketEvaluationOutput
    head_row: dict[str, Any]
    used_fallback: bool
    errors: Annotated[list[dict[str, str]], operator.add]
    written_paths: dict[str, str]


def _get_adapter(market: MarketName, config: RunnableConfig) -> AdapterFn:
    custom = (config.get("configurable") or {}).get("adapter")
    if custom is not None:
        return custom
    if market == "KOSPI":
        from fin.eval_kospi import build_kospi_snapshot

        return build_kospi_snapshot
    if market == "NASDAQ":
        from fin.eval_nasdaq import build_nasdaq_snapshot

        return build_nasdaq_snapshot
    raise ValueError(f"지원하지 않는 시장: {market}")


# ------------------------------------------------------------------ 노드
def collect_diagnose(state: EvalGraphState, config: RunnableConfig) -> dict:
    adapter = _get_adapter(state["market"], config)
    snap = adapter(state["as_of"])
    return {
        "snapshot": snap,
        "disclosure_notes": Overwrite([]),
        "errors": Overwrite([]),
        "verify_feedback": [],
        "retry_count": 0,
        "used_fallback": False,
        "draft_output": None,
        "check_result": None,
    }


def route_after_diagnose(state: EvalGraphState) -> str:
    snap = state["snapshot"]
    if snap.season_stage == "early":
        return "early_season_adjust"
    if state.get("enable_disclosure_read") and snap.key_companies:
        return "read_disclosures"
    return "evaluate_llm"


def early_season_adjust(state: EvalGraphState) -> dict:
    snap = state["snapshot"]
    forced = list(dict.fromkeys([*snap.forced_null_axes, "earnings", "quality"]))
    caveat = "시즌 초반으로 상위사 제외 집계 커버리지가 낮아(10% 미만), 당기 실적·이익의질 축 점수는 null로 비우고 직전 확정치와 향후 일정을 중심으로 평가합니다."
    caveats = snap.caveats_code if caveat in snap.caveats_code else [*snap.caveats_code, caveat]
    updated = snap.model_copy(update={"forced_null_axes": forced, "caveats_code": caveats})
    return {"snapshot": updated}


def read_disclosures(state: EvalGraphState, config: RunnableConfig) -> dict:
    reader: DisclosureReaderFn | None = (config.get("configurable") or {}).get("disclosure_reader")
    if reader is None:
        return {}
    try:
        notes = reader(state["snapshot"])
        return {"disclosure_notes": notes}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [{"node": "read_disclosures", "message": f"{type(exc).__name__}: {exc}"}]}


def evaluate_llm(state: EvalGraphState, config: RunnableConfig) -> dict:
    cfg = config.get("configurable") or {}
    judge_fn = cfg.get("judge_fn")
    use_cache = cfg.get("use_cache", True)
    timeout_sec = cfg.get("timeout_sec", 180)
    cache_dir = Path(state["cache_dir"]) if state.get("cache_dir") else DEFAULT_CACHE_ROOT
    try:
        out, meta = call_evaluator_llm(
            state["snapshot"],
            state.get("disclosure_notes", []),
            state.get("verify_feedback") or None,
            backend=state.get("backend", "claude-cli"),
            model=state.get("model", "opus"),
            cache_dir=cache_dir,
            use_cache=use_cache,
            timeout_sec=timeout_sec,
            judge_fn=judge_fn,
        )
        return {"draft_output": out, "llm_meta": meta}
    except Exception as exc:  # noqa: BLE001
        return {
            "draft_output": None,
            "llm_meta": {"error": str(exc)},
            "errors": [{"node": "evaluate_llm", "message": f"{type(exc).__name__}: {exc}"}],
        }


def fact_check(state: EvalGraphState) -> dict:
    draft = state.get("draft_output")
    if draft is None:
        return {
            "check_result": FactCheckResult(passed=False, violations=["LLM 출력 생성 실패"]),
            "retry_count": state.get("retry_count", 0) + 1,
        }
    res = verify_evaluation(draft, state["snapshot"], state.get("disclosure_notes", []))
    if res.passed:
        return {
            "check_result": res,
            "final_output": draft,
            "used_fallback": False,
            "head_row": build_head_row(state["snapshot"], draft, used_fallback=False),
        }
    return {
        "check_result": res,
        "verify_feedback": res.violations,
        "retry_count": state.get("retry_count", 0) + 1,
        "errors": [{"node": "fact_check", "message": "; ".join(res.violations[:3])}],
    }


def route_after_fact_check(state: EvalGraphState) -> str:
    res = state.get("check_result")
    if res is not None and res.passed:
        return "save_outputs"
    # LLM 호출 자체가 실패했으면 재시도 초과 처리
    if state.get("draft_output") is None:
        return "safe_fallback"
    max_retries = state.get("max_retries", 2)
    if state.get("retry_count", 0) <= max_retries:
        return "evaluate_llm"
    return "safe_fallback"


def safe_fallback(state: EvalGraphState) -> dict:
    res = state.get("check_result")
    reason = "; ".join(res.violations[:3]) if (res and res.violations) else "LLM 호출 오류"
    fb = build_safe_fallback(state["snapshot"], reason=reason)
    return {
        "final_output": fb,
        "used_fallback": True,
        "head_row": build_head_row(state["snapshot"], fb, used_fallback=True),
    }


def _render_markdown(
    snap: MarketSnapshot,
    out: MarketEvaluationOutput,
    check: FactCheckResult | None,
    used_fallback: bool,
    llm_meta: dict[str, Any],
) -> str:
    lines = [
        f"# {snap.market} 재무 종합 평가 ({snap.date} 장 전)",
        "",
        f"- **자료 기준일(`asof`):** {snap.asof} · **시즌:** {snap.season_label} (`{snap.season_stage}`)",
        f"- **시점 규칙:** {snap.cutoff_rule}",
        f"- **상위 집중 제외:** {snap.top_excluded_label}",
        f"- **모델 / 검수:** `{llm_meta.get('model', 'opus')}` (`{llm_meta.get('backend', 'claude-cli')}`) · "
        + ("**안전 폴백(코드 요약)**" if used_fallback else f"**팩트체크 통과** (수치 {check.matched_numbers}/{check.checked_numbers} 일치)" if check else ""),
        "",
        "## 한 줄 총평",
        "",
        f"> {out.headline}",
        "",
        "## 5대 평가 축 (보고서 서술 · Head 보조 점수)",
        "",
        "| 평가 축 | Head 보조 점수 | 핵심 해석 |",
        "|---|---:|---|",
    ]
    by_axis = out.axis_map()
    for ax in AXIS_ORDER:
        ev = by_axis.get(ax)
        if ev is None:
            continue
        sc_str = "null" if ev.score is None else (f"{ev.score:.2f}" if ax == "confidence" else f"{ev.score:+.2f}")
        lines.append(f"| {AXIS_LABELS_KO[ax]} (`{LLM_SCORE_COLS[ax]}`) | `{sc_str}` | {ev.narrative} |")

    lines += ["", "## 자동 선정 대표 기업", "", out.key_companies_summary, ""]
    if snap.key_companies:
        lines += ["| 코드 | 회사명 | 역할 | 분기 | 공시번호 | 영업이익 | 순이익 |", "|---|---|---|---|---|---|---|"]
        for c in snap.key_companies:
            op_s = c.op_dir or "-"
            if c.op_yoy is not None:
                op_s += f" ({c.op_yoy*100:+.1f}%)"
            ni_s = c.ni_dir or "-"
            if c.ni_yoy is not None:
                ni_s += f" ({c.ni_yoy*100:+.1f}%)"
            lines.append(f"| `{c.code}` | {c.name} | {c.role} | {c.quarter or '-'} | `{c.rcept_no or '-'}` | {op_s} | {ni_s} |")
        lines.append("")

    if out.caveats:
        lines += ["## 확인 불가 영역 및 주의사항", ""]
        for cv in out.caveats:
            lines.append(f"- {cv}")
        lines.append("")
    return "\n".join(lines)


def _upsert_head_table(out_dir: Path, market: MarketName, new_row: dict[str, Any]) -> tuple[Path, Path]:
    """일별 Head Feature JSON/CSV에 날짜 행을 멱등적으로 upsert한다."""
    m = market.lower()
    jpath = out_dir / f"fin_head_{m}_daily.json"
    cpath = out_dir / f"fin_head_{m}_daily.csv"

    rows_by_date: dict[str, dict[str, Any]] = {}
    if jpath.exists():
        old = json.loads(jpath.read_text(encoding="utf-8"))
        for r in old.get("rows", []):
            rows_by_date[r["date"]] = r
    rows_by_date[str(new_row["date"])] = new_row
    ordered = [rows_by_date[d] for d in sorted(rows_by_date)]

    doc = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "market": market,
        "missing_policy": "결측은 null(CSV는 빈칸), _ok=0. 절대 0으로 채우지 않음.",
        "n_rows": len(ordered),
        "rows": ordered,
    }
    jpath.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 모든 행의 열 순서를 보존해 CSV 기록
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in ordered:
        for k in r:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with cpath.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in ordered:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    return jpath, cpath


def save_outputs(state: EvalGraphState) -> dict:
    if not state.get("out_dir"):
        return {"written_paths": {}}
    out_dir = Path(state["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = state["snapshot"]
    final_out = state["final_output"]
    check = state.get("check_result")
    used_fb = bool(state.get("used_fallback", False))
    meta = state.get("llm_meta") or {}

    # 1. 보고서용 JSON + Markdown
    rep_json = out_dir / f"{snap.date}.json"
    rep_md = out_dir / f"{snap.date}.md"
    report_doc = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "market": snap.market,
        "date": snap.date,
        "asof": snap.asof,
        "season_stage": snap.season_stage,
        "season_label": snap.season_label,
        "top_excluded_label": snap.top_excluded_label,
        "used_fallback": used_fb,
        "llm_meta": meta,
        "fact_check": check.model_dump() if check else None,
        "report": final_out.model_dump(),
        "key_companies": [c.model_dump() for c in snap.key_companies],
        "axis_metrics": snap.axis_metrics,
        "evidence_catalog": snap.evidence_catalog,
        "source_meta": snap.source_meta,
        "errors": state.get("errors", []),
    }
    rep_json.write_text(json.dumps(report_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    rep_md.write_text(_render_markdown(snap, final_out, check, used_fb, meta), encoding="utf-8")

    # 2. Head Feature JSON + CSV upsert
    head_json, head_csv = _upsert_head_table(out_dir, snap.market, state["head_row"])
    return {
        "written_paths": {
            "report_json": str(rep_json),
            "report_md": str(rep_md),
            "head_json": str(head_json),
            "head_csv": str(head_csv),
        }
    }


# ------------------------------------------------------------------ 그래프 조립
def build_eval_graph(checkpointer: Any = None):
    g = StateGraph(EvalGraphState)
    g.add_node("collect_diagnose", collect_diagnose)
    g.add_node("early_season_adjust", early_season_adjust)
    g.add_node("read_disclosures", read_disclosures)
    g.add_node("evaluate_llm", evaluate_llm)
    g.add_node("fact_check", fact_check)
    g.add_node("safe_fallback", safe_fallback)
    g.add_node("save_outputs", save_outputs)

    g.add_edge(START, "collect_diagnose")
    g.add_conditional_edges(
        "collect_diagnose",
        route_after_diagnose,
        {
            "early_season_adjust": "early_season_adjust",
            "read_disclosures": "read_disclosures",
            "evaluate_llm": "evaluate_llm",
        },
    )
    g.add_edge("early_season_adjust", "evaluate_llm")
    g.add_edge("read_disclosures", "evaluate_llm")
    g.add_edge("evaluate_llm", "fact_check")
    g.add_conditional_edges(
        "fact_check",
        route_after_fact_check,
        {
            "save_outputs": "save_outputs",
            "evaluate_llm": "evaluate_llm",
            "safe_fallback": "safe_fallback",
        },
    )
    g.add_edge("safe_fallback", "save_outputs")
    g.add_edge("save_outputs", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run_evaluation(
    market: MarketName,
    as_of: str,
    *,
    out_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    backend: str = "claude-cli",
    model: str = "opus",
    max_retries: int = 2,
    enable_disclosure_read: bool = False,
    use_cache: bool = True,
    timeout_sec: int = 180,
    adapter: AdapterFn | None = None,
    judge_fn: Callable | None = None,
    disclosure_reader: DisclosureReaderFn | None = None,
) -> dict[str, Any]:
    """단일 날짜의 KOSPI 또는 NASDAQ 재무 평가를 실행한다."""
    resolved_out = Path(out_dir) if out_dir is not None else (DEFAULT_OUT_BASE / f"{market.lower()}_eval")
    init: EvalGraphState = {
        "market": market,
        "as_of": as_of,
        "out_dir": str(resolved_out),
        "cache_dir": str(cache_dir) if cache_dir else str(DEFAULT_CACHE_ROOT),
        "backend": backend,
        "model": model,
        "max_retries": max_retries,
        "enable_disclosure_read": enable_disclosure_read,
    }
    cfg = {
        "configurable": {
            "thread_id": f"fin_eval:{market}:{as_of}:{uuid.uuid4().hex[:8]}",
            "adapter": adapter,
            "judge_fn": judge_fn,
            "disclosure_reader": disclosure_reader,
            "use_cache": use_cache,
            "timeout_sec": timeout_sec,
        }
    }
    res = build_eval_graph().invoke(init, cfg)
    return {
        "market": market,
        "date": res["snapshot"].date,
        "asof": res["snapshot"].asof,
        "season_stage": res["snapshot"].season_stage,
        "used_fallback": res["used_fallback"],
        "fact_check": res["check_result"].model_dump() if res.get("check_result") else None,
        "report": res["final_output"].model_dump(),
        "head_row": res["head_row"],
        "written_paths": res.get("written_paths", {}),
        "errors": res.get("errors", []),
    }


def run_batch(
    market: MarketName,
    dates: list[str],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """여러 날짜를 독립 스레드로 순차 배치 실행한다."""
    return [run_evaluation(market, d, **kwargs) for d in dates]
