"""구독 Claude CLI (`claude -p --model opus`) 및 Anthropic API 호출기.

- 기본 경로: 로컬 구독 Claude Code CLI (`claude -p --model opus --no-session-persistence`)
  stdin으로 프롬프트를 전달해 Windows 8KB argv 제한을 회피하고,
  SHA-256 디스크 캐시로 같은 입력의 재실행을 100% 재현한다.
- 선택 경로: `backend="anthropic"` (ChatAnthropic `claude-opus-5-5`, `effort="medium"`,
  `temperature/top_p/top_k` 미전송, `method="json_schema"`).
- 테스트 경로: `judge_fn` 콜백을 직접 주입해 네트워크 없이 결정론적 테스트 가능.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from fin._paths import OUTPUTS_DIR, CLAUDE_BIN
from typing import Any

from fin.eval_schema import (
    AXIS_ORDER,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    DisclosureNote,
    MarketEvaluationOutput,
    MarketSnapshot,
)

DEFAULT_CLAUDE_BIN = Path(CLAUDE_BIN)
DEFAULT_CACHE_ROOT = OUTPUTS_DIR / "fin_v1" / "eval_cache"


SYSTEM_PROMPT = """당신은 한국(KOSPI)과 미국(NASDAQ) 상장사 전반의 재무 데이터를 날짜 기준으로 진단하는 시니어 펀더멘털 애널리스트입니다.
반드시 주어진 JSON 입력에 있는 숫자와 사실만 근거로 평가하며, 설명 없이 유효한 JSON 객체 하나만 출력합니다.

[핵심 역할]
1. 임의의 성적표 딱지("개선/악화/혼재" 같은 단일 등급)나 단일 종합 점수(예: 65점)를 만들지 마세요.
2. 대신 5개 평가 축 각각에 대해 (a) 객관적 해석 문장(narrative)과 (b) 축별 방향 점수(score)를 산출합니다.
   - earnings  (-1.0 ~ +1.0): 상위 집중 종목 제외 기준 본업 영업이익 성장·가속·확산도
   - quality   (-1.0 ~ +1.0): 순이익 동반성, 영업이익 vs 순이익 갈림, 마진·현금흐름·재무건전성
   - forward   (-1.0 ~ +1.0): 선행 예상 EPS 수정 또는 전망 모멘텀 방향·속도
   - confidence( 0.0 ~ +1.0): 현재 시점 집계의 시장 대표성(커버리지·확정 비중)
   - valuation (-1.0 ~ +1.0): 과거 PBR·PER·ROE 대비 가격 여유(+저평가 여유, -고평가 부담). KRX 이익 기준 갱신 착시 주의.

[절대 지켜야 할 5대 원칙]
1. 방향 + 크기 + 직전 비교: 모호한 찬사 대신 구체적 수치로 서술하세요.
2. 전체 수치와 '상위사 제외' 수치 병기: 전체 영업이익(op_yoy_all)을 언급할 때는 반드시 상위사 제외(op_yoy_ex2/ex7)와 확산도를 함께 쓰세요.
3. 과거 실적(후행)과 시장 기대치(선행)를 절대 섞지 마세요. 1주 예상 EPS 변화는 잡음이 크므로(|1주|<1%) 방향 전환으로 해석하지 마세요.
4. 금지 표현:
   - 회사별 시장 예상치가 없으므로 "어닝 서프라이즈", "어닝 쇼크", "컨센서스 상회/하회", "시장 예상 상회/하회" 금지.
   - 공시 원문(disclosure_notes)에 근거가 없으면 순이익 감소나 매출 급변의 원인을 "환차손 때문", "일회성 비용 때문"으로 추측 금지 → "세부 원인은 주석 확인 필요"로 서술.
   - "향후 지수 상승 예상", "매수 추천" 같은 주가 방향 예측 금지.
   - 발표 직후 주가 반응(react_net)을 근거로 "시장이 실망했다"고 단정 금지.
5. 빈칸(null)과 강제 null 축(forced_null_axes) 준수:
   - null은 0이 아니라 미집계/미제공입니다.
   - 입력의 forced_null_axes에 포함된 축은 반드시 score를 null로 두고, 직전 확정치 또는 대기 상태를 정직하게 서술하세요.
   - 문장에 적는 모든 %·수치는 입력 JSON에 존재하는 값을 그대로(소수 첫째 자리 반올림 허용) 인용하세요. 입력에 없는 숫자를 새로 만들어내지 마세요.

[출력 JSON 형식 — 아래 키만 정확히 출력]
{
  "headline": "한 줄 총평 (15~240자)",
  "axes": [
    {"axis": "earnings",   "score": 0.45, "narrative": "...", "cited_fields": ["fin_ern_op_yoy_ex2"]},
    {"axis": "quality",    "score": -0.55,"narrative": "...", "cited_fields": ["fin_fct_ni_yoy_ex2"]},
    {"axis": "forward",    "score": 0.05, "narrative": "...", "cited_fields": ["fin_fwd_rev_1m"]},
    {"axis": "confidence", "score": 0.98, "narrative": "...", "cited_fields": ["fin_fct_cov_ex2"]},
    {"axis": "valuation",  "score": -0.20,"narrative": "...", "cited_fields": ["fin_idx_pbr_pctl_250d"]}
  ],
  "key_companies_summary": "자동 선정 대표 기업들의 시장 기여·특이점 요약 (1~2문장)",
  "caveats": ["확인 불가 영역 또는 데이터 주의사항 1", "주의사항 2"]
}
"""


def find_claude_cli() -> str:
    """로컬 Claude CLI 실행 파일 경로를 찾는다."""
    found = shutil.which("claude")
    if found:
        return found
    if DEFAULT_CLAUDE_BIN.exists():
        return str(DEFAULT_CLAUDE_BIN)
    raise FileNotFoundError(
        "Claude CLI('claude')를 찾을 수 없습니다. PATH 에 넣거나 .env 의 CLAUDE_BIN 에 실행 파일 위치를 적으세요."
    )


def _format_brief(
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote],
    verify_feedback: list[str] | None = None,
) -> dict[str, Any]:
    """Opus 5.5에 전달할 정규 입력 브리프(퍼센트 표기 병기해 산수 실수 방지)."""
    brief: dict[str, Any] = {
        "market": snapshot.market,
        "session_date": snapshot.date,
        "asof": snapshot.asof,
        "cutoff_rule": snapshot.cutoff_rule,
        "top_excluded_label": snapshot.top_excluded_label,
        "season_stage": snapshot.season_stage,
        "season_label": snapshot.season_label,
        "forced_null_axes": list(snapshot.forced_null_axes),
        "axis_metrics": snapshot.axis_metrics,
        "key_companies": [c.model_dump() for c in snapshot.key_companies],
        "caveats_code": snapshot.caveats_code,
    }
    if disclosure_notes:
        brief["disclosure_notes"] = [n.model_dump() for n in disclosure_notes]
    if verify_feedback:
        brief["previous_fact_check_violations"] = list(verify_feedback)
    return brief


def build_user_message(
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote],
    verify_feedback: list[str] | None = None,
) -> str:
    brief = _format_brief(snapshot, disclosure_notes, verify_feedback)
    body = json.dumps(brief, ensure_ascii=False, indent=2, sort_keys=True)
    header = (
        f"아래 {snapshot.market} 기준일 {snapshot.date} (자료 기준 {snapshot.asof}) 재무 스냅샷을 평가하고, "
        f"설명이나 코드블록 마크다운 없이 지정된 JSON 객체 하나만 출력하세요.\n"
        f"참고: 비율 원값(예: 0.201)은 퍼센트(+20.1%)로 변환해 서술할 수 있으며, "
        f"margin_chg_pp 등 이미 %p 단위인 값(예: +0.9)은 그대로 +0.9%p로 표기하세요.\n"
    )
    if verify_feedback:
        header += (
            "\n[중요: 직전 출력이 코드 팩트체크에서 반려되었습니다. 아래 위반 항목을 모두 수정해 다시 작성하세요]\n"
            + "\n".join(f"- {v}" for v in verify_feedback)
            + "\n"
        )
    return f"{header}\n입력 스냅샷 JSON:\n{body}"


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """LLM 응답 문자열에서 최상위 JSON 객체를 안전하게 추출한다."""
    text = raw_text.strip()
    # 마크다운 코드 펜스 제거
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    # 앞뒤 설명이 끼어든 경우 첫 '{' ~ 마지막 '}' 추출
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"JSON 객체를 찾을 수 없습니다: {raw_text[:200]!r}")
    return json.loads(text[start : end + 1])


def _cache_key(
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote],
    verify_feedback: list[str] | None,
    backend: str,
    model: str,
) -> str:
    payload = {
        "schema": SCHEMA_VERSION,
        "prompt": PROMPT_VERSION,
        "backend": backend,
        "model": model,
        "brief": _format_brief(snapshot, disclosure_notes, verify_feedback),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def invoke_claude_cli(
    user_msg: str,
    model: str = "opus",
    timeout_sec: int = 180,
    max_attempts: int = 3,
) -> str:
    """로컬 구독 Claude CLI (`claude -p --model opus`)를 stdin으로 호출한다."""
    claude_bin = find_claude_cli()
    cmd = [
        claude_bin,
        "-p",
        "--model",
        model,
        "--effort",
        "medium",
        "--system-prompt",
        SYSTEM_PROMPT,
        "--no-session-persistence",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--tools",
        "",
    ]
    last_err = ""
    for attempt in range(max_attempts):
        try:
            proc = subprocess.run(
                cmd,
                input=user_msg,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
            last_err = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()[:400]
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout_sec}s"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts - 1:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Claude CLI 호출 실패 ({max_attempts}회): {last_err}")


def invoke_anthropic_api(
    user_msg: str,
    model: str = "claude-opus-5-5",
    effort: str = "medium",
    timeout_sec: int = 180,
) -> MarketEvaluationOutput:
    """Anthropic API 경로 (temperature/top_p/top_k 미전송, method='json_schema')."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY가 설정되지 않았습니다. backend='claude-cli'를 사용하세요.")
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(
        model=model,
        effort=effort,
        max_tokens=8000,
        timeout=timeout_sec,
        max_retries=2,
    )
    structured = llm.with_structured_output(MarketEvaluationOutput, method="json_schema")
    res = structured.invoke([("system", SYSTEM_PROMPT), ("user", user_msg)])
    if isinstance(res, MarketEvaluationOutput):
        return res
    return MarketEvaluationOutput.model_validate(res)


def call_evaluator_llm(
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote] | None = None,
    verify_feedback: list[str] | None = None,
    *,
    backend: str = "claude-cli",
    model: str = "opus",
    cache_dir: Path | None = DEFAULT_CACHE_ROOT,
    use_cache: bool = True,
    timeout_sec: int = 180,
    judge_fn: Callable[[MarketSnapshot, list[DisclosureNote], list[str] | None], MarketEvaluationOutput | dict] | None = None,
) -> tuple[MarketEvaluationOutput, dict[str, Any]]:
    """Opus 5.5 평가를 호출하고 (검증된 Pydantic 출력, 메타데이터)를 반환한다."""
    notes = disclosure_notes or []
    if judge_fn is not None:
        raw = judge_fn(snapshot, notes, verify_feedback)
        parsed = raw if isinstance(raw, MarketEvaluationOutput) else MarketEvaluationOutput.model_validate(raw)
        return parsed, {"backend": "injected", "model": "injected", "cache_hit": False}

    key = _cache_key(snapshot, notes, verify_feedback, backend, model)
    cpath = (cache_dir / snapshot.market.lower() / f"{snapshot.date}_{key}.json") if cache_dir else None
    if use_cache and cpath is not None and cpath.exists():
        cached = json.loads(cpath.read_text(encoding="utf-8"))
        parsed = MarketEvaluationOutput.model_validate(cached["output"])
        return parsed, {"backend": backend, "model": model, "cache_hit": True, "cache_key": key}

    user_msg = build_user_message(snapshot, notes, verify_feedback)
    if backend == "claude-cli":
        raw_text = invoke_claude_cli(user_msg, model=model, timeout_sec=timeout_sec)
        data = extract_json_object(raw_text)
        parsed = MarketEvaluationOutput.model_validate(data)
    elif backend == "anthropic":
        parsed = invoke_anthropic_api(user_msg, model=model, timeout_sec=timeout_sec)
    else:
        raise ValueError(f"지원하지 않는 backend: {backend!r} ('claude-cli' 또는 'anthropic')")

    # 축 순서 정규화
    by_axis = parsed.axis_map()
    if set(by_axis.keys()) == set(AXIS_ORDER):
        parsed = MarketEvaluationOutput(
            headline=parsed.headline,
            axes=[by_axis[a] for a in AXIS_ORDER],
            key_companies_summary=parsed.key_companies_summary,
            caveats=parsed.caveats,
        )

    if use_cache and cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(
            json.dumps(
                {
                    "cache_key": key,
                    "schema_version": SCHEMA_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "backend": backend,
                    "model": model,
                    "market": snapshot.market,
                    "date": snapshot.date,
                    "output": parsed.model_dump(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return parsed, {"backend": backend, "model": model, "cache_hit": False, "cache_key": key}
