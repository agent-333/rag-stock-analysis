"""KOSPI · NASDAQ 공용 재무 해석 에이전트 데이터 스키마 (Pydantic v2).

한 번의 LangGraph 실행에서
  1) 영환 님 보고서용 구조화 평가 (JSON + Markdown)
  2) 용주 님 Head 예측 모델용 피처 벡터 (기존 코드 원값 + 5대 축 보조 점수, 합치지 않음)
을 모순 없이 동시에 생성하기 위한 공통 계약이다.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "fin_eval_v1"
PROMPT_VERSION = "fin_eval_prompt_v1"

MarketName = Literal["KOSPI", "NASDAQ"]
AxisName = Literal["earnings", "quality", "forward", "confidence", "valuation"]
AXIS_ORDER: tuple[AxisName, ...] = ("earnings", "quality", "forward", "confidence", "valuation")
AXIS_LABELS_KO: dict[AxisName, str] = {
    "earnings": "① 진짜 실적 체력 (빅테크/상위사 제외)",
    "quality": "② 이익의 질 (순이익·마진·현금흐름)",
    "forward": "③ 시장 기대치 (선행 전망)",
    "confidence": "④ 시즌 신뢰도 · 일정",
    "valuation": "⑤ 밸류에이션 맥락",
}
LLM_SCORE_COLS: dict[AxisName, str] = {
    "earnings": "fin_llm_earnings",
    "quality": "fin_llm_quality",
    "forward": "fin_llm_forward",
    "confidence": "fin_llm_confidence",
    "valuation": "fin_llm_valuation",
}


class KeyCompany(BaseModel):
    """종목 지정 없이 코드가 자동 선정한 시장 대표 사례 기업."""

    code: str
    name: str
    role: str  # 예: "기여상위", "영업↑순이익↓", "대형발표", "부진상위"
    quarter: str | None = None
    rcept_no: str | None = None
    op_dir: str | None = None
    op_yoy: float | None = None
    ni_dir: str | None = None
    ni_yoy: float | None = None
    rev_yoy: float | None = None
    margin_chg_pp: float | None = None
    cap_share: float | None = None
    note: str = ""


class DisclosureNote(BaseModel):
    """공시 원문/주석에서 발췌한 근거 (2단계 원문 읽기 확장 슬롯)."""

    code: str
    name: str
    rcept_no: str
    excerpt: str
    reason_summary: str


class MarketSnapshot(BaseModel):
    """KOSPI·NASDAQ 어댑터가 공통으로 생성하는 시점정합(Point-in-Time) 시장 진단 입력."""

    market: MarketName
    date: str  # 세션 날짜 YYYY-MM-DD (장 전 09:00 기준)
    asof: str  # 자료 기준일 YYYY-MM-DD (직전 거래일)
    cutoff_rule: str
    top_excluded_label: str  # 예: "상위 2사(삼성전자·SK하이닉스)" 또는 "상위 7사(빅테크 Top-7)"
    season_stage: Literal["early", "mid", "final", "rolling"]
    season_label: str = ""  # 예: "2026Q3 시즌 말", "최근 90일 롤링"
    forced_null_axes: list[AxisName] = Field(default_factory=list)

    # 5대 평가 축별 정량 지표 (Opus 5.5 입력 브리프)
    axis_metrics: dict[str, dict[str, float | int | str | None]] = Field(default_factory=dict)

    # 용주 님 Head 피처 표에 그대로 실어 보낼 결정론적 코드 원값 전체
    raw_head_features: dict[str, float | int | None] = Field(default_factory=dict)

    # 자동 선정 대표 기업 (3~5곳)
    key_companies: list[KeyCompany] = Field(default_factory=list)

    # 데이터 특성상 반드시 밝혀야 할 코드 측 주의사항
    caveats_code: list[str] = Field(default_factory=list)

    # 팩트체크 숫자 대조용 허용 수치 목록 (지표명 -> 원값)
    evidence_catalog: dict[str, float | int | str | None] = Field(default_factory=dict)

    # 원천 출처 메타데이터
    source_meta: dict[str, str] = Field(default_factory=dict)


class AxisEvaluation(BaseModel):
    """5대 평가 축 중 1개 축의 해석 문장과 보조 점수."""

    axis: AxisName
    score: float | None = Field(
        default=None,
        description="earnings/quality/forward/valuation은 -1.0~+1.0, confidence는 0.0~1.0. 자료 부족 시 null",
    )
    narrative: str = Field(min_length=10, max_length=500)
    cited_fields: list[str] = Field(default_factory=list)

    @field_validator("score")
    @classmethod
    def _round_score(cls, v: float | None) -> float | None:
        return None if v is None else round(float(v), 3)


class MarketEvaluationOutput(BaseModel):
    """Opus 5.5가 반환하는 구조화 KOSPI/NASDAQ 재무 평가 JSON."""

    headline: str = Field(min_length=15, max_length=260)
    axes: list[AxisEvaluation]
    key_companies_summary: str = Field(min_length=10, max_length=450)
    caveats: list[str] = Field(default_factory=list)

    def axis_map(self) -> dict[AxisName, AxisEvaluation]:
        return {a.axis: a for a in self.axes}


class FactCheckResult(BaseModel):
    """코드 팩트체크 노드 결과."""

    passed: bool
    violations: list[str] = Field(default_factory=list)
    checked_numbers: int = 0
    matched_numbers: int = 0


def build_head_row(
    snapshot: MarketSnapshot,
    output: MarketEvaluationOutput,
    used_fallback: bool,
) -> dict[str, str | int | float | None]:
    """Head(예측 모델) 입력용 1일 행을 조립한다.

    - 코드 정량 피처 원값(raw_head_features)은 그대로 유지
    - Opus 5.5 5대 축 점수는 합치지 않고 개별 컬럼(fin_llm_*) + _ok 플래그로 부착
    - 결측은 절대 0으로 채우지 않고 None(null) + _ok=0으로 명시
    """
    row: dict[str, str | int | float | None] = {
        "date": snapshot.date,
        "asof": snapshot.asof,
        "market": snapshot.market,
        "season_stage": snapshot.season_stage,
        "fin_eval_fallback": 1 if used_fallback else 0,
    }
    row.update(snapshot.raw_head_features)

    by_axis = output.axis_map()
    for axis in AXIS_ORDER:
        col = LLM_SCORE_COLS[axis]
        ev = by_axis.get(axis)
        val = None if (used_fallback or ev is None or axis in snapshot.forced_null_axes) else ev.score
        row[col] = val
        row[f"{col}_ok"] = 1 if val is not None else 0
    return row
