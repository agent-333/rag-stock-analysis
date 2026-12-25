"""KOSPI · NASDAQ 공용 재무 해석 LangGraph 에이전트 자동 시험."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from fin.eval_fact_check import verify_evaluation
from fin.eval_graph import run_batch, run_evaluation
from fin.eval_kospi import available_kospi_dates, build_kospi_snapshot
from fin.eval_schema import (
    AXIS_ORDER,
    LLM_SCORE_COLS,
    AxisEvaluation,
    MarketEvaluationOutput,
    MarketSnapshot,
    build_head_row,
)


def _valid_output_for(snap: MarketSnapshot) -> MarketEvaluationOutput:
    """스냅샷의 실제 수치만 인용해 팩트체크를 통과하는 결정론적 테스트 출력."""
    ern = snap.axis_metrics["earnings"]
    qual = snap.axis_metrics["quality"]
    fwd = snap.axis_metrics["forward"]
    conf = snap.axis_metrics["confidence"]
    val = snap.axis_metrics["valuation"]

    def pct(v) -> str:
        return "미집계" if v is None else f"{float(v)*100:+.1f}%"

    forced = set(snap.forced_null_axes)
    op_ex = ern.get("op_yoy_ex_top")
    ni_ex = qual.get("ni_yoy_ex_top")
    cov = conf.get("cov_ex_top") if conf.get("cov_ex_top") is not None else conf.get("rolling_coverage", 0.5)
    rev1m = fwd.get("rev_1m")

    sc_ern = None if "earnings" in forced else (0.35 if (op_ex or 0) >= 0 else -0.35)
    sc_qual = None if "quality" in forced else (0.25 if (ni_ex or 0) >= 0 else -0.35)
    sc_fwd = None if "forward" in forced else (0.10 if (rev1m or 0) >= 0 else -0.10)
    sc_conf = round(float(cov), 2) if cov is not None else 0.5
    sc_val = None if "valuation" in forced else 0.0

    return MarketEvaluationOutput(
        headline=(
            f"{snap.market} {snap.date} 기준 {snap.top_excluded_label} 제외 영업이익은 {pct(op_ex)}, "
            f"순이익은 {pct(ni_ex)}입니다."
        ),
        axes=[
            AxisEvaluation(
                axis="earnings",
                score=sc_ern,
                narrative=(
                    f"전체 영업이익은 {pct(ern.get('op_yoy_all'))}, {snap.top_excluded_label} 제외 영업이익은 "
                    f"{pct(op_ex)}입니다."
                ),
                cited_fields=["op_yoy_all", "op_yoy_ex_top"],
            ),
            AxisEvaluation(
                axis="quality",
                score=sc_qual,
                narrative=f"상위사 제외 순이익은 {pct(ni_ex)}, 매출은 {pct(qual.get('rev_yoy_ex_top'))}입니다.",
                cited_fields=["ni_yoy_ex_top", "rev_yoy_ex_top"],
            ),
            AxisEvaluation(
                axis="forward",
                score=sc_fwd,
                narrative="선행 기대치 지표를 과거 실적과 분리해 점검했습니다.",
                cited_fields=[k for k, v in fwd.items() if v is not None][:2],
            ),
            AxisEvaluation(
                axis="confidence",
                score=sc_conf,
                narrative=f"현재 시즌 단계는 {snap.season_stage}이며 커버리지 지표를 반영했습니다.",
                cited_fields=[k for k, v in conf.items() if v is not None][:2],
            ),
            AxisEvaluation(
                axis="valuation",
                score=sc_val,
                narrative="과거 밸류에이션 분포 위치를 기준으로 평가했습니다.",
                cited_fields=[k for k, v in val.items() if v is not None][:2],
            ),
        ],
        key_companies_summary="자동 선정된 대표 기업들의 실적 기여와 특이점을 함께 점검했습니다.",
        caveats=[
            "종목별 시장 컨센서스가 없어 서프라이즈 여부는 판단하지 않습니다.",
            "세부 원인은 개별 보고서 주석 확인이 필요합니다.",
        ],
    )


# ------------------------------------------------------------------ KOSPI 어댑터 시험
def test_kospi_snapshot_final_and_early_stages():
    s_final = build_kospi_snapshot("2026-11-17")
    assert s_final.market == "KOSPI"
    assert s_final.season_stage == "final"
    assert s_final.forced_null_axes == []
    assert s_final.axis_metrics["earnings"]["op_yoy_ex_top"] == pytest.approx(0.201465, abs=1e-4)
    assert s_final.axis_metrics["quality"]["ni_yoy_ex_top"] == pytest.approx(-0.100509, abs=1e-4)
    assert s_final.axis_metrics["quality"]["split_up_dn_ex_top"] == pytest.approx(0.380314, abs=1e-4)
    assert s_final.axis_metrics["quality"]["fs3y_ocf_to_ni"] is not None
    assert len(s_final.key_companies) == 5

    s_early = build_kospi_snapshot("2026-10-12")
    assert s_early.season_stage == "early"
    assert "earnings" in s_early.forced_null_axes
    assert "quality" in s_early.forced_null_axes


def test_kospi_key_companies_have_no_lookahead():
    for d in ("2026-02-10", "2026-05-15", "2026-08-18", "2026-11-17"):
        snap = build_kospi_snapshot(d)
        ymd = d.replace("-", "")
        for c in snap.key_companies:
            if c.rcept_no:
                assert c.rcept_no[:8] < ymd, f"{d}: 미래 공시 {c.rcept_no} 혼입"


def test_kospi_available_dates_count():
    ds = available_kospi_dates()
    assert len(ds) == 224
    assert ds[0] == "2026-01-02"


# ------------------------------------------------------------------ 팩트체크 가드레일 시험
def test_fact_check_passes_grounded_output():
    snap = build_kospi_snapshot("2026-11-17")
    out = _valid_output_for(snap)
    res = verify_evaluation(out, snap)
    assert res.passed, res.violations
    assert res.checked_numbers > 0
    assert res.matched_numbers == res.checked_numbers


def test_fact_check_catches_fabricated_percentage():
    snap = build_kospi_snapshot("2026-11-17")
    out = _valid_output_for(snap)
    out.axes[0].narrative += " 시장 평균 영업이익은 +42.7% 급등했습니다."
    res = verify_evaluation(out, snap)
    assert not res.passed
    assert any("42.7%" in v for v in res.violations)


def test_fact_check_catches_forced_null_violation():
    snap = build_kospi_snapshot("2026-10-12")
    out = _valid_output_for(snap)
    out.axes[0].score = 0.4  # forced_null_axes=['earnings', 'quality'] 위반
    res = verify_evaluation(out, snap)
    assert not res.passed
    assert any("forced_null_axes" in v for v in res.violations)


def test_fact_check_catches_sign_contradiction():
    snap = build_kospi_snapshot("2026-11-17")
    out = _valid_output_for(snap)
    # 2026Q3: 순이익 -10.1%, 갈림 38%인데 quality 점수를 +0.6으로 모순 설정
    out.axes[1].score = 0.6
    res = verify_evaluation(out, snap)
    assert not res.passed
    assert any("quality 부호 모순" in v for v in res.violations)


def test_fact_check_catches_forbidden_phrases_but_allows_disclaimers():
    snap = build_kospi_snapshot("2026-11-17")
    out = _valid_output_for(snap)
    out.headline = "2026Q3 KOSPI는 어닝 서프라이즈를 기록했고 향후 주가 상승이 예상됩니다."
    res = verify_evaluation(out, snap)
    assert not res.passed
    assert any("어닝 서프라이즈" in v for v in res.violations)
    assert any("주가·지수 방향 예측" in v for v in res.violations)


def test_fact_check_requires_ex_top_mention():
    snap = build_kospi_snapshot("2026-11-17")
    out = _valid_output_for(snap)
    out.headline = "전체 영업이익이 +216.7% 늘었습니다."
    out.axes[0].narrative = "전체 영업이익은 +216.7%로 크게 늘었습니다."
    res = verify_evaluation(out, snap)
    assert not res.passed
    assert any("상위사 제외" in v for v in res.violations)


# ------------------------------------------------------------------ LangGraph 흐름 시험
def test_graph_retry_fixes_violation_and_writes_dual_outputs(tmp_path: Path):
    calls = {"n": 0}

    def flaky_judge(snap: MarketSnapshot, notes, feedback):
        calls["n"] += 1
        out = _valid_output_for(snap)
        if calls["n"] == 1:
            out.axes[0].narrative += " 허위 수치 +77.7% 포함."
        else:
            assert feedback and any("77.7%" in f for f in feedback)
        return out

    res = run_evaluation("KOSPI", "2026-11-17", out_dir=tmp_path, judge_fn=flaky_judge)
    assert calls["n"] == 2
    assert res["used_fallback"] is False
    assert res["fact_check"]["passed"] is True

    # 보고서 JSON/MD + Head JSON/CSV 4개 파일 생성 확인
    for k in ("report_json", "report_md", "head_json", "head_csv"):
        assert Path(res["written_paths"][k]).exists()

    head_doc = json.loads(Path(res["written_paths"]["head_json"]).read_text(encoding="utf-8"))
    assert head_doc["n_rows"] == 1
    assert head_doc["rows"][0]["fin_llm_earnings"] == 0.35
    assert head_doc["rows"][0]["fin_llm_earnings_ok"] == 1


def test_graph_falls_back_safely_after_max_retries(tmp_path: Path):
    def always_bad(snap: MarketSnapshot, notes, feedback):
        out = _valid_output_for(snap)
        out.axes[0].narrative += " 가짜 수치 +88.8%."
        return out

    res = run_evaluation("KOSPI", "2026-11-17", out_dir=tmp_path, max_retries=2, judge_fn=always_bad)
    assert res["used_fallback"] is True
    for ax in AXIS_ORDER:
        col = LLM_SCORE_COLS[ax]
        assert res["head_row"][col] is None
        assert res["head_row"][f"{col}_ok"] == 0
    # 코드 정량 원값은 안전하게 유지
    assert res["head_row"]["fin_ern_op_yoy_ex2"] == pytest.approx(0.201465, abs=1e-4)


def test_graph_early_season_enforces_null_in_head_csv(tmp_path: Path):
    res_list = run_batch(
        "KOSPI",
        ["2026-10-12", "2026-11-17"],
        out_dir=tmp_path,
        judge_fn=lambda snap, notes, fb: _valid_output_for(snap),
    )
    assert res_list[0]["season_stage"] == "early"
    assert res_list[0]["head_row"]["fin_llm_earnings"] is None
    assert res_list[0]["head_row"]["fin_llm_earnings_ok"] == 0
    assert res_list[0]["head_row"]["fin_llm_quality"] is None

    # CSV에서 null은 0이 아닌 빈칸으로 기록되어야 함
    csv_path = Path(res_list[1]["written_paths"]["head_csv"])
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["date"] for r in rows] == ["2026-10-12", "2026-11-17"]
    assert rows[0]["fin_llm_earnings"] == ""
    assert rows[0]["fin_llm_earnings_ok"] == "0"
    assert rows[1]["fin_llm_earnings"] == "0.35"


def test_build_head_row_never_zero_fills_null():
    snap = build_kospi_snapshot("2026-10-12")
    out = _valid_output_for(snap)
    row = build_head_row(snap, out, used_fallback=False)
    assert row["fin_llm_earnings"] is None
    assert row["fin_llm_earnings_ok"] == 0


# ------------------------------------------------------------------ NASDAQ 통합 시험
def test_nasdaq_snapshot_and_shared_graph(tmp_path: Path):
    from fin.eval_nasdaq import SEC_PARQUET, build_nasdaq_snapshot

    if not SEC_PARQUET.exists():
        pytest.skip("NASDAQ SEC 캐시 추출 전")
    snap = build_nasdaq_snapshot("2026-06-15")
    assert snap.market == "NASDAQ"
    assert snap.axis_metrics["earnings"]["op_yoy_ex_top"] is not None
    assert snap.axis_metrics["quality"]["ni_yoy_ex_top"] is not None
    assert snap.axis_metrics["confidence"]["rolling_coverage"] > 0.3
    assert len(snap.key_companies) >= 3
    # ADR 시총 왜곡 차단 확인: 소형 바이오 ADR(AKTX)이 대표 대형주로 올라오지 않아야 함
    assert all(c.code != "AKTX" for c in snap.key_companies)
    # Top-7에 핵심 빅테크(NVDA, AAPL, MSFT, AMZN) 포함 확인
    top7 = snap.axis_metrics["earnings"]["top7_tickers"]
    for mega in ("NVDA", "AAPL", "MSFT", "AMZN"):
        assert mega in top7

    res = run_evaluation(
        "NASDAQ",
        "2026-06-15",
        out_dir=tmp_path,
        judge_fn=lambda s, notes, fb: _valid_output_for(s),
    )
    assert res["used_fallback"] is False
    assert res["fact_check"]["passed"] is True
    assert Path(res["written_paths"]["head_csv"]).name == "fin_head_nasdaq_daily.csv"
