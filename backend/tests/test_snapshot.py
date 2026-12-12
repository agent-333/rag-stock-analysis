"""스냅샷의 물가 상승률 계산과 공시 요약을 확인합니다 (DB 없이)."""
from datetime import date

from app.report.graph import check_report
from app.report.snapshot import filing_summary, macro_rows


def test_물가는_1년전_같은달과_비교():
    cpi = [(date(2026, 8 - i, 1) if i < 8 else date(2025, 20 - i, 1), 103.0 if i == 0 else 100.0) for i in range(13)]
    rows = macro_rows([(date(2026, 9, 15), 3.0)], cpi)
    assert rows[0]["value"] == 3.0 and rows[1] == {
        "name": "소비자물가 상승률(전년 같은 달 대비)", "date": "2026-08", "value": 3.0, "unit": "%"}
    assert len(macro_rows([], cpi[:12])) == 0  # 1년 치가 없으면 상승률을 내지 않음


def test_공시_요약은_종류별로_세고_해지는_빼고_예시는_중복없이():
    rows = [("가", "Y", "단일판매ㆍ공급계약체결"), ("가", "Y", "단일판매ㆍ공급계약체결"),
            ("나", "K", "주요사항보고서(유상증자결정)"), ("다", "Y", "주요사항보고서(자기주식취득신탁계약해지결정)")]
    s = filing_summary(rows)
    assert s["counts"] == {"공급계약": 2, "유상증자": 1}
    assert s["kospi_examples"] == ["가: 단일판매ㆍ공급계약체결"]


def test_공시_건수와_금리는_한줄요약에_써도_됨():
    snap = {"indices": [], "flows": [], "macro": [{"value": 3.0}], "filings": {"counts": {"공급계약": 31}}}
    draft = {"money_flow_one_line": "공급계약 공시 31건, 기준금리 3.0%", "drivers": [], "sectors": [], "risks": []}
    assert check_report(draft, snap, set()) == []
    draft["money_flow_one_line"] = "공급계약 공시 40건"
    assert check_report(draft, snap, set())
