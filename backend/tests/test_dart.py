"""DART 목록에서 상장사·비반복 공시만 남기는지 확인합니다."""
from datetime import date

from app.ingest.dart import parse_filings


def _row(cls: str, name: str) -> dict:
    return {"rcept_no": "1", "rcept_dt": "20260120", "corp_name": "가", "stock_code": "", "corp_cls": cls,
            "report_nm": name}


def test_상장사_비반복_공시만_남김():
    rows = [_row("K", "[첨부추가]단일판매ㆍ공급계약체결     "), _row("E", "단일판매ㆍ공급계약체결"),
            _row("Y", "임원ㆍ주요주주특정증권등소유상황보고서")]
    assert parse_filings(rows) == [("1", date(2026, 1, 20), "가", None, "K", "[첨부추가]단일판매ㆍ공급계약체결")]
