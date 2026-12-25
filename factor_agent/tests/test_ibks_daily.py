"""IBKS Daily 1쪽 코스피 행 읽기. 원본 PDF 가 있어야 돈다(공유 드라이브)."""
import pytest

from pipeline._paths import DRIVE_DIR
from pipeline.extract_ibks_daily import find_ibks_daily_pdfs, parse_ibks_daily_page1

PDFS = {idx: path for _, idx, path in find_ibks_daily_pdfs(DRIVE_DIR)} if DRIVE_DIR.exists() else {}
needs_pdf = pytest.mark.skipif(not PDFS, reason="공유 드라이브의 IBKS Daily PDF 없음")


@needs_pdf
def test_full_row():
    r = parse_ibks_daily_page1(PDFS["650650"])  # 2026-07-10, 칸 11개가 다 있는 날
    assert (r["price"], r["per2025"], r["per2026"], r["deps_pct"]) == (7292.0, 25.2, 7.5, 260.8)


@needs_pdf
def test_missing_performance_cell_does_not_shift():
    r = parse_ibks_daily_page1(PDFS["650390"])  # 2026-07-01, -1M 칸이 빈 날
    assert r["r1m"] is None and (r["per2025"], r["per2026"]) == (29.4, 8.9)


@needs_pdf
def test_missing_per_is_empty_not_neighbor():
    a = parse_ibks_daily_page1(PDFS["651020"])  # 2026-07-24, PER 뒤로 전부 빈 날
    b = parse_ibks_daily_page1(PDFS["651266"])  # 2026-07-30, PER2026 과 PSR 만 빈 날
    assert a["per2026"] is None and a["price"] == 7097.0
    assert b["per2026"] is None and (b["per2025"], b["deps_pct"], b["roe"]) == (19.6, 260.6, 27.4)
