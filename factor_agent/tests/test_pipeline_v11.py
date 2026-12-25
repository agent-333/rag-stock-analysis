"""Regression test suite for KOSPI Unstructured Feature Pipeline v1.1 (3-critic audit fixes)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.aggregate import _write_typed_parquet
from pipeline.calendar_krx import KRXCalendar
from pipeline.extract_pdf_tables import _resolve_md_to_iso, _valid_funds_bounds
from pipeline.llm_scorer import LLMScoreRecord, aggregate_doc_runs, verify_evidence_quote
from pipeline.timing import parse_pdf_creation_date_raw, resolve_timing


def test_krx_calendar_restores_missing_days_and_fomc_post():
    cal = KRXCalendar.from_ibks_csv()
    assert cal.is_trading_day("2026-04-23")
    assert cal.is_trading_day("2026-10-12")
    # Year-end FOMC D-day must not be None
    feats_nov = cal.calendar_features("2026-11-10")
    assert feats_nov["cal_days_to_fomc"] is not None
    # On FOMC day at 09:00 KST, FOMC already announced at 03:00 KST
    feats_fomc = cal.calendar_features("2026-07-30")
    assert feats_fomc["cal_fomc_d0_post"] == 1
    assert feats_fomc["cal_days_to_fomc"] > 0


def test_timing_monday_friday_prep_and_utc_conversion():
    cal = KRXCalendar.from_ibks_csv()
    # Friday 17:30 prep for Monday 2026-07-06 -> usable on Monday 2026-07-06
    tr = resolve_timing(
        list_date="2026-07-06",
        calendar=cal,
        orig_filename="20260703173000000_ko.pdf",
        broker="IBK투자증권",
    )
    assert tr.usable_session == "2026-07-06"
    assert tr.cutoff_passed is True

    # UTC Z timestamp 2026-06-30T22:30:00Z == 2026-07-01T07:30:00+09:00
    dt_kst, ok = parse_pdf_creation_date_raw("D:20260630223000Z")
    assert ok is True
    assert dt_kst is not None and dt_kst.hour == 7 and dt_kst.day == 1


def test_funds_year_rollover_and_bounds():
    assert _resolve_md_to_iso(12, 30, "2026-01-02") == "2025-12-30"
    assert _resolve_md_to_iso(1, 2, "2026-01-05") == "2026-01-02"
    assert _resolve_md_to_iso(1, 2, "2026-01-05") > _resolve_md_to_iso(12, 30, "2026-01-02")
    # Reject Yuanta Type B garbage negative deposit (-36.0)
    assert _valid_funds_bounds(-36.0, -416.0, None, 0.1) is False
    assert _valid_funds_bounds(102267.0, 26416.0, 7024.0, 924.0) is True


def test_score_evidence_match_and_quote_hardening():
    txt = "펀더멘탈(경기, 이익)은 양호하나 위험선호심리를 불편하게 만드는 매크로 환경이 지속되며 -5% 하락 우려가 확대."
    # Sign preservation: +5% must NOT match -5%
    assert verify_evidence_quote("+5% 하락 우려가 확대", txt) == 0
    assert verify_evidence_quote("-5% 하락 우려가 확대", txt) == 1
    # Too short (<8 chars) rejected
    assert verify_evidence_quote("매크로 환경", txt) == 0
    # Score-evidence match: Run1=0, Run2=-0.5, Run3=-0.5 -> median=-0.5 MUST pick Run2/3 quote!
    recs = [
        LLMScoreRecord(
            doc_id="d1", risk=1, uncertainty=1, is_recap=0, macro_kr=0.0,
            evidence={"risk": "위험선호심리를 불편하게 만드는", "uncertainty": "불편하게 만드는 매크로 환경", "macro_kr": "펀더멘탈(경기, 이익)은 양호하나"},
        ),
        LLMScoreRecord(
            doc_id="d1", risk=1, uncertainty=1, is_recap=0, macro_kr=-0.5,
            evidence={"risk": "위험선호심리를 불편하게 만드는", "uncertainty": "불편하게 만드는 매크로 환경", "macro_kr": "위험선호심리를 불편하게 만드는 매크로 환경"},
        ),
        LLMScoreRecord(
            doc_id="d1", risk=1, uncertainty=1, is_recap=0, macro_kr=-0.5,
            evidence={"risk": "위험선호심리를 불편하게 만드는", "uncertainty": "불편하게 만드는 매크로 환경", "macro_kr": "위험선호심리를 불편하게 만드는 매크로 환경"},
        ),
    ]
    final_docs, _qa = aggregate_doc_runs({"d1": recs}, {"d1": txt})
    assert final_docs["d1"]["scores"]["macro_kr"] == -0.5
    assert "위험선호심리를 불편하게" in final_docs["d1"]["evidence"]["macro_kr"]


def test_parquet_no_null_column_types(tmp_path: Path):
    df = pd.DataFrame(
        [
            {"date": "2026-07-01", "cutoff_ts": "2026-07-01T09:00:00+09:00", "llm_outlook_mean": None, "llm_outlook_ok": 0},
            {"date": "2026-07-02", "cutoff_ts": "2026-07-02T09:00:00+09:00", "llm_outlook_mean": None, "llm_outlook_ok": 0},
        ]
    )
    pq = tmp_path / "test.parquet"
    _write_typed_parquet(df, pq)
    con = duckdb.connect()
    desc = con.execute(f"DESCRIBE SELECT * FROM '{pq.as_posix()}'").fetchall()
    con.close()
    types = {row[0]: row[1] for row in desc}
    assert types["llm_outlook_mean"] == "DOUBLE"
    assert types["llm_outlook_ok"] == "BIGINT"
