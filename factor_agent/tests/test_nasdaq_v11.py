"""Regression test suite for NASDAQ Unstructured Feature Pipeline v1.1."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from pipeline_nasdaq.aggregate_us import _write_typed_parquet_us
from pipeline_nasdaq.calendar_us import USCalendar
from pipeline_nasdaq.extract_tavily import clean_tavily_body, normalize_unicode_en
from pipeline_nasdaq.llm_scorer_us import (
    NasdaqLLMScoreRecord,
    aggregate_doc_runs_us,
    verify_evidence_quote_en,
)
from pipeline_nasdaq.qa_report_us import check_zero_cliff
from pipeline_nasdaq.timing_us import cutoff_iso_et, resolve_et_timing


def test_us_calendar_fomc_cpi_nfp_and_year_end():
    cal = USCalendar.from_ixic_json()
    days_3y = cal.slice_days("2023-12-10", "2026-12-09")
    assert len(days_3y) == 752

    # FOMC decision day (2026-07-29 14:00 ET) -> at 09:00 ET, days_to_fomc == 0, d1_post == 0
    f_d0 = cal.calendar_features("2026-07-29")
    assert f_d0["cal_days_to_fomc"] == 0
    assert f_d0["cal_fomc_d1_post"] == 0
    # Next trading day (2026-07-30) -> d1_post == 1
    f_d1 = cal.calendar_features("2026-07-30")
    assert f_d1["cal_fomc_d1_post"] == 1

    # CPI release day (2026-07-14 08:30 ET) -> at 09:00 ET already posted!
    c_d0 = cal.calendar_features("2026-07-14")
    assert c_d0["cal_macro_d0_post"] == 1
    assert c_d0["cal_days_to_cpi"] > 0

    # Year-end 2026-12-09 must have non-null countdowns
    ye = cal.calendar_features("2026-12-09")
    assert ye["cal_days_to_fomc"] == 0  # 2026-12-09 is an FOMC day!
    assert ye["cal_days_to_cpi"] is not None and ye["cal_days_to_cpi"] > 0
    assert ye["cal_days_to_nfp"] is not None and ye["cal_days_to_nfp"] > 0


def test_et_timing_dst_and_midnight_rollover():
    cal = USCalendar.from_ixic_json()
    # EST winter (-05:00) vs EDT summer (-04:00)
    assert cutoff_iso_et("2026-01-28").endswith("-05:00")
    assert cutoff_iso_et("2026-07-29").endswith("-04:00")

    # 2026-07-29 12:59:59Z == 08:59:59 EDT -> usable on 2026-07-29
    tr_pre = resolve_et_timing("2026-07-29T12:59:59+00:00", cal)
    assert tr_pre.usable_session == "2026-07-29"
    assert tr_pre.cutoff_passed is True

    # 2026-07-29 13:00:01Z == 09:00:01 EDT -> rolled to 2026-07-30
    tr_post = resolve_et_timing("2026-07-29T13:00:01+00:00", cal)
    assert tr_post.usable_session == "2026-07-30"
    assert tr_post.cutoff_passed is True

    # Midnight UTC -> date_only -> rolled to next_trading_day
    tr_mid = resolve_et_timing("2026-07-29T00:00:00+00:00", cal)
    assert tr_mid.time_basis == "date_only"
    assert tr_mid.usable_session == "2026-07-30"
    assert tr_mid.cutoff_passed is True

    # Midnight ET stored in UTC (04:00:00Z in EDT) -> date_only -> rolled to next_trading_day
    tr_mid_et = resolve_et_timing("2026-07-31T04:00:00+00:00", cal)
    assert tr_mid_et.time_basis == "date_only"
    assert tr_mid_et.usable_session == "2026-08-03"
    assert tr_mid_et.cutoff_passed is True

    # Tavily uniform T-1 (force_t_minus_1=True): even 05:00 EDT rolls to next_trading_day
    tr_t1 = resolve_et_timing("2026-07-29T09:00:00+00:00", cal, force_t_minus_1=True)
    assert tr_t1.time_basis == "uniform_t_minus_1"
    assert tr_t1.usable_session == "2026-07-30"
    assert tr_t1.cutoff_passed is True


def test_tavily_paywall_and_unicode_cleaning():
    wsj_stub = (
        "Menu Search Sign In Subscribe " + ("Market Data Ticker " * 20)
        + "\nSubscribe to read the full story. Already a subscriber? Sign in to continue reading."
    )
    txt, rej = clean_tavily_body(wsj_stub, "", "WSJ Stub")
    assert rej == "paywall_stub" and txt == ""

    raw = "Fed\u00a0officials said \u201clater this \u200byear\u201d yields fell -5% on disinflation."
    norm = normalize_unicode_en(raw)
    assert "\u200b" not in norm and "\u00a0" not in norm
    assert '"later this year"' in norm and "-5%" in norm


def test_english_quote_verification_sign_preservation_and_score_match():
    txt = (
        "Federal Reserve officials signaled \u201celevated economic uncertainty\u201d "
        "and warned that core inflation remains sticky with a -5% downside risk to tech margins."
    )
    # Sign preservation: +5% must NOT match -5%
    assert verify_evidence_quote_en("+5% downside risk to tech margins", txt) == 0
    assert verify_evidence_quote_en("-5% downside risk to tech margins", txt) == 1
    # Curly quotes & Unicode normalized match
    assert verify_evidence_quote_en('signaled "elevated economic uncertainty"', txt) == 1
    # Too short (<3 words) rejected
    assert verify_evidence_quote_en("elevated uncertainty", txt) == 0

    # Score-evidence match: Run1=0.0, Run2=+0.5, Run3=+0.5 -> median=+0.5 MUST pick Run2/3 quote
    recs = [
        NasdaqLLMScoreRecord(
            doc_id="tv_1", risk=2, uncertainty=2, is_recap=0, inflation_us=0.0,
            evidence={"risk": "-5% downside risk to tech margins", "uncertainty": 'signaled "elevated economic uncertainty"', "inflation_us": "Federal Reserve officials signaled"},
        ),
        NasdaqLLMScoreRecord(
            doc_id="tv_1", risk=2, uncertainty=2, is_recap=0, inflation_us=0.5,
            evidence={"risk": "-5% downside risk to tech margins", "uncertainty": 'signaled "elevated economic uncertainty"', "inflation_us": "core inflation remains sticky with"},
        ),
        NasdaqLLMScoreRecord(
            doc_id="tv_1", risk=2, uncertainty=2, is_recap=0, inflation_us=0.5,
            evidence={"risk": "-5% downside risk to tech margins", "uncertainty": 'signaled "elevated economic uncertainty"', "inflation_us": "core inflation remains sticky with"},
        ),
    ]
    final_docs, _qa = aggregate_doc_runs_us({"tv_1": recs}, {"tv_1": txt})
    assert final_docs["tv_1"]["scores"]["inflation_us"] == 0.5
    assert "core inflation remains sticky" in final_docs["tv_1"]["evidence"]["inflation_us"]
    assert final_docs["tv_1"]["evidence_checked"]["inflation_us"] == 1


def test_zero_cliff_gate_and_parquet_types(tmp_path: Path):
    rows = [
        {"date": f"2026-09-0{i}", "cutoff_ts": f"2026-09-0{i}T09:00:00-04:00", "head_ok_col": 1.0, "head_cliff_col": 2.0}
        for i in range(1, 7)
    ] + [
        {"date": f"2026-10-0{i}", "cutoff_ts": f"2026-10-0{i}T09:00:00-04:00", "head_ok_col": 1.5, "head_cliff_col": None}
        for i in range(1, 7)
    ]
    assert check_zero_cliff(rows) == ["head_cliff_col"]

    df = pd.DataFrame(
        [
            {"date": "2026-07-01", "cutoff_ts": "2026-07-01T09:00:00-04:00", "llm_fed_policy_mean": None, "llm_fed_policy_ok": 0},
            {"date": "2026-07-02", "cutoff_ts": "2026-07-02T09:00:00-04:00", "llm_fed_policy_mean": None, "llm_fed_policy_ok": 0},
        ]
    )
    pq = tmp_path / "nasdaq_test.parquet"
    _write_typed_parquet_us(df, pq)
    con = duckdb.connect()
    desc = con.execute(f"DESCRIBE SELECT * FROM '{pq.as_posix()}'").fetchall()
    con.close()
    types = {row[0]: row[1] for row in desc}
    assert types["llm_fed_policy_mean"] == "DOUBLE"
    assert types["llm_fed_policy_ok"] == "BIGINT"
