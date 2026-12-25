"""KOSPI 3년치 재무 피처 파이프라인 회귀 테스트."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from pipeline_fin.aggregate_daily import _write_typed_parquet, compute_daily_features
from pipeline_fin.config import DEFAULT_KRX_VAL, HEAD_FEATURES
from pipeline_fin.extract_facts import KrxCalendar


def _make_dummy_snapshot(
    corp: str,
    code: str,
    quarter: str,
    q_ord: int,
    first_rcept_dt: str,
    avail: str,
    rev: float,
    rev_py: float,
    op: float,
    op_py: float,
    is_later: bool = False,
) -> dict:
    return {
        "corp_code": corp,
        "common_cd": code,
        "name": f"Corp_{corp}",
        "bsns_year": quarter[:4],
        "period": "1Q",
        "quarter": quarter,
        "q_ord": q_ord,
        "fs_div": "CFS",
        "rcept_no": f"{first_rcept_dt}000001",
        "first_rcept_dt": first_rcept_dt,
        "available_session": avail,
        "is_later_version": is_later,
        "rev": rev,
        "rev_py": rev_py,
        "op": op,
        "op_py": op_py,
        "ni": op * 0.8,
        "ni_py": op_py * 0.8,
        "ni_owner": op * 0.8,
        "ni_owner_py": op_py * 0.8,
        "assets": rev * 5.0,
        "liab": rev * 2.0,
        "equity": rev * 3.0,
        "equity_owner": rev * 3.0,
        "curr_assets": rev * 2.0,
        "curr_liab": rev * 1.0,
        "cash": rev * 0.5,
        "ocf_3m": op * 0.9,
        "capex_3m": op * 0.3,
        "da_3m": op * 0.2,
        "ocf_ytd": op * 0.9,
        "capex_ytd": op * 0.3,
        "da_ytd": op * 0.2,
    }


def test_zero_lookahead_filing_day_excluded():
    """공시일 당일(first_rcept_dt == D)에는 절대 반영되지 않고 다음 거래일(D+1)부터 반영."""
    cal = KrxCalendar(["20240514", "20240516", "20240517"])
    assert cal.next_after("20240516") == "20240517"
    assert cal.next_after("20240515") == "20240516"  # 휴일 공시 -> 다음 거래일

    snaps = pd.DataFrame([
        _make_dummy_snapshot("C1", "005930", "2024Q1", 8097, "20240514", "20240516", 100.0, 80.0, 20.0, 10.0),
        _make_dummy_snapshot("C2", "000660", "2024Q1", 8097, "20240516", "20240517", 200.0, 100.0, 50.0, 10.0),
    ])
    _, raw = compute_daily_features(snaps, cal, "2024-05-16", "2024-05-17", min_firms=1)
    # 2024-05-16: C1만 반영 (C2는 5/16 공시라 5/17부터)
    r16 = raw[raw["date"] == "2024-05-16"].iloc[0]
    assert r16["fin_coverage_n"] == 1
    assert r16["fin_filings_d1"] == 1
    assert np.isclose(r16["fin_op_yoy"], 1.0)  # (20/10) - 1

    # 2024-05-17: C1 + C2 합산
    r17 = raw[raw["date"] == "2024-05-17"].iloc[0]
    assert r17["fin_coverage_n"] == 2
    assert r17["fin_filings_d1"] == 1
    assert np.isclose(r17["fin_op_yoy"], (70.0 / 20.0) - 1.0)


def test_matched_pair_and_ex_top2_separation():
    """동일 기업군 matched-pair YoY와 삼성/하닉(Top-2) 제외 성장률이 정확히 계산된다."""
    cal = KrxCalendar(["20240514", "20240516"])
    snaps = pd.DataFrame([
        # 삼성전자: OP 10 -> 30 (+200%)
        _make_dummy_snapshot("C1", "005930", "2024Q1", 8097, "20240514", "20240516", 100.0, 100.0, 30.0, 10.0),
        # 일반 기업: OP 10 -> 11 (+10%)
        _make_dummy_snapshot("C2", "000020", "2024Q1", 8097, "20240514", "20240516", 100.0, 100.0, 11.0, 10.0),
        # 전년 비교 없는 신규 기업 (matched-pair YoY에서 제외되어야 함)
        _make_dummy_snapshot("C3", "999999", "2024Q1", 8097, "20240514", "20240516", 500.0, np.nan, 100.0, np.nan),
    ])
    _, raw = compute_daily_features(snaps, cal, "2024-05-16", "2024-05-16", min_firms=1)
    r = raw.iloc[0]
    assert r["fin_coverage_n"] == 3
    assert r["fin_yoy_matched_n"] == 2
    assert np.isclose(r["fin_op_yoy"], (41.0 / 20.0) - 1.0)  # C3 제외!
    assert np.isclose(r["fin_op_yoy_ex_top2"], 0.10)  # C2만!


def test_parquet_has_no_null_column_types(tmp_path: Path):
    """전부 null인 컬럼도 DuckDB Parquet에 NULL 타입이 아닌 DOUBLE/BIGINT로 저장된다."""
    df = pd.DataFrame([{"date": "2024-05-16", "asof": "2024-05-14", "fin_ok": 1, "fin_op_yoy": None, "fin_filings_d1": 0}])
    p = tmp_path / "test.parquet"
    _write_typed_parquet(df, p)
    schema = duckdb.sql(f"DESCRIBE SELECT * FROM '{p.as_posix()}'").df()
    types = dict(zip(schema["column_name"], schema["column_type"]))
    assert types["fin_op_yoy"] == "DOUBLE"
    assert types["fin_filings_d1"] == "BIGINT"
    assert "NULL" not in types.values()


def test_real_krx_calendar_loads():
    """실제 kospi_valuation.parquet에서 2023-07 ~ 2026-12 거래일이 정상 로드된다."""
    cal = KrxCalendar.from_valuation_parquet(DEFAULT_KRX_VAL, extra_days=["20261201"])
    sess = cal.sessions_between("2023-07-03", "2026-12-01")
    assert len(sess) >= 800
    assert sess[0] == "20230703"
    assert sess[-1] == "20261201"
