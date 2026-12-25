"""일별 시점정합(Point-in-Time) KOSPI 재무 피처 집계 + 용주님용(Head/Raw) + 영환님용(Evidence)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from pipeline_fin.config import FEATURE_SPECS, HEAD_FEATURES, SCHEMA_VERSION, TOP2_CODES
from pipeline_fin.extract_facts import KrxCalendar

TRILLION = 1e12
BILLION = 1e9


def _clean_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (np.floating, float, int, np.integer)):
        fv = float(v)
        return round(fv, 6) if math.isfinite(fv) else None
    return None


def _safe_ratio(num: float, den: float, require_pos_den: bool = True) -> float | None:
    if not (math.isfinite(num) and math.isfinite(den)):
        return None
    if require_pos_den and den <= 0:
        return None
    if not require_pos_den and den == 0:
        return None
    return num / den


def compute_daily_features(
    snapshots: pd.DataFrame,
    cal: KrxCalendar,
    start_date: str,
    end_date: str,
    min_firms: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """모든 거래일 세션 D에 대해 available_session <= D 조건으로만 집계한다 (Zero Lookahead).

    속도 최적화: snapshots를 available_session 순으로 정렬하고 증분 포인터로 최신 회사 스냅샷 dict 갱신.
    """
    sessions = cal.sessions_between(start_date, end_date)
    if not sessions:
        raise ValueError(f"No KRX trading sessions between {start_date} and {end_date}")

    # available_session 오름차순 정렬
    snaps = snapshots.sort_values(["available_session", "q_ord"]).reset_index(drop=True)
    records = snaps.to_dict("records")
    n_rec = len(records)

    latest_by_corp: dict[str, dict] = {}
    ptr = 0

    raw_rows: list[dict] = []

    for s in sessions:
        s_iso = f"{s[:4]}-{s[4:6]}-{s[6:]}"
        asof = cal.prev_before(s)
        asof_iso = f"{asof[:4]}-{asof[4:6]}-{asof[6:]}"
        s_ts = pd.Timestamp(s)

        filings_today = 0
        while ptr < n_rec and records[ptr]["available_session"] <= s:
            r = records[ptr]
            if r["available_session"] == s:
                filings_today += 1
            c = r["corp_code"]
            prev = latest_by_corp.get(c)
            # 더 최신 분기이거나 같은 분기의 후속 판이면 갱신
            if prev is None or r["q_ord"] >= prev["q_ord"]:
                latest_by_corp[c] = r
            ptr += 1

        n_firms = len(latest_by_corp)
        if n_firms < min_firms:
            row = {"date": s_iso, "asof": asof_iso, "fin_ok": 0}
            for spec in FEATURE_SPECS:
                row[spec["name"]] = 0 if spec["unit"] == "count" else None
            row["fin_filings_d1"] = filings_today
            row["fin_coverage_n"] = n_firms
            raw_rows.append(row)
            continue

        cur = list(latest_by_corp.values())

        # 1) Matched-pair 매출·영업이익·순이익 (IS)
        rev_sum = rev_py_sum = 0.0
        rev_ex2_sum = rev_ex2_py_sum = 0.0
        op_sum = op_py_sum = 0.0
        op_ex2_sum = op_ex2_py_sum = 0.0
        ni_sum = ni_py_sum = 0.0

        # Margin matched-pair (rev > 0 & op/ni valid both years)
        opm_op = opm_rev = opm_op_py = opm_rev_py = 0.0
        npm_ni = npm_rev = npm_ni_py = npm_rev_py = 0.0

        # EBITDA & ROE & CF & BS
        ebitda_num = ebitda_rev = 0.0
        roe_ni = roe_eq = 0.0
        ocf_ni_ocf = ocf_ni_ni = 0.0
        fcf_num = fcf_rev = 0.0
        capex_num = capex_rev = 0.0
        accr_num = accr_assets = 0.0

        liab_sum = eq_sum = 0.0
        ca_sum = cl_sum = 0.0
        cash_sum = assets_sum = 0.0

        # Breadth & Concentration
        n_op_pair = n_op_up = n_turn_prof = n_turn_loss = 0
        n_rev_pair = n_rev_up = 0
        n_op_valid = n_op_pos = 0
        pos_ops: list[tuple[str, float]] = []

        # Audit / Age
        ages: list[int] = []
        n_amended = 0
        tot_rev_all = tot_op_all = tot_ni_all = 0.0

        for r in cur:
            code = r["common_cd"]
            is_top2 = code in TOP2_CODES
            rev = r["rev"]
            rev_py = r["rev_py"]
            op = r["op"]
            op_py = r["op_py"]
            ni = r["ni"]
            ni_py = r["ni_py"]
            ni_o = r["ni_owner"]
            eq_o = r["equity_owner"]
            assets = r["assets"]
            liab = r["liab"]
            eq = r["equity"]
            ca = r["curr_assets"]
            cl = r["curr_liab"]
            cash = r["cash"]
            ocf3 = r["ocf_3m"]
            capex3 = r["capex_3m"]
            da3 = r["da_3m"]

            if r["is_later_version"]:
                n_amended += 1
            ages.append(int((s_ts - pd.Timestamp(r["first_rcept_dt"])).days))

            if pd.notna(rev):
                tot_rev_all += rev
            if pd.notna(op):
                tot_op_all += op
                n_op_valid += 1
                if op > 0:
                    n_op_pos += 1
                    pos_ops.append((code, op))
            if pd.notna(ni):
                tot_ni_all += ni

            # Matched-pair Rev
            if pd.notna(rev) and pd.notna(rev_py) and rev > 0 and rev_py > 0:
                rev_sum += rev
                rev_py_sum += rev_py
                n_rev_pair += 1
                if rev > rev_py:
                    n_rev_up += 1
                if not is_top2:
                    rev_ex2_sum += rev
                    rev_ex2_py_sum += rev_py

            # Matched-pair OP
            if pd.notna(op) and pd.notna(op_py):
                op_sum += op
                op_py_sum += op_py
                n_op_pair += 1
                if op > op_py:
                    n_op_up += 1
                if op_py <= 0 and op > 0:
                    n_turn_prof += 1
                elif op_py > 0 and op <= 0:
                    n_turn_loss += 1
                if not is_top2:
                    op_ex2_sum += op
                    op_ex2_py_sum += op_py

            # Matched-pair NI
            if pd.notna(ni) and pd.notna(ni_py):
                ni_sum += ni
                ni_py_sum += ni_py

            # Matched-pair Margins
            if pd.notna(rev) and pd.notna(rev_py) and rev > 0 and rev_py > 0:
                if pd.notna(op) and pd.notna(op_py):
                    opm_op += op
                    opm_rev += rev
                    opm_op_py += op_py
                    opm_rev_py += rev_py
                if pd.notna(ni) and pd.notna(ni_py):
                    npm_ni += ni
                    npm_rev += rev
                    npm_ni_py += ni_py
                    npm_rev_py += rev_py

            # EBITDA margin
            if pd.notna(op) and pd.notna(da3) and pd.notna(rev) and rev > 0:
                ebitda_num += op + da3
                ebitda_rev += rev

            # ROE (annualized)
            if pd.notna(ni_o) and pd.notna(eq_o) and eq_o > 0:
                roe_ni += ni_o
                roe_eq += eq_o

            # Cash flow quality
            if pd.notna(ocf3) and pd.notna(ni):
                ocf_ni_ocf += ocf3
                ocf_ni_ni += ni
            if pd.notna(ocf3) and pd.notna(capex3) and pd.notna(rev) and rev > 0:
                fcf_num += ocf3 - capex3
                fcf_rev += rev
                capex_num += capex3
                capex_rev += rev
            if pd.notna(ni) and pd.notna(ocf3) and pd.notna(assets) and assets > 0:
                accr_num += ni - ocf3
                accr_assets += assets

            # Solvency / Liquidity
            if pd.notna(liab) and pd.notna(eq) and eq > 0:
                liab_sum += liab
                eq_sum += eq
            if pd.notna(ca) and pd.notna(cl) and cl > 0:
                ca_sum += ca
                cl_sum += cl
            if pd.notna(cash) and pd.notna(assets) and assets > 0:
                cash_sum += cash
                assets_sum += assets

        # Concentration (Top-2, Top-10 share of positive OP)
        pos_op_total = sum(v for _, v in pos_ops)
        top2_op = sum(v for c, v in pos_ops if c in TOP2_CODES)
        top10_op = sum(v for _, v in sorted(pos_ops, key=lambda x: x[1], reverse=True)[:10])

        opm_now = _safe_ratio(opm_op, opm_rev)
        opm_prev = _safe_ratio(opm_op_py, opm_rev_py)
        npm_now = _safe_ratio(npm_ni, npm_rev)
        npm_prev = _safe_ratio(npm_ni_py, npm_rev_py)

        row = {
            "date": s_iso,
            "asof": asof_iso,
            "fin_ok": 1,
            # Growth
            "fin_rev_yoy": _clean_float(_safe_ratio(rev_sum, rev_py_sum) - 1.0 if _safe_ratio(rev_sum, rev_py_sum) is not None else None),
            "fin_op_yoy": _clean_float(_safe_ratio(op_sum, op_py_sum) - 1.0 if _safe_ratio(op_sum, op_py_sum) is not None else None),
            "fin_ni_yoy": _clean_float(_safe_ratio(ni_sum, ni_py_sum) - 1.0 if _safe_ratio(ni_sum, ni_py_sum) is not None else None),
            "fin_rev_yoy_ex_top2": _clean_float(_safe_ratio(rev_ex2_sum, rev_ex2_py_sum) - 1.0 if _safe_ratio(rev_ex2_sum, rev_ex2_py_sum) is not None else None),
            "fin_op_yoy_ex_top2": _clean_float(_safe_ratio(op_ex2_sum, op_ex2_py_sum) - 1.0 if _safe_ratio(op_ex2_sum, op_ex2_py_sum) is not None else None),
            # Profitability
            "fin_opm": _clean_float(opm_now),
            "fin_opm_yoy_pp": _clean_float((opm_now - opm_prev) if (opm_now is not None and opm_prev is not None) else None),
            "fin_npm": _clean_float(npm_now),
            "fin_npm_yoy_pp": _clean_float((npm_now - npm_prev) if (npm_now is not None and npm_prev is not None) else None),
            "fin_ebitda_margin": _clean_float(_safe_ratio(ebitda_num, ebitda_rev)),
            "fin_roe_ann": _clean_float(_safe_ratio(4.0 * roe_ni, roe_eq)),
            # Cash Flow & Quality
            "fin_ocf_to_ni": _clean_float(_safe_ratio(ocf_ni_ocf, ocf_ni_ni, require_pos_den=True)),
            "fin_fcf_margin": _clean_float(_safe_ratio(fcf_num, fcf_rev)),
            "fin_capex_to_rev": _clean_float(_safe_ratio(capex_num, capex_rev)),
            "fin_accruals_ratio": _clean_float(_safe_ratio(accr_num, accr_assets)),
            # Solvency
            "fin_debt_to_equity": _clean_float(_safe_ratio(liab_sum, eq_sum)),
            "fin_current_ratio": _clean_float(_safe_ratio(ca_sum, cl_sum)),
            "fin_cash_to_assets": _clean_float(_safe_ratio(cash_sum, assets_sum)),
            # Breadth & Concentration
            "fin_breadth_op_up": _clean_float(n_op_up / n_op_pair if n_op_pair > 0 else None),
            "fin_breadth_rev_up": _clean_float(n_rev_up / n_rev_pair if n_rev_pair > 0 else None),
            "fin_breadth_profit": _clean_float(n_op_pos / n_op_valid if n_op_valid > 0 else None),
            "fin_turn_profit_share": _clean_float(n_turn_prof / n_op_pair if n_op_pair > 0 else None),
            "fin_turn_loss_share": _clean_float(n_turn_loss / n_op_pair if n_op_pair > 0 else None),
            "fin_top2_op_share": _clean_float(_safe_ratio(top2_op, pos_op_total)),
            "fin_top10_op_share": _clean_float(_safe_ratio(top10_op, pos_op_total)),
            # Activity & Audit
            "fin_filings_d1": int(filings_today),
            "fin_days_since_filing_med": _clean_float(float(np.median(ages)) if ages else None),
            "fin_coverage_n": int(n_firms),
            "fin_yoy_matched_n": int(n_op_pair),
            "fin_amended_share": _clean_float(n_amended / n_firms if n_firms > 0 else None),
            # Raw Level (Trillion KRW)
            "fin_rev_sum_krw_t": _clean_float(tot_rev_all / TRILLION),
            "fin_op_sum_krw_t": _clean_float(tot_op_all / TRILLION),
            "fin_ni_sum_krw_t": _clean_float(tot_ni_all / TRILLION),
        }
        raw_rows.append(row)

    df_raw = pd.DataFrame(raw_rows)
    head_cols = ["date", "asof", "fin_ok"] + HEAD_FEATURES
    df_head = df_raw[head_cols].copy()
    return df_head, df_raw


def _write_typed_parquet(df: pd.DataFrame, path: Path) -> None:
    """All-null 컬럼이 DuckDB NULL 타입이 되지 않도록 명시적 타입 캐스팅 후 Parquet 저장."""
    out = df.copy()
    int_cols = {"fin_ok", "fin_filings_d1", "fin_coverage_n", "fin_yoy_matched_n"}
    str_cols = {"date", "asof"}
    for col in out.columns:
        if col in str_cols:
            out[col] = out[col].astype(str)
        elif col in int_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    con = duckdb.connect()
    con.register("tmp_df", out)
    con.execute(f"COPY tmp_df TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()


def save_daily_outputs(df_head: pd.DataFrame, df_raw: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, df in (("daily_kospi_fin_head", df_head), ("daily_kospi_fin_raw", df_raw)):
        df.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
        _write_typed_parquet(df, out_dir / f"{stem}.parquet")
        records = []
        for rec in df.to_dict("records"):
            cleaned = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in rec.items()}
            records.append(cleaned)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "table": stem,
            "n_days": len(records),
            "date_min": records[0]["date"] if records else None,
            "date_max": records[-1]["date"] if records else None,
            "rows": records,
        }
        (out_dir / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_evidence_jsonl(snapshots: pd.DataFrame, out_path: Path) -> int:
    """영환님 리포트 근거 DB용 회사×분기 재무 공시 근거 JSONL 저장."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in snapshots.itertuples(index=False):
            op_yoy = None
            if pd.notna(r.op) and pd.notna(r.op_py) and r.op_py > 0:
                op_yoy = round(float(r.op / r.op_py - 1.0), 4)
            opm = None
            if pd.notna(r.op) and pd.notna(r.rev) and r.rev > 0:
                opm = round(float(r.op / r.rev), 4)
            rec = {
                "schema_version": SCHEMA_VERSION,
                "rcept_no": r.rcept_no,
                "corp_code": r.corp_code,
                "common_cd": r.common_cd,
                "name": r.name,
                "quarter": r.quarter,
                "fs_div": r.fs_div,
                "first_rcept_dt": f"{r.first_rcept_dt[:4]}-{r.first_rcept_dt[4:6]}-{r.first_rcept_dt[6:]}",
                "available_session": f"{r.available_session[:4]}-{r.available_session[4:6]}-{r.available_session[6:]}",
                "is_later_version": bool(r.is_later_version),
                "rev_krw_b": round(float(r.rev) / BILLION, 2) if pd.notna(r.rev) else None,
                "op_krw_b": round(float(r.op) / BILLION, 2) if pd.notna(r.op) else None,
                "ni_krw_b": round(float(r.ni) / BILLION, 2) if pd.notna(r.ni) else None,
                "op_yoy": op_yoy,
                "opm": opm,
                "ocf_3m_krw_b": round(float(r.ocf_3m) / BILLION, 2) if pd.notna(r.ocf_3m) else None,
                "capex_3m_krw_b": round(float(r.capex_3m) / BILLION, 2) if pd.notna(r.capex_3m) else None,
                "da_3m_krw_b": round(float(r.da_3m) / BILLION, 2) if pd.notna(r.da_3m) else None,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n
