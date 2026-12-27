"""Unified NASDAQ daily feature aggregator (raw + Zero-Cliff head_3y & head_2026) & doc_evidence exporter (v1.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .config import (
    DIR_FIELDS,
    SCHEMA_VERSION,
    TIER_B_END,
    TIER_B_START,
    VOL_FIELDS,
)
from .timing_us import cutoff_iso_et

DIR_PREFIX_US = {
    "outlook_ndx": "llm_outlook_ndx",
    "fed_policy": "llm_fed_policy",
    "inflation_us": "llm_inflation_us",
    "macro_us": "llm_macro_us",
    "bigtech_earn": "llm_bigtech_earn",
    "ai_capex": "llm_ai_capex",
    "tariff_reg": "llm_tariff_reg",
}


def aggregate_daily_llm_us(
    target_dates: list[str],
    doc_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate document-level v1.1-NASDAQ LLM scores with separated outlook vs recap volatility."""
    by_day: dict[str, list[dict[str, Any]]] = {d: [] for d in target_dates}
    for drec in doc_records:
        sess = drec.get("usable_session")
        if sess in by_day and drec["doc_id"] in scored_docs:
            by_day[sess].append(drec)

    daily: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        in_tier_b = TIER_B_START <= d <= TIER_B_END
        docs_today = by_day[d]
        n_docs = len(docs_today)

        row: dict[str, Any] = {
            "llm_block_ok": 1 if (in_tier_b and n_docs > 0) else 0,
            "llm_n_docs": n_docs if in_tier_b else None,
            "llm_n_outlook_docs": 0 if in_tier_b else None,
            "llm_recap_share": (0.0 if n_docs == 0 else None) if in_tier_b else None,
            "llm_u_dict_mean": None,
            "llm_risk_outlook_mean": None,
            "llm_risk_outlook_max": None,
            "llm_risk_recap_mean": None,
            "llm_risk_ok": 0,
            "llm_uncert_outlook_mean": None,
            "llm_uncert_outlook_max": None,
            "llm_uncert_recap_mean": None,
            "llm_uncert_ok": 0,
        }
        for _f, pref in DIR_PREFIX_US.items():
            row[f"{pref}_mean"] = None
            row[f"{pref}_n"] = 0 if in_tier_b else None
            row[f"{pref}_ok"] = 0

        if not in_tier_b or n_docs == 0:
            daily[d] = row
            continue

        scores_list = [scored_docs[dr["doc_id"]]["scores"] for dr in docs_today]
        outlook_scores = [sc for sc in scores_list if sc["is_recap"] == 0]
        recap_scores = [sc for sc in scores_list if sc["is_recap"] == 1]

        row["llm_n_outlook_docs"] = len(outlook_scores)
        row["llm_recap_share"] = round(len(recap_scores) / n_docs, 4)

        u_vals = [dr["u_dict_ratio"] for dr in docs_today if dr.get("u_dict_ratio") is not None]
        if u_vals:
            row["llm_u_dict_mean"] = round(sum(u_vals) / len(u_vals), 5)

        if outlook_scores:
            r_out = [sc["risk"] for sc in outlook_scores]
            u_out = [sc["uncertainty"] for sc in outlook_scores]
            row["llm_risk_outlook_mean"] = round(sum(r_out) / len(r_out), 4)
            row["llm_risk_outlook_max"] = max(r_out)
            row["llm_uncert_outlook_mean"] = round(sum(u_out) / len(u_out), 4)
            row["llm_uncert_outlook_max"] = max(u_out)
            row["llm_risk_ok"] = 1
            row["llm_uncert_ok"] = 1
        if recap_scores:
            r_rec = [sc["risk"] for sc in recap_scores]
            u_rec = [sc["uncertainty"] for sc in recap_scores]
            row["llm_risk_recap_mean"] = round(sum(r_rec) / len(r_rec), 4)
            row["llm_uncert_recap_mean"] = round(sum(u_rec) / len(u_rec), 4)

        for f, pref in DIR_PREFIX_US.items():
            vals = [sc[f] for sc in outlook_scores if sc[f] is not None]
            if vals:
                row[f"{pref}_mean"] = round(sum(vals) / len(vals), 4)
                row[f"{pref}_n"] = len(vals)
                row[f"{pref}_ok"] = 1

        daily[d] = row
    return daily


def build_unified_daily_rows_us(
    target_dates: list[str],
    sec_cnts: dict[str, dict[str, Any]],
    cal_feats: dict[str, dict[str, Any]],
    tavily_cnts: dict[str, dict[str, Any]],
    fh_feats: dict[str, dict[str, Any]],
    llm_daily: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (raw_rows, head_3y_rows, head_2026_rows).

    Zero-Cliff rule:
    - head_3y_rows contains ONLY Tier A (752d continuous: SEC submissions.zip + US calendar).
    - head_2026_rows contains ONLY Tier A + Tier B (236d continuous in 2026: + Tavily LLM).
    - Tier C (Finnhub, ending 2026-09-30) NEVER enters either Head table.
    """
    raw_rows: list[dict[str, Any]] = []
    head_3y_rows: list[dict[str, Any]] = []
    head_2026_rows: list[dict[str, Any]] = []

    for d in target_dates:
        rec: dict[str, Any] = {
            "date": d,
            "cutoff_ts": cutoff_iso_et(d),
            "version": SCHEMA_VERSION,
        }
        for src in (
            sec_cnts.get(d, {}),
            cal_feats.get(d, {}),
            tavily_cnts.get(d, {}),
            fh_feats.get(d, {}),
            llm_daily.get(d, {}),
        ):
            for k, v in src.items():
                if not k.startswith("_"):
                    rec[k] = v
        raw_rows.append(rec)

        # Tier A stationary transforms for 3Y Head
        sec_ok = rec.get("cnt_sec_ok") == 1
        n_earn = rec.get("cnt_sec_8k_earn_t1")
        n_lead = rec.get("cnt_sec_8k_leaders_t1")
        n_shock = None
        if sec_ok:
            n_shock = int(rec.get("cnt_sec_8k_205_t1") or 0) + int(rec.get("cnt_sec_8k_402_t1") or 0) + int(
                rec.get("cnt_sec_8k_502_t1") or 0
            )
        fomc_d = rec.get("cal_days_to_fomc")
        cpi_d = rec.get("cal_days_to_cpi")
        nfp_d = rec.get("cal_days_to_nfp")

        h3y = {
            "date": d,
            "cutoff_ts": rec["cutoff_ts"],
            "head_sec_8k_earn_log_t1": round(math.log1p(n_earn), 4) if (sec_ok and n_earn is not None) else None,
            "head_sec_8k_earn_ah_share": rec.get("cnt_sec_8k_earn_ah_share"),
            "head_sec_8k_leaders_t1": n_lead if sec_ok else None,
            "head_sec_8k_shock_t1": n_shock,
            "head_fomc_proximity": round(1.0 / (1.0 + fomc_d), 4) if fomc_d is not None else None,
            "head_fomc_d1_post": rec.get("cal_fomc_d1_post"),
            "head_cpi_proximity": round(1.0 / (1.0 + cpi_d), 4) if cpi_d is not None else None,
            "head_nfp_proximity": round(1.0 / (1.0 + nfp_d), 4) if nfp_d is not None else None,
            "head_macro_d0_post": rec.get("cal_macro_d0_post"),
            "head_opex_d0": rec.get("cal_opex_d0"),
        }
        head_3y_rows.append(h3y)

        # Tier A + Tier B slim head (strictly 2026-01-02 ~ 2026-12-09)
        if TIER_B_START <= d <= TIER_B_END:
            # Equity-supportive composite direction:
            # +1 for bullish/growth/earnings/AI, -1 for hawkish Fed / hotter inflation / tighter tariffs
            comp_vals: list[float] = []
            for col, sign in (
                ("llm_outlook_ndx_mean", 1.0),
                ("llm_macro_us_mean", 1.0),
                ("llm_bigtech_earn_mean", 1.0),
                ("llm_ai_capex_mean", 1.0),
                ("llm_fed_policy_mean", -1.0),
                ("llm_inflation_us_mean", -1.0),
                ("llm_tariff_reg_mean", -1.0),
            ):
                v = rec.get(col)
                if v is not None:
                    comp_vals.append(sign * float(v))

            tv_tot = rec.get("cnt_tavily_total_t1")
            h26 = {
                **h3y,
                "head_tavily_total_log_t1": round(math.log1p(tv_tot), 4) if tv_tot is not None else None,
                "head_llm_risk_outlook": rec.get("llm_risk_outlook_mean"),
                "head_llm_uncert_outlook": rec.get("llm_uncert_outlook_mean"),
                "head_llm_risk_recap": rec.get("llm_risk_recap_mean"),
                "head_llm_dir_composite": round(sum(comp_vals) / len(comp_vals), 4) if comp_vals else None,
                "head_llm_fed_policy": rec.get("llm_fed_policy_mean"),
                "head_llm_ai_capex": rec.get("llm_ai_capex_mean"),
                "head_llm_n_outlook": rec.get("llm_n_outlook_docs"),
            }
            head_2026_rows.append(h26)

    return raw_rows, head_3y_rows, head_2026_rows


def build_doc_evidence_rows_us(
    doc_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Produce Younghwan's NASDAQ doc-level evidence JSONL with (doc_id, element, version, date) uniqueness."""
    out: list[dict[str, Any]] = []
    for dr in doc_records:
        did = dr["doc_id"]
        if did not in scored_docs:
            continue
        sd = scored_docs[did]
        scores = sd["scores"]
        is_recap = scores["is_recap"]
        for field in VOL_FIELDS + DIR_FIELDS:
            val = scores[field]
            if field in DIR_FIELDS and is_recap == 1:
                continue
            ev_q = sd["evidence"].get(field)
            ev_ok = sd["evidence_checked"].get(field, 0)
            mentioned = 1 if (val is not None and not (field in VOL_FIELDS and val == 0)) else 0
            status = "ok" if (mentioned == 0 or ev_ok == 1) else "hold"
            out.append(
                {
                    "doc_id": did,
                    "doc_date": dr["doc_date"],
                    "asof_date": dr["doc_date"],
                    "available_at": dr.get("available_at"),
                    "time_basis": dr.get("time_basis"),
                    "source": "tavily",
                    "publisher": dr["publisher"],
                    "query_id": dr["query_id"],
                    "url": dr["url"],
                    "title": dr["title"],
                    "element": f"llm_{field}",
                    "version": SCHEMA_VERSION,
                    "date": dr["usable_session"],
                    "value": val,
                    "mentioned": mentioned,
                    "evidence": ev_q,
                    "evidence_checked": ev_ok,
                    "calls": sd["calls"].get(field, []),
                    "status": status,
                }
            )

    seen_keys: set[tuple[str, str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for r in out:
        k = (str(r["doc_id"]), str(r["element"]), str(r["version"]), str(r["date"]))
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(r)
    return deduped


def _write_typed_parquet_us(df: pd.DataFrame, out_path: Path) -> None:
    """Explicitly cast all columns to float64 / Int64 / string so DuckDB Parquet never stores NULL type."""
    if df.empty:
        return
    typed = df.copy()
    str_cols = {"date", "cutoff_ts", "version"}
    int_exact = {
        "cnt_sec_8k_earn_t1", "cnt_sec_8k_earn_ah_t1", "cnt_sec_8k_leaders_t1",
        "cnt_sec_8k_101_t1", "cnt_sec_8k_205_t1", "cnt_sec_8k_402_t1", "cnt_sec_8k_502_t1",
        "cnt_tavily_total_t1", "cnt_fh_nasdaq_t1", "cnt_fh_leaders_t1",
        "cnt_fh_pt_up_t1", "cnt_fh_pt_down_t1",
        "cal_days_to_fomc", "cal_fomc_d1_post", "cal_days_to_cpi",
        "cal_days_to_nfp", "cal_macro_d0_post", "cal_opex_d0",
        "llm_n_docs", "llm_n_outlook_docs",
        "head_sec_8k_leaders_t1", "head_sec_8k_shock_t1",
        "head_fomc_d1_post", "head_macro_d0_post", "head_opex_d0", "head_llm_n_outlook",
    }
    for col in typed.columns:
        if col in str_cols:
            typed[col] = typed[col].astype("string")
        elif col.endswith("_ok") or col.endswith("_n") or col in int_exact:
            typed[col] = pd.to_numeric(typed[col], errors="coerce").astype("Int64")
        else:
            typed[col] = pd.to_numeric(typed[col], errors="coerce").astype("float64")

    con = duckdb.connect()
    con.register("typed_df", typed)
    escaped = out_path.as_posix().replace("'", "''")
    con.execute(f"COPY typed_df TO '{escaped}' (FORMAT PARQUET)")
    con.close()


def _export_table_triplet(
    out_dir: Path,
    stem: str,
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Path]:
    j_path = out_dir / f"{stem}.json"
    j_path.write_text(
        json.dumps({**meta, "n_days": len(rows), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    df = pd.DataFrame(rows)
    c_path = out_dir / f"{stem}.csv"
    df.to_csv(c_path, index=False, encoding="utf-8-sig")
    p_path = out_dir / f"{stem}.parquet"
    _write_typed_parquet_us(df, p_path)
    return {f"{stem}_json": j_path, f"{stem}_csv": c_path, f"{stem}_parquet": p_path}


def export_outputs_us(
    out_dir: Path,
    raw_rows: list[dict[str, Any]],
    head_3y_rows: list[dict[str, Any]],
    head_2026_rows: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    schema_obj: dict[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    paths.update(
        _export_table_triplet(
            out_dir,
            "daily_nasdaq_unstructured",
            raw_rows,
            {
                "index": "NASDAQ",
                "version": SCHEMA_VERSION,
                "cutoff_rule": "D 09:00:00 America/New_York (DST-aware ET)",
                "missing_policy": "null_with_ok_flag",
            },
        )
    )
    paths.update(
        _export_table_triplet(
            out_dir,
            "daily_nasdaq_head_3y",
            head_3y_rows,
            {
                "index": "NASDAQ",
                "version": SCHEMA_VERSION,
                "purpose": "slim_stationary_head_3y_tier_a_only",
            },
        )
    )
    if head_2026_rows:
        paths.update(
            _export_table_triplet(
                out_dir,
                # 기사 채점 구간을 2026년 앞까지 넓혀 돌렸으면(NASDAQ_TIER_B_START) 3년짜리 표이므로 이름을 달리한다
                "daily_nasdaq_head_2026" if TIER_B_START >= "2026-01-01" else "daily_nasdaq_head_3y_llm",
                head_2026_rows,
                {
                    "index": "NASDAQ",
                    "version": SCHEMA_VERSION,
                    "purpose": "slim_stationary_head_2026_tier_a_and_b_zero_cliff" if TIER_B_START >= "2026-01-01"
                    else "slim_stationary_head_3y_tier_a_and_b_llm",
                },
            )
        )

    ev_jsonl = out_dir / "doc_evidence.jsonl"
    with ev_jsonl.open("w", encoding="utf-8") as f:
        for r in evidence_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    paths["doc_evidence"] = ev_jsonl

    schema_copy = out_dir / "schema_nasdaq_v1.json"
    schema_copy.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["schema"] = schema_copy

    return paths
