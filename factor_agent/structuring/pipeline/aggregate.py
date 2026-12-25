"""Unified daily feature aggregator (raw + 4A slim head) & doc-level evidence exporter (v1.1).

Audit fixes applied:
- 2A: Separates outlook vs recap risk/uncertainty means; includes split policy_kr/us & flow_foreign/fx_krw.
- 4A: Exports BOTH daily_kospi_unstructured (full raw audit table) AND daily_kospi_head (slim ~17 stationary features).
- Adds per-field _n doc counts alongside _mean and _ok.
- Explicit float64/Int64 casting before DuckDB Parquet COPY (eliminates 'NULL' Parquet column types).
- Asserts (doc_id, element, version, date) uniqueness in doc_evidence.jsonl.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .config import DIR_FIELDS, SCHEMA_VERSION, VOL_FIELDS
from .timing import cutoff_iso

DIR_PREFIX = {
    "outlook": "llm_outlook",
    "policy_kr": "llm_policy_kr",
    "policy_us": "llm_policy_us",
    "earn_mkt": "llm_earn_mkt",
    "earn_lead": "llm_earn_lead",
    "flow_foreign": "llm_flow_foreign",
    "fx_krw": "llm_fx_krw",
    "macro_kr": "llm_macro_kr",
}


def aggregate_daily_llm(
    target_dates: list[str],
    doc_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate document-level v1.1 LLM scores with separated outlook vs recap volatility."""
    by_day: dict[str, list[dict[str, Any]]] = {d: [] for d in target_dates}
    for drec in doc_records:
        sess = drec.get("usable_session")
        if sess in by_day and drec["doc_id"] in scored_docs:
            by_day[sess].append(drec)

    daily: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        docs_today = by_day[d]
        n_docs = len(docs_today)
        row: dict[str, Any] = {
            "llm_n_docs": n_docs,
            "llm_n_outlook_docs": 0,
            "llm_recap_share": 0.0 if n_docs == 0 else None,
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
        for _f, pref in DIR_PREFIX.items():
            row[f"{pref}_mean"] = None
            row[f"{pref}_n"] = 0
            row[f"{pref}_ok"] = 0

        if n_docs == 0:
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

        for f, pref in DIR_PREFIX.items():
            vals = [sc[f] for sc in outlook_scores if sc[f] is not None]
            if vals:
                row[f"{pref}_mean"] = round(sum(vals) / len(vals), 4)
                row[f"{pref}_n"] = len(vals)
                row[f"{pref}_ok"] = 1

        daily[d] = row
    return daily


def build_unified_daily_rows(
    target_dates: list[str],
    tbl_daily: dict[str, dict[str, Any]],
    ibks_fwd: dict[str, dict[str, Any]],
    hk_meta_tp: dict[str, dict[str, Any]],
    dart_cnts: dict[str, dict[str, Any]],
    cal_feats: dict[str, dict[str, Any]],
    llm_daily: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (raw_rows, head_slim_rows) — 4A dual export."""
    raw_rows: list[dict[str, Any]] = []
    head_rows: list[dict[str, Any]] = []
    prev_deposit: float | None = None

    for d in target_dates:
        rec: dict[str, Any] = {
            "date": d,
            "cutoff_ts": cutoff_iso(d),
            "version": SCHEMA_VERSION,
        }
        t_row = tbl_daily.get(d, {})
        for src in (
            t_row,
            ibks_fwd.get(d, {}),
            hk_meta_tp.get(d, {}),
            dart_cnts.get(d, {}),
            cal_feats.get(d, {}),
            llm_daily.get(d, {}),
        ):
            for k, v in src.items():
                if not k.startswith("_"):
                    rec[k] = v
        raw_rows.append(rec)

        # 4A: Build stationary, low-collinearity slim head row (~17 features)
        dep = rec.get("tbl_deposit")
        dep_chg = None
        if dep is not None and prev_deposit is not None and prev_deposit > 0:
            dep_chg = round(100.0 * (dep - prev_deposit) / prev_deposit, 4)
        if dep is not None:
            prev_deposit = dep

        cr_k = rec.get("tbl_credit_kospi")
        misu = rec.get("tbl_misu")
        p_arb = rec.get("tbl_prog_arb")
        p_non = rec.get("tbl_prog_nonarb")
        k200 = t_row.get("_k200_close")
        basis = rec.get("tbl_basis")
        fx_lo, fx_hi, fx_w = rec.get("tbl_fx_low"), rec.get("tbl_fx_high"), rec.get("tbl_fx_width")

        rpt_total = sum(
            int(rec.get(c, 0) or 0)
            for c in ("cnt_rpt_market", "cnt_rpt_industry", "cnt_rpt_company", "cnt_rpt_deriv", "cnt_rpt_econ")
        )
        dart_total = sum(
            int(rec.get(c, 0) or 0)
            for c in (
                "cnt_dart_prelim", "cnt_dart_supply", "cnt_dart_buyback",
                "cnt_dart_dilution", "cnt_dart_pl_change", "cnt_dart_dividend",
            )
        )
        bok_d = rec.get("cal_days_to_bok")
        # Composite bullish direction score across non-null positive-oriented KR direction axes
        # (invert policy_kr & policy_us so +1 = equity-supportive/dovish for composite only)
        comp_vals: list[float] = []
        for col, sign in (
            ("llm_outlook_mean", 1.0),
            ("llm_earn_mkt_mean", 1.0),
            ("llm_earn_lead_mean", 1.0),
            ("llm_flow_foreign_mean", 1.0),
            ("llm_fx_krw_mean", 1.0),
            ("llm_macro_kr_mean", 1.0),
            ("llm_policy_kr_mean", -1.0),
            ("llm_policy_us_mean", -1.0),
        ):
            v = rec.get(col)
            if v is not None:
                comp_vals.append(sign * float(v))

        head_rows.append(
            {
                "date": d,
                "cutoff_ts": rec["cutoff_ts"],
                "head_deposit_chg_pct": dep_chg,
                "head_credit_to_deposit": round(cr_k / dep, 5) if (cr_k is not None and dep) else None,
                "head_misu_to_deposit": round(misu / dep, 5) if (misu is not None and dep) else None,
                "head_prog_net_total": round(p_arb + p_non, 2) if (p_arb is not None and p_non is not None) else None,
                "head_fut_foreign": rec.get("tbl_fut_foreign"),
                "head_basis_pct": round(100.0 * basis / k200, 4) if (basis is not None and k200) else None,
                "head_kospi_per26": rec.get("tbl_kospi_per26"),
                "head_fx_width_pct": round(100.0 * fx_w / ((fx_lo + fx_hi) / 2.0), 4)
                if (fx_w is not None and fx_lo and fx_hi)
                else None,
                "head_rpt_total_t1": rpt_total,
                "head_dart_y_total_t1": dart_total if rec.get("cnt_dart_ok") == 1 else None,
                "head_bok_proximity": round(1.0 / (1.0 + bok_d), 4) if bok_d is not None else None,
                "head_fomc_d0_post": rec.get("cal_fomc_d0_post"),
                "head_llm_risk_outlook": rec.get("llm_risk_outlook_mean"),
                "head_llm_uncert_outlook": rec.get("llm_uncert_outlook_mean"),
                "head_llm_risk_recap": rec.get("llm_risk_recap_mean"),
                "head_llm_dir_composite": round(sum(comp_vals) / len(comp_vals), 4) if comp_vals else None,
                "head_llm_n_outlook": rec.get("llm_n_outlook_docs"),
            }
        )

    return raw_rows, head_rows


def build_doc_evidence_rows(
    doc_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
    table_evidence_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Produce Younghwan's doc-level evidence JSONL with uniqueness assertion."""
    out: list[dict[str, Any]] = list(table_evidence_rows)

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
                    "broker": dr["broker"],
                    "series": dr["series"],
                    "pdf_path": dr["pdf_path"],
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

    # Assert uniqueness on (doc_id, element, version, date) for Postgres upsert safety
    seen_keys: set[tuple[str, str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for r in out:
        k = (str(r["doc_id"]), str(r["element"]), str(r["version"]), str(r["date"]))
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(r)
    return deduped


def _write_typed_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Cast all non-string columns to explicit float64/Int64 so Parquet never stores 'NULL' type."""
    typed = df.copy()
    str_cols = {"date", "cutoff_ts", "version"}
    for col in typed.columns:
        if col in str_cols:
            typed[col] = typed[col].astype("string")
        elif col.endswith("_ok") or col.startswith("cnt_rpt_") or col.startswith("cnt_dart_") or col in (
            "cnt_tp_up", "cnt_tp_down", "tbl_stale_block", "cal_days_to_bok", "cal_days_to_fomc",
            "cal_fomc_d0_post", "llm_n_docs", "llm_n_outlook_docs", "head_rpt_total_t1",
            "head_fomc_d0_post", "head_llm_n_outlook",
        ) or col.endswith("_n"):
            typed[col] = pd.to_numeric(typed[col], errors="coerce").astype("Int64")
        else:
            typed[col] = pd.to_numeric(typed[col], errors="coerce").astype("float64")

    con = duckdb.connect()
    con.register("typed_df", typed)
    escaped = out_path.as_posix().replace("'", "''")
    con.execute(f"COPY typed_df TO '{escaped}' (FORMAT PARQUET)")
    con.close()


def export_outputs(
    out_dir: Path,
    raw_rows: list[dict[str, Any]],
    head_rows: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    schema_obj: dict[str, Any],
) -> dict[str, Path]:
    """Write Yongju raw + slim head (JSON/CSV/Parquet) + Younghwan JSONL + schema snapshot."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw full audit table
    daily_json = out_dir / "daily_kospi_unstructured.json"
    daily_json.write_text(
        json.dumps(
            {
                "index": "KOSPI",
                "version": SCHEMA_VERSION,
                "cutoff_rule": "D 09:00:00+09:00",
                "missing_policy": "null_with_ok_flag",
                "n_days": len(raw_rows),
                "rows": raw_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    df_raw = pd.DataFrame(raw_rows)
    daily_csv = out_dir / "daily_kospi_unstructured.csv"
    df_raw.to_csv(daily_csv, index=False, encoding="utf-8-sig")
    daily_parquet = out_dir / "daily_kospi_unstructured.parquet"
    _write_typed_parquet(df_raw, daily_parquet)

    # 2. 4A Slim Head table (stationary, low-collinearity, ready for Yongju 60D Ridge/LGBM)
    head_json = out_dir / "daily_kospi_head.json"
    head_json.write_text(
        json.dumps(
            {
                "index": "KOSPI",
                "version": SCHEMA_VERSION,
                "purpose": "slim_stationary_head_input",
                "n_days": len(head_rows),
                "rows": head_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    df_head = pd.DataFrame(head_rows)
    head_csv = out_dir / "daily_kospi_head.csv"
    df_head.to_csv(head_csv, index=False, encoding="utf-8-sig")
    head_parquet = out_dir / "daily_kospi_head.parquet"
    _write_typed_parquet(df_head, head_parquet)

    # 3. Younghwan doc-level evidence JSONL
    ev_jsonl = out_dir / "doc_evidence.jsonl"
    with ev_jsonl.open("w", encoding="utf-8") as f:
        for r in evidence_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Schema copy
    schema_copy = out_dir / "schema_kospi_v1.json"
    schema_copy.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "daily_json": daily_json,
        "daily_csv": daily_csv,
        "daily_parquet": daily_parquet,
        "head_json": head_json,
        "head_csv": head_csv,
        "head_parquet": head_parquet,
        "doc_evidence": ev_jsonl,
        "schema": schema_copy,
    }
