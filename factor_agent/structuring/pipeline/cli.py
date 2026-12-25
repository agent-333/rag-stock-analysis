"""CLI entrypoint for KOSPI unstructured feature pipeline (v1.1).

Audit fixes applied:
- Template timestamps keyed by (broker, CreationDate_minute) across >= 2 distinct list_dates.
- Prepends H2_DRIVE_SUBDIR to pdf_path; emits BOTH tbl_kospi_per26 & tbl_kospi_eps26 with real Drive path.
- Applies 1A KR-only scope filter (drops non_kospi_detected docs & logs them in excluded_docs).
- Verifies LLM quotes strictly against llm_text (what the LLM actually saw).
- Exports both raw daily table and 4A slim head table.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .aggregate import (
    aggregate_daily_llm,
    build_doc_evidence_rows,
    build_unified_daily_rows,
    export_outputs,
)
from .calendar_krx import EXTRA_KRX_DAYS_2026, KS11_YF_JSON, KRXCalendar
from .catalog import load_unified_hankyung_catalog
from .config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DRIVE_ROOT,
    DEFAULT_KR_EXTRA_DIR,
    DEFAULT_OUT_DIR,
    H01_EXCLUDED_DOC_IDS,
    H2_DRIVE_SUBDIR,
    IBKS_DAILY_CSV,
    SCHEMA_VERSION,
    TABLE_SOURCE_PATTERNS,
    classify_text_series,
    load_schema,
)
from .extract_code import (
    compute_dart_counts,
    compute_hankyung_meta_and_tp,
    load_ibks_forward,
)
from .extract_ibks_daily import ensure_ibks_forward_csv
from .extract_pdf_tables import build_daily_table_features
from .extract_pdf_text import extract_clean_pdf_text
from .llm_scorer import aggregate_doc_runs, parse_jsonl_runs, score_via_api, score_via_claude_cli
from .qa_report import generate_qa_report
from .timing import parse_pdf_creation_date, resolve_timing


def _locate_local_pdf(
    row: pd.Series,
    manifest: dict[str, dict[str, Any]],
    drive_root: Path | None,
) -> Path | None:
    ridx = str(row["report_idx"])
    if ridx in manifest:
        p = Path(manifest[ridx]["local_path"])
        if p.exists():
            return p
    if drive_root is not None and str(drive_root) not in ("", "."):
        rel = str(row.get("PDF_드라이브경로", "")).strip()
        if rel and rel != "nan":
            direct = drive_root / rel
            if direct.exists():
                return direct
            for base_name in (
                H2_DRIVE_SUBDIR,
                "한경컨센서스 리포트 (2026.01.01~2026.06.08)",
            ):
                cand = drive_root / base_name / rel
                if cand.exists():
                    return cand
    return None


def _match_table_role(title: str) -> str | None:
    for role, pat in TABLE_SOURCE_PATTERNS.items():
        if pat.search(title or ""):
            return role
    return None


def cmd_prepare(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    drive_root = Path(args.drive_root) if args.drive_root and args.drive_root != "." else None

    ensure_ibks_forward_csv(drive_root or DEFAULT_DRIVE_ROOT, IBKS_DAILY_CSV, KS11_YF_JSON, EXTRA_KRX_DAYS_2026)
    cal = KRXCalendar.from_ibks_csv()
    target_dates = cal.slice_days(args.date_from, args.date_to)
    if not target_dates:
        raise SystemExit(f"No KRX trading days in {args.date_from}..{args.date_to}")
    target_set = set(target_dates)
    prev_td = cal.prev_trading_day(target_dates[0]) or target_dates[0]

    # Unified 2024-2025 + H1 + H2 Hankyung catalog (2024-01-01 ~ 2026-12-09)
    df = load_unified_hankyung_catalog(cache_dir=cache_dir, drive_root=drive_root)
    dart_dirs: list[Path] = []
    extra_dart = DEFAULT_KR_EXTRA_DIR / "dart" / "목록"
    if extra_dart.exists():
        dart_dirs.append(extra_dart)
    if drive_root and (drive_root / "OpenDART 공시 (2026.01.01~2026.11.30)" / "목록").exists():
        dart_dirs.append(drive_root / "OpenDART 공시 (2026.01.01~2026.11.30)" / "목록")
    elif (cache_dir / "dart").exists():
        dart_dirs.append(cache_dir / "dart")

    manifest: dict[str, dict[str, Any]] = {}
    for m_path in (
        DEFAULT_KR_EXTRA_DIR / "hankyung" / "pdf_manifest_2024_2025.json",
        cache_dir / "pdf_manifest.json",
    ):
        if m_path.exists():
            manifest.update(json.loads(m_path.read_text(encoding="utf-8")))

    # 1. Deterministic code features (3A: IBKS routed through resolve_timing; counts uniform T-1; DART Y-only)
    ibks_fwd = load_ibks_forward(target_dates, cal, hk_df=df)
    hk_meta_tp, tp_audit = compute_hankyung_meta_and_tp(None, target_dates, cal, hk_df=df)
    dart_cnts = compute_dart_counts(dart_dirs, target_dates, cal)
    cal_feats = {d: cal.calendar_features(d) for d in target_dates}

    # 2. Candidate PDFs in [prev_td .. target_dates[-1]]
    sub = df[(df["작성일"] >= prev_td) & (df["작성일"] <= target_dates[-1])].copy()

    # Pass 2a: Detect template PDF CreationDates: same (broker, YYYY-MM-DD HH:MM) across >= 2 distinct list_dates
    pdf_paths: dict[str, Path] = {}
    ts_dates_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
    for _, r in sub.iterrows():
        title = str(r.get("제목", "")).strip()
        cat = str(r.get("대분류", "")).strip()
        subcat = str(r.get("분류", "")).strip()
        if _match_table_role(title) is None and not classify_text_series(title, cat, subcat)[1]:
            continue
        p = _locate_local_pdf(r, manifest, drive_root)
        if p is not None:
            ridx = str(r["report_idx"])
            pdf_paths[ridx] = p
            dt_pdf, ok_tz = parse_pdf_creation_date(p)
            if dt_pdf is not None and ok_tz:
                broker = str(r.get("증권사", "")).strip()
                ts_dates_by_key[(broker, dt_pdf.strftime("%Y-%m-%d %H:%M"))].add(str(r["작성일"]).strip())
    template_ts = {k for k, dset in ts_dates_by_key.items() if len(dset) >= 2}

    # Pass 2b: Resolve timing + partition into table docs & LLM text docs
    table_docs_by_day: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in target_dates}
    llm_docs: list[dict[str, Any]] = []
    excluded_docs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for _, r in sub.sort_values(["작성일", "report_idx"]).iterrows():
        ridx = str(r["report_idx"])
        title = str(r.get("제목", "")).strip()
        cat = str(r.get("대분류", "")).strip()
        subcat = str(r.get("분류", "")).strip()
        broker = str(r.get("증권사", "")).strip()
        ld = str(r["작성일"]).strip()
        fn = None if pd.isna(r.get("원본파일명")) else str(r["원본파일명"])
        rel_path = "" if pd.isna(r.get("PDF_드라이브경로")) else str(r["PDF_드라이브경로"])
        full_pdf_path = f"{H2_DRIVE_SUBDIR}/{rel_path}" if rel_path else ""
        local_p = pdf_paths.get(ridx)

        tbl_role = _match_table_role(title)
        src_id, inc_llm, reason = classify_text_series(title, cat, subcat)
        if tbl_role is None and not inc_llm:
            if reason.startswith("excluded:"):
                excluded_docs.append({"doc_id": ridx, "doc_date": ld, "title": title, "reason": reason})
            continue
        if local_p is None:
            excluded_docs.append({"doc_id": ridx, "doc_date": ld, "title": title, "reason": "pdf_not_cached"})
            continue

        tr = resolve_timing(
            list_date=ld,
            calendar=cal,
            orig_filename=fn,
            pdf_path=local_p,
            broker=broker,
            template_timestamps=template_ts,
        )
        sess = tr.usable_session
        avail_str = tr.available_at.isoformat() if tr.available_at else None

        if sess not in target_set:
            excluded_docs.append(
                {
                    "doc_id": ridx,
                    "doc_date": ld,
                    "title": title,
                    "usable_session": sess,
                    "time_basis": tr.time_basis,
                    "available_at": avail_str,
                    "reason": "outside_target_dates",
                }
            )
            continue

        if tbl_role is not None and tbl_role not in table_docs_by_day[sess]:
            table_docs_by_day[sess][tbl_role] = {
                "doc_id": ridx,
                "doc_date": ld,
                "broker": broker,
                "series": tbl_role,
                "title": title,
                "pdf_path": full_pdf_path,
                "local_path": str(local_p),
                "available_at": avail_str,
                "time_basis": tr.time_basis,
                "usable_session": sess,
                "cutoff_passed": tr.cutoff_passed,
            }

        if inc_llm:
            ext = extract_clean_pdf_text(ridx, local_p, series=src_id or "")
            if ext.extract_error:
                excluded_docs.append({"doc_id": ridx, "doc_date": ld, "usable_session": sess, "title": title, "reason": "pdf_parse_error"})
                continue
            if ext.needs_ocr:
                excluded_docs.append({"doc_id": ridx, "doc_date": ld, "usable_session": sess, "title": title, "reason": "needs_ocr"})
                continue
            if ext.non_kospi_detected:
                excluded_docs.append({"doc_id": ridx, "doc_date": ld, "usable_session": sess, "title": title, "reason": "non_kospi_body_header"})
                continue
            if ext.text_hash in seen_hashes:
                excluded_docs.append({"doc_id": ridx, "doc_date": ld, "usable_session": sess, "title": title, "reason": "duplicate_text"})
                continue
            seen_hashes.add(ext.text_hash)
            llm_docs.append(
                {
                    "doc_id": ridx,
                    "doc_date": ld,
                    "usable_session": sess,
                    "available_at": avail_str,
                    "time_basis": tr.time_basis,
                    "cutoff_passed": tr.cutoff_passed,
                    "broker": broker,
                    "category": cat,
                    "series": src_id,
                    "title": title,
                    "pdf_path": full_pdf_path,
                    "n_pages": ext.n_pages,
                    "raw_chars": ext.raw_chars,
                    "llm_chars": len(ext.llm_text),
                    "text_hash": ext.text_hash,
                    "u_dict_ratio": ext.u_dict_ratio,
                    "n_excluded_blocks": ext.n_excluded_blocks,
                    "llm_text": ext.llm_text,
                }
            )

    # 3. Extract deterministic PDF table numbers & cross-checks
    tbl_daily, tbl_ev_rows, tbl_checks = build_daily_table_features(target_dates, table_docs_by_day)

    for d in target_dates:
        m = ibks_fwd[d].get("_meta_fwd")
        if m:
            tbl_checks["by_day"][d]["checks"].append(
                {
                    "ok": True,
                    "label": "선행 PER·EPS (IBKS Daily)",
                    "detail": f"PER26={ibks_fwd[d]['tbl_kospi_per26']}배, EPS26={ibks_fwd[d]['tbl_kospi_eps26']}pt (기준 {m['asof_date']}, {m['time_basis']})",
                }
            )
            for col in ("tbl_kospi_per26", "tbl_kospi_eps26"):
                tbl_ev_rows.append(
                    {
                        "doc_id": m["doc_id"],
                        "doc_date": m["pub_date"],
                        "asof_date": m["asof_date"],
                        "available_at": m["available_at"],
                        "broker": "IBK투자증권",
                        "series": "ibks_daily",
                        "pdf_path": m["pdf_path"],
                        "element": col,
                        "version": SCHEMA_VERSION,
                        "date": d,
                        "value": ibks_fwd[d][col],
                        "mentioned": 1,
                        "evidence": m["evidence"],
                        "evidence_checked": 1,
                        "calls": [],
                        "status": "ok",
                    }
                )

    prepared = {
        "schema_version": SCHEMA_VERSION,
        "target_dates": target_dates,
        "template_timestamps_filtered": [f"{b}|{ts}" for b, ts in sorted(template_ts)],
        "tbl_daily": tbl_daily,
        "tbl_evidence": tbl_ev_rows,
        "tbl_checks": tbl_checks,
        "ibks_fwd": ibks_fwd,
        "hk_meta_tp": hk_meta_tp,
        "tp_audit": tp_audit,
        "dart_cnts": dart_cnts,
        "cal_feats": cal_feats,
        "llm_docs": llm_docs,
        "excluded_docs": excluded_docs,
    }
    prep_path = out_dir / "prepared_state.json"
    prep_path.write_text(json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8")

    packet = [
        {
            "doc_id": d["doc_id"],
            "date": d["usable_session"],
            "broker": d["broker"],
            "category": d["category"],
            "series": d["series"],
            "title": d["title"],
            "llm_text": d["llm_text"],
        }
        for d in llm_docs
    ]
    (out_dir / "llm_input_packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Prepared {len(target_dates)} trading days: {target_dates}")
    print(f"LLM text docs ready: {len(llm_docs)} (excluded/filtered: {len(excluded_docs)})")
    print(
        f"Table cross-checks: {tbl_checks['cross_source_match']}/{tbl_checks['cross_source_total']} match, "
        f"futures identity: {tbl_checks['fut_identity_pass']}/{tbl_checks['fut_identity_total']}, "
        f"stale blocked: {tbl_checks['stale_count']}"
    )
    print(f"Saved: {prep_path}")


def cmd_build(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    prep = json.loads((out_dir / "prepared_state.json").read_text(encoding="utf-8"))
    target_dates = prep["target_dates"]
    llm_docs = prep["llm_docs"]

    if args.llm_mode == "none":
        by_doc, parse_errors = {}, []
    elif args.llm_mode == "api":
        run_files = score_via_api(
            docs=llm_docs,
            cache_dir=out_dir / "llm_api_cache",
            model=args.model,
            n_runs=args.n_runs,
        )
        by_doc, parse_errors = parse_jsonl_runs(run_files)
    elif args.llm_mode == "claude-cli":
        run_files = score_via_claude_cli(
            docs=llm_docs,
            cache_dir=out_dir / "llm_claude_cli_cache",
            model=args.claude_model,
            n_runs=args.n_runs,
        )
        by_doc, parse_errors = parse_jsonl_runs(run_files)
    else:
        runs_dir = Path(args.runs_dir)
        run_files = sorted(runs_dir.glob("*.jsonl"))
        if not run_files:
            raise SystemExit(f"No .jsonl run files found in {runs_dir}")
        by_doc, parse_errors = parse_jsonl_runs(run_files)

    # CRITICAL FIX: verify evidence strictly against llm_text (what the LLM saw)
    llm_texts = {d["doc_id"]: d["llm_text"] for d in llm_docs}
    scored_docs, llm_qa = aggregate_doc_runs(by_doc, llm_texts)

    llm_daily = aggregate_daily_llm(target_dates, llm_docs, scored_docs)
    raw_rows, head_rows = build_unified_daily_rows(
        target_dates=target_dates,
        tbl_daily=prep["tbl_daily"],
        ibks_fwd=prep["ibks_fwd"],
        hk_meta_tp=prep["hk_meta_tp"],
        dart_cnts=prep["dart_cnts"],
        cal_feats=prep["cal_feats"],
        llm_daily=llm_daily,
    )
    ev_rows = build_doc_evidence_rows(llm_docs, scored_docs, prep["tbl_evidence"])
    paths = export_outputs(out_dir, raw_rows, head_rows, ev_rows, load_schema())

    qa_path = generate_qa_report(
        out_path=out_dir / "qa_report.html",
        daily_rows=raw_rows,
        head_rows=head_rows,
        doc_records=llm_docs,
        excluded_records=prep["excluded_docs"],
        scored_docs=scored_docs,
        llm_qa=llm_qa,
        table_checks=prep["tbl_checks"],
        parse_errors=parse_errors,
    )

    print("BUILD v1.1 COMPLETE:")
    for k, p in paths.items():
        print(f"  {k:14s}: {p}")
    print(f"  {'qa_report':14s}: {qa_path}")
    print(
        f"  LLM scored    : {llm_qa['n_docs_scored']}/{len(llm_docs)} docs, "
        f"evidence_verified={llm_qa['evidence_verified']}/{llm_qa['evidence_total']} ({llm_qa['evidence_verified_pct']}%)"
    )
    if parse_errors:
        print(f"  Parse errors  : {len(parse_errors)}")


def main() -> None:
    p = argparse.ArgumentParser(description="KOSPI Unstructured Feature Pipeline v1.1")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Extract PDF tables, code features, and clean LLM text packets")
    p_prep.add_argument("--from", dest="date_from", required=True)
    p_prep.add_argument("--to", dest="date_to", required=True)
    p_prep.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_prep.add_argument("--drive-root", default=str(DEFAULT_DRIVE_ROOT))
    p_prep.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_prep.set_defaults(func=cmd_prepare)

    p_bld = sub.add_parser("build", help="Merge LLM scores + deterministic features -> raw & head + QA HTML")
    p_bld.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_bld.add_argument("--llm-mode", choices=["batch", "api", "claude-cli", "none"], default="batch")
    p_bld.add_argument("--runs-dir", default="")
    p_bld.add_argument("--model", default="claude-sonnet-4-20250514")
    p_bld.add_argument("--claude-model", default="opus")
    p_bld.add_argument("--n-runs", type=int, default=1)
    p_bld.set_defaults(func=cmd_build)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
