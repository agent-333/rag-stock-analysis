"""CLI entrypoint for NASDAQ unstructured feature pipeline (v1.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aggregate_us import (
    aggregate_daily_llm_us,
    build_doc_evidence_rows_us,
    build_unified_daily_rows_us,
    export_outputs_us,
)
from .calendar_us import USCalendar
from .config import (
    DEFAULT_OUT_DIR,
    SCHEMA_VERSION,
    TAVILY_DAILY_CAP_K,
    load_schema,
)
from .extract_code_us import (
    compute_finnhub_features,
    compute_sec_8k_counts,
    load_nasdaq_universe,
    load_vix_and_vol_for_qa,
)
from .extract_tavily import prepare_tavily_docs
from .llm_scorer_us import (
    aggregate_doc_runs_us,
    parse_jsonl_runs_us,
    score_via_api_us,
    score_via_claude_cli_us,
)
from .qa_report_us import generate_qa_report_us


def cmd_prepare(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = USCalendar.from_ixic_json()
    target_dates = cal.slice_days(args.date_from, args.date_to)
    if not target_dates:
        raise SystemExit(f"No NASDAQ trading days in {args.date_from}..{args.date_to}")

    print(f"[prepare] Target NASDAQ trading days: {len(target_dates)} ({target_dates[0]} ~ {target_dates[-1]})")
    nasdaq_tickers, nasdaq_ciks, leader_ciks = load_nasdaq_universe()
    print(f"[prepare] Universe: {len(nasdaq_tickers):,} Nasdaq tickers, {len(nasdaq_ciks):,} CIKs, {len(leader_ciks)} Leaders")

    # Tier A: 3-year SEC 8-K submissions.zip + US macro calendar
    sec_cnts = compute_sec_8k_counts(target_dates, cal, nasdaq_ciks, leader_ciks)
    cal_feats = {d: cal.calendar_features(d) for d in target_dates}
    sec_ok_days = sum(1 for v in sec_cnts.values() if v.get("cnt_sec_ok") == 1)
    print(f"[prepare] Tier A SEC 8-K ready: {sec_ok_days}/{len(target_dates)} days")

    # Tier B: 2026 Tavily merged, cleaned, deduped, query-stratified
    llm_docs, excluded_docs, tavily_cnts = prepare_tavily_docs(
        target_dates, cal, daily_cap_k=args.daily_cap
    )
    print(f"[prepare] Tier B Tavily LLM docs ready: {len(llm_docs):,} (excluded/capped: {len(excluded_docs):,})")

    # Tier C: 2026 Q1-Q3 audit-only Finnhub counts/PT-regex/lexicon
    if args.skip_finnhub:
        fh_feats = {
            d: {
                "cnt_fh_nasdaq_t1": None,
                "cnt_fh_leaders_t1": None,
                "cnt_fh_pt_up_t1": None,
                "cnt_fh_pt_down_t1": None,
                "cnt_fh_pt_net_ratio": None,
                "cnt_fh_pt_ok": 0,
                "lex_fh_uncert_t1": None,
                "cnt_fh_ok": 0,
            }
            for d in target_dates
        }
    else:
        fh_feats = compute_finnhub_features(target_dates, cal, nasdaq_tickers)
        fh_ok_days = sum(1 for v in fh_feats.values() if v.get("cnt_fh_ok") == 1)
        print(f"[prepare] Tier C Finnhub audit ready: {fh_ok_days}/{len(target_dates)} days")

    prepared = {
        "schema_version": SCHEMA_VERSION,
        "target_dates": target_dates,
        "sec_cnts": sec_cnts,
        "cal_feats": cal_feats,
        "tavily_cnts": tavily_cnts,
        "fh_feats": fh_feats,
        "llm_docs": llm_docs,
        "excluded_docs": excluded_docs,
    }
    prep_path = out_dir / "prepared_state.json"
    prep_path.write_text(json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8")

    packet = [
        {
            "doc_id": d["doc_id"],
            "date": d["usable_session"],
            "publisher": d["publisher"],
            "query_id": d["query_id"],
            "title": d["title"],
            "llm_text": d["llm_text"],
        }
        for d in llm_docs
    ]
    (out_dir / "llm_input_packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare] Saved: {prep_path}")


def cmd_build(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    prep = json.loads((out_dir / "prepared_state.json").read_text(encoding="utf-8"))
    target_dates = prep["target_dates"]
    llm_docs = prep["llm_docs"]

    if args.llm_mode == "none":
        by_doc, parse_errors = {}, []
    elif args.llm_mode == "api":
        run_files = score_via_api_us(
            docs=llm_docs,
            cache_dir=out_dir / "llm_api_cache",
            model=args.model,
            n_runs=args.n_runs,
        )
        by_doc, parse_errors = parse_jsonl_runs_us(run_files)
    elif args.llm_mode == "claude-cli":
        cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "llm_claude_cli_cache")
        run_files = score_via_claude_cli_us(
            docs=llm_docs,
            cache_dir=cache_dir,
            model=args.claude_model,
            n_runs=args.n_runs,
            max_workers=args.workers,
        )
        by_doc, parse_errors = parse_jsonl_runs_us(run_files)
    else:
        runs_dir = Path(args.runs_dir)
        run_files = sorted(runs_dir.glob("*.jsonl"))
        if not run_files:
            raise SystemExit(f"No .jsonl run files found in {runs_dir}")
        by_doc, parse_errors = parse_jsonl_runs_us(run_files)

    # Verify evidence strictly against what the LLM actually saw (title + llm_text)
    llm_texts = {d["doc_id"]: f"{d.get('title', '')}\n{d['llm_text']}" for d in llm_docs}
    scored_docs, llm_qa = aggregate_doc_runs_us(by_doc, llm_texts)

    llm_daily = aggregate_daily_llm_us(target_dates, llm_docs, scored_docs)
    raw_rows, head_3y_rows, head_2026_rows = build_unified_daily_rows_us(
        target_dates=target_dates,
        sec_cnts=prep["sec_cnts"],
        cal_feats=prep["cal_feats"],
        tavily_cnts=prep["tavily_cnts"],
        fh_feats=prep["fh_feats"],
        llm_daily=llm_daily,
    )
    ev_rows = build_doc_evidence_rows_us(llm_docs, scored_docs)
    paths = export_outputs_us(out_dir, raw_rows, head_3y_rows, head_2026_rows, ev_rows, load_schema())

    vix_map, vol_map = load_vix_and_vol_for_qa()
    qa_path = generate_qa_report_us(
        out_path=out_dir / "qa_report.html",
        daily_rows=raw_rows,
        head_3y_rows=head_3y_rows,
        head_2026_rows=head_2026_rows,
        doc_records=llm_docs,
        excluded_records=prep["excluded_docs"],
        scored_docs=scored_docs,
        llm_qa=llm_qa,
        parse_errors=parse_errors,
        vix_map=vix_map,
        vol_map=vol_map,
    )

    print("NASDAQ BUILD v1.1 COMPLETE:")
    for k, p in paths.items():
        print(f"  {k:34s}: {p}")
    print(f"  {'qa_report':34s}: {qa_path}")
    print(
        f"  LLM scored: {llm_qa['n_docs_scored']}/{len(llm_docs)} docs, "
        f"evidence_verified={llm_qa['evidence_verified']}/{llm_qa['evidence_total']} ({llm_qa['evidence_verified_pct']}%)"
    )
    if parse_errors:
        print(f"  Parse errors: {len(parse_errors)}")


def main() -> None:
    p = argparse.ArgumentParser(description="NASDAQ Unstructured Feature Pipeline v1.1")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Extract SEC 8-K, calendar, Finnhub & clean Tavily packets")
    p_prep.add_argument("--from", dest="date_from", required=True)
    p_prep.add_argument("--to", dest="date_to", required=True)
    p_prep.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_prep.add_argument("--daily-cap", type=int, default=TAVILY_DAILY_CAP_K)
    p_prep.add_argument("--skip-finnhub", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_bld = sub.add_parser("build", help="Merge LLM scores + deterministic features -> raw, head_3y, head_2026, QA HTML")
    p_bld.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_bld.add_argument("--llm-mode", choices=["batch", "api", "claude-cli", "none"], default="batch")
    p_bld.add_argument("--runs-dir", default="")
    p_bld.add_argument("--cache-dir", default="")
    p_bld.add_argument("--model", default="claude-sonnet-4-20250514")
    p_bld.add_argument("--claude-model", default="opus")
    p_bld.add_argument("--n-runs", type=int, default=1)
    p_bld.add_argument("--workers", type=int, default=1)
    p_bld.set_defaults(func=cmd_build)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
