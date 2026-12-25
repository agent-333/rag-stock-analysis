"""Deterministic code-based daily features (v1.1, zero LLM calls).

Audit fixes applied:
- 3A uniform T-1 rule: cnt_rpt_*, cnt_tp_*, cnt_dart_* all roll uniformly to next_trading_day(date),
  eliminating broker-stratified T-0/T-1 phase splits.
- load_ibks_forward routed through resolve_timing() (no per-series exceptions) + rejects fallback_edges
  + resolves real Drive pdf_path from Hankyung catalog.
- DART filtered strictly to corp_cls == 'Y' (KOSPI only, no KOSDAQ pollution) + accurate cnt_dart_ok.
- Target price typo guard runs BEFORE updating last_tp[key]; sorted by (usable_session, report_idx).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .calendar_krx import KRXCalendar
from .config import (
    DART_CORRECTION_RE,
    DART_EVENT_PATTERNS,
    H01_EXCLUDED_DOC_IDS,
    H2_DRIVE_SUBDIR,
    IBKS_DAILY_CSV,
)
from .timing import resolve_timing


def load_ibks_forward(
    target_dates: list[str],
    calendar: KRXCalendar,
    hk_csv_path: Path | None = None,
    hk_df: pd.DataFrame | None = None,
    csv_path: Path = IBKS_DAILY_CSV,
) -> dict[str, dict[str, Any]]:
    """Extract KOSPI FY2026 forward PER & implied EPS routed through resolve_timing()."""
    result: dict[str, dict[str, Any]] = {
        d: {
            "tbl_kospi_per26": None,
            "tbl_kospi_eps26": None,
            "tbl_fwd_ok": 0,
            "_meta_fwd": None,
        }
        for d in target_dates
    }
    if not csv_path.exists():
        return result

    # Lookup filename timestamp & Drive pdf_path from unified Hankyung catalog if available
    hk_lookup: dict[str, dict[str, str]] = {}
    if hk_df is None and hk_csv_path and hk_csv_path.exists():
        hk_df = pd.read_csv(hk_csv_path).drop_duplicates(subset=["report_idx"], keep="first")
    if hk_df is not None:
        for _, r in hk_df.iterrows():
            ridx = str(r["report_idx"])
            hk_lookup[ridx] = {
                "orig_fn": "" if pd.isna(r.get("원본파일명")) else str(r["원본파일명"]),
                "pdf_path": "" if pd.isna(r.get("PDF_드라이브경로")) else str(r["PDF_드라이브경로"]),
            }

    target_set = set(target_dates)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ridx = str(row.get("report_idx", "")).strip()
            if ridx in H01_EXCLUDED_DOC_IDS:
                continue
            rdate = (row.get("report_date") or "").strip()
            if not rdate:
                continue
            flags = (row.get("KOSPI_flags") or "").strip()
            if "far:" in flags or "fallback_edges" in flags:
                continue
            try:
                per26 = float(str(row.get("KOSPI_per2026", "")).replace(",", "").strip())
                eps26 = float(str(row.get("KOSPI_eps26_implied", "")).replace(",", "").strip())
            except ValueError:
                continue
            if not (2.0 <= per26 <= 60.0 and 50.0 <= eps26 <= 5000.0):
                continue

            meta = hk_lookup.get(ridx, {})
            orig_fn = meta.get("orig_fn") or None
            tr = resolve_timing(
                list_date=rdate,
                calendar=calendar,
                orig_filename=orig_fn,
                pdf_path=None,
                broker="IBK투자증권",
            )
            sess = tr.usable_session
            if sess not in target_set:
                continue
            if result[sess]["tbl_fwd_ok"] == 1:
                continue

            rel_pdf = meta.get("pdf_path", "")
            full_pdf_path = f"{H2_DRIVE_SUBDIR}/{rel_pdf}" if rel_pdf else ""
            result[sess] = {
                "tbl_kospi_per26": round(per26, 2),
                "tbl_kospi_eps26": round(eps26, 2),
                "tbl_fwd_ok": 1,
                "_meta_fwd": {
                    "doc_id": ridx,
                    "asof_date": row.get("KOSPI_basis_date"),
                    "pub_date": rdate,
                    "available_at": tr.available_at.isoformat() if tr.available_at else None,
                    "time_basis": tr.time_basis,
                    "pdf_path": full_pdf_path,
                    "source": "ibks_daily",
                    "evidence": f"IBKS Daily 1쪽 KOSPI 행 (기준일 {row.get('KOSPI_basis_date')})",
                },
            }
    return result


def compute_hankyung_meta_and_tp(
    hk_csv_path: Path | None,
    target_dates: list[str],
    calendar: KRXCalendar,
    hk_df: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Compute uniform T-1 report counts and recalculated target price revisions (3A)."""
    df = hk_df.copy() if hk_df is not None else pd.read_csv(hk_csv_path)
    df = df[~df["report_idx"].astype(str).isin(H01_EXCLUDED_DOC_IDS)]
    df = df.drop_duplicates(subset=["report_idx"], keep="first").copy()
    target_set = set(target_dates)

    # 3A: Uniform next_trading_day(작성일) across ALL brokers -> pure T-1, zero broker-split lag
    df["usable_session"] = df["작성일"].astype(str).str.strip().map(calendar.next_trading_day)

    cat_map = {
        "시장": "cnt_rpt_market",
        "산업": "cnt_rpt_industry",
        "기업": "cnt_rpt_company",
        "파생": "cnt_rpt_deriv",
        "경제": "cnt_rpt_econ",
    }
    daily: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        daily[d] = {
            "cnt_rpt_market": 0,
            "cnt_rpt_industry": 0,
            "cnt_rpt_company": 0,
            "cnt_rpt_deriv": 0,
            "cnt_rpt_econ": 0,
            "cnt_tp_up": 0,
            "cnt_tp_down": 0,
            "cnt_tp_net_ratio": None,
            "cnt_tp_ok": 0,
        }

    sub_counts = df[df["usable_session"].isin(target_set)]
    for (sess, cat), cnt in sub_counts.groupby(["usable_session", "대분류"]).size().items():
        col = cat_map.get(str(cat))
        if col and sess in daily:
            daily[sess][col] = int(cnt)

    # Recalculate target price revisions strictly from in-data prior value per (증권사, 종목코드)
    comp = df[(df["대분류"] == "기업") & df["usable_session"].notna()].copy()
    comp["tp_num"] = pd.to_numeric(
        comp["목표주가"].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    comp = comp.sort_values(["usable_session", "report_idx"])

    last_tp: dict[tuple[str, str], float] = {}
    tp_events_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for _, r in comp.iterrows():
        tp = r["tp_num"]
        broker = str(r.get("증권사", "")).strip()
        code = str(r.get("종목코드", "")).strip()
        if pd.isna(tp) or tp <= 0 or not broker or not code or code == "nan":
            continue
        key = (broker, code)
        prev = last_tp.get(key)
        if prev is None or prev <= 0:
            last_tp[key] = float(tp)
            continue
        # Typo guard BEFORE updating last_tp so a 10x typo never poisons subsequent valid rows
        ratio = float(tp) / prev
        if ratio > 3.0 or ratio < 0.33:
            continue
        last_tp[key] = float(tp)

        sess = str(r["usable_session"])
        if sess in target_set:
            direction = "up" if tp > prev else ("down" if tp < prev else "hold")
            tp_events_by_day[sess].append(
                {
                    "doc_id": str(r["report_idx"]),
                    "date": sess,
                    "doc_date": str(r["작성일"]),
                    "broker": broker,
                    "stock_code": code,
                    "stock_name": str(r.get("종목명", "")),
                    "prev_tp": prev,
                    "new_tp": float(tp),
                    "direction": direction,
                }
            )

    tp_audit_rows: list[dict[str, Any]] = []
    for d in target_dates:
        evs = tp_events_by_day.get(d, [])
        up = sum(1 for e in evs if e["direction"] == "up")
        down = sum(1 for e in evs if e["direction"] == "down")
        daily[d]["cnt_tp_up"] = up
        daily[d]["cnt_tp_down"] = down
        if up + down > 0:
            daily[d]["cnt_tp_net_ratio"] = round((up - down) / (up + down), 4)
            daily[d]["cnt_tp_ok"] = 1
        tp_audit_rows.extend(evs)

    return daily, tp_audit_rows


def compute_dart_counts(
    dart_dir: Path | list[Path],
    target_dates: list[str],
    calendar: KRXCalendar,
) -> dict[str, dict[str, Any]]:
    """Count original KOSPI (corp_cls == 'Y') OpenDART filings (uniform T-1 next trading day)."""
    result: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        row = {col: 0 for col in DART_EVENT_PATTERNS}
        row["cnt_dart_ok"] = 0
        result[d] = row

    dirs = [dart_dir] if isinstance(dart_dir, Path) else list(dart_dir)
    json_files: list[Path] = []
    for dd in dirs:
        if dd and dd.exists():
            json_files.extend(sorted(dd.glob("*.json")))
    if not json_files:
        return result

    loaded_months = {jf.stem for jf in json_files}  # e.g. {'2026-06', '2026-07'}
    target_set = set(target_dates)
    seen_rcept: set[str] = set()

    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        for item in data:
            rcept_no = str(item.get("rcept_no", "")).strip()
            if not rcept_no or rcept_no in seen_rcept:
                continue
            seen_rcept.add(rcept_no)

            # Strictly KOSPI ('Y') listed companies — no KOSDAQ ('K') small-cap pollution
            if item.get("corp_cls") != "Y":
                continue

            dt1 = str(item.get("rcept_dt", "")).strip()
            dt2 = rcept_no[:8] if len(rcept_no) >= 8 and rcept_no[:8].isdigit() else dt1
            raw_dt = max(dt1, dt2)
            if len(raw_dt) != 8 or not raw_dt.isdigit():
                continue
            iso_dt = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
            usable = calendar.next_trading_day(iso_dt)
            if usable not in target_set:
                continue

            report_nm = str(item.get("report_nm", ""))
            if DART_CORRECTION_RE.search(report_nm):
                continue

            for col, pat in DART_EVENT_PATTERNS.items():
                if pat.search(report_nm):
                    result[usable][col] += 1

    # Mark cnt_dart_ok = 1 if prev_trading_day's month dump is loaded (even on a genuine 0-filing day)
    for d in target_dates:
        prev_td = calendar.prev_trading_day(d)
        if prev_td and prev_td[:7] in loaded_months:
            result[d]["cnt_dart_ok"] = 1

    return result
