"""Deterministic PDF table number extractors & cross-source consistency checks (v1.1).

Audit fixes applied:
- Yuanta DMV Type B (2026-09-04+, 3p 3-panel reverse-chronological M/D) fully supported + domain sanity bounds.
- Full YYYY-MM-DD funds_asof comparison (fixes Jan/Dec year rollover bug).
- Stale or identity-failed futures blocks are NULLED out (tbl_fut_ok = 0), never passed as valid features.
- Separated tbl_prog_ok from tbl_fut_ok; strict all-fields-present _ok checks.
- Deferred ev_rows emission AFTER fresher-source adoption & stale checks (fixes Yongju/Younghwan split-brain).
- Emits all tbl_* elements with exact schema names, structured asof_date, available_at, and stale status.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber

from .config import SCHEMA_VERSION

NUM_RE = re.compile(r"-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?")


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _resolve_md_to_iso(mm: int, dd: int, ref_date: str) -> str:
    """Resolve M/D to full YYYY-MM-DD using ref_date year, handling Jan/Dec rollover."""
    ref_y = int(ref_date[:4])
    ref_m = int(ref_date[5:7])
    y = ref_y - 1 if (ref_m == 1 and mm == 12) else (ref_y + 1 if (ref_m == 12 and mm == 1) else ref_y)
    return f"{y:04d}-{mm:02d}-{dd:02d}"


def _valid_funds_bounds(dep: float | None, cr_k: float | None, cr_q: float | None, misu: float | None) -> bool:
    if dep is None or not (10000.0 <= dep <= 500000.0):
        return False
    if cr_k is not None and not (1000.0 <= cr_k <= 200000.0):
        return False
    if cr_q is not None and not (500.0 <= cr_q <= 100000.0):
        return False
    if misu is not None and not (50.0 <= misu <= 50000.0):
        return False
    return True


def parse_ibk_start_tables(pdf_path: Path, ref_date: str = "2026-07-01") -> dict[str, Any]:
    """Extract page-1 funds, program, futures, and basis numbers from IBK Start With IBKS."""
    out: dict[str, Any] = {
        "source": "ibk_start",
        "funds_asof": None,
        "tbl_deposit": None,
        "tbl_credit_kospi": None,
        "tbl_credit_kosdaq": None,
        "tbl_misu": None,
        "tbl_prog_arb": None,
        "tbl_prog_nonarb": None,
        "tbl_fut_foreign": None,
        "tbl_fut_inst": None,
        "tbl_fut_indiv": None,
        "tbl_basis": None,
        "_k200_close": None,
        "_k200_fut_close": None,
        "status": "parse_fail",
    }
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[0]
            w, h = float(page.width), float(page.height)
            left_text = page.crop((0, h * 0.25, w * 0.38, h * 0.98)).extract_text(
                x_tolerance=2, y_tolerance=3
            ) or ""
            full_text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
    except Exception as exc:
        out["error"] = str(exc)
        return out

    src_text = left_text if ("고객예탁금" in left_text or "선물(계약)" in left_text) else full_text
    lines = [ln.strip() for ln in src_text.splitlines() if ln.strip()]

    for ln in lines:
        if ln.startswith("KOSPI200"):
            nums = NUM_RE.findall(ln[len("KOSPI200"):])
            if nums:
                out["_k200_close"] = _to_float(nums[0])
        elif re.match(r"^K200\s*선물", ln):
            rest = re.sub(r"^K200\s*선물", "", ln)
            nums = NUM_RE.findall(rest)
            if nums:
                out["_k200_fut_close"] = _to_float(nums[0])

    if out["_k200_close"] is not None and out["_k200_fut_close"] is not None:
        basis = round(out["_k200_fut_close"] - out["_k200_close"], 2)
        if -100.0 <= basis <= 100.0:
            out["tbl_basis"] = basis

    in_fut = False
    for ln in lines:
        if "선물(계약)" in ln or "선물 (계약)" in ln:
            in_fut = True
            continue
        if in_fut:
            if "프로그램" in ln or "증시주변자금" in ln:
                in_fut = False
                continue
            nums = NUM_RE.findall(ln)
            if not nums:
                continue
            if ln.startswith("외국인"):
                out["tbl_fut_foreign"] = int(round(_to_float(nums[0])))
            elif ln.startswith("기관"):
                out["tbl_fut_inst"] = int(round(_to_float(nums[0])))
            elif ln.startswith("개인"):
                out["tbl_fut_indiv"] = int(round(_to_float(nums[0])))
                in_fut = False

    for ln in lines:
        if re.match(r"^차익\s*순매수", ln):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_prog_arb"] = round(_to_float(nums[0]), 2)
        elif re.match(r"^비차익\s*순매수", ln):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_prog_nonarb"] = round(_to_float(nums[0]), 2)

    for ln in lines:
        m_dt = re.search(r"(\d{1,2})/(\d{1,2})\s*잔고", ln)
        if m_dt and out["funds_asof"] is None:
            out["funds_asof"] = _resolve_md_to_iso(int(m_dt.group(1)), int(m_dt.group(2)), ref_date)
        if ln.startswith("고객예탁금"):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_deposit"] = round(_to_float(nums[0]), 1)
        elif re.match(r"^신용잔고\s*\(KOSPI\)", ln):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_credit_kospi"] = round(_to_float(nums[0]), 1)
        elif re.match(r"^신용잔고\s*\(KOSDAQ\)", ln):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_credit_kosdaq"] = round(_to_float(nums[0]), 1)
        elif ln.startswith("미수금"):
            nums = NUM_RE.findall(ln)
            if nums:
                out["tbl_misu"] = round(_to_float(nums[0]), 1)

    if _valid_funds_bounds(out["tbl_deposit"], out["tbl_credit_kospi"], out["tbl_credit_kosdaq"], out["tbl_misu"]) or out["tbl_fut_foreign"] is not None:
        out["status"] = "ok"
    return out


def parse_yuanta_dmv_tables(pdf_path: Path, ref_date: str = "2026-07-01") -> dict[str, Any]:
    """Extract 증시주변자금 latest column supporting BOTH Type A (~09-03) and Type B (09-04+, 3p)."""
    out: dict[str, Any] = {
        "source": "yuanta_dmv",
        "format": None,
        "funds_asof": None,
        "tbl_deposit": None,
        "tbl_credit_kospi": None,
        "tbl_credit_kosdaq": None,
        "tbl_misu": None,
        "status": "parse_fail",
    }
    try:
        with pdfplumber.open(pdf_path) as pdf:
            n_pages = len(pdf.pages)
            is_type_b = n_pages <= 5
            target_text = ""
            if is_type_b:
                # Type B puts 3 panels side-by-side on page 1; crop left ~38% bbox for 증시주변자금
                pg = pdf.pages[0]
                w, h = float(pg.width), float(pg.height)
                target_text = pg.crop((0, 0, w * 0.39, h)).extract_text(
                    x_tolerance=2, y_tolerance=3
                ) or ""
                if "고객예탁금" not in target_text:
                    target_text = pg.extract_text(x_tolerance=2, y_tolerance=3) or ""
            else:
                for pg in pdf.pages[:12]:
                    txt = pg.extract_text(x_tolerance=2, y_tolerance=3) or ""
                    if "증시주변자금" in txt and "고객예탁금" in txt:
                        target_text = txt
                        break
    except Exception as exc:
        out["error"] = str(exc)
        return out

    if not target_text:
        return out

    out["format"] = "B" if is_type_b else "A"
    lines = [ln.strip() for ln in target_text.splitlines() if ln.strip()]

    if is_type_b:
        # Type B: reverse-chronological M/D dates on/below 증시주변자금 header -> take nums[0]
        in_block = False
        for ln in lines:
            if "증시주변자금" in ln:
                in_block = True
                md = re.findall(r"\b(\d{1,2})/(\d{1,2})\b", ln)
                if md and out["funds_asof"] is None:
                    out["funds_asof"] = _resolve_md_to_iso(int(md[0][0]), int(md[0][1]), ref_date)
                continue
            if not in_block:
                continue
            if out["funds_asof"] is None:
                md = re.findall(r"\b(\d{1,2})/(\d{1,2})\b", ln)
                if md:
                    out["funds_asof"] = _resolve_md_to_iso(int(md[0][0]), int(md[0][1]), ref_date)
                    continue
            nums = NUM_RE.findall(ln)
            if not nums:
                continue
            if ln.startswith("고객예탁금") and "회전율" not in ln:
                out["tbl_deposit"] = round(_to_float(nums[0]), 1)
            elif "신용융자" in ln and ("코스피" in ln or "유가" in ln or "KOSPI" in ln.upper()):
                out["tbl_credit_kospi"] = round(_to_float(nums[0]), 1)
            elif "신용융자" in ln and ("코스닥" in ln or "KOSDAQ" in ln.upper()):
                out["tbl_credit_kosdaq"] = round(_to_float(nums[0]), 1)
            elif ln.startswith("미수금") or "위탁매매미수금" in ln:
                out["tbl_misu"] = round(_to_float(nums[0]), 1)
    else:
        # Type A: chronological YYMMDD dates -> take nums[-1]
        in_block = False
        for ln in lines:
            if "증시주변자금" in ln:
                in_block = True
                continue
            if not in_block:
                continue
            if ln.startswith("주식형") or ln.startswith("국내주식형"):
                break
            dates = re.findall(r"\b(2[56])(\d{2})(\d{2})\b", ln)
            if len(dates) >= 3 and out["funds_asof"] is None:
                yy, mm, dd = dates[-1]
                out["funds_asof"] = f"20{yy}-{mm}-{dd}"
                continue
            nums = NUM_RE.findall(ln)
            if not nums:
                continue
            if ln.startswith("고객예탁금") and "회전율" not in ln:
                out["tbl_deposit"] = round(_to_float(nums[-1]), 1)
            elif ln.startswith("유가증권시장") or ("신용" in ln and "유가" in ln):
                out["tbl_credit_kospi"] = round(_to_float(nums[-1]), 1)
            elif ln.startswith("코스닥"):
                out["tbl_credit_kosdaq"] = round(_to_float(nums[-1]), 1)
            elif ln.startswith("미수금"):
                out["tbl_misu"] = round(_to_float(nums[-1]), 1)

    # Strict domain sanity check before status='ok'
    if out["funds_asof"] is not None and _valid_funds_bounds(
        out["tbl_deposit"], out["tbl_credit_kospi"], out["tbl_credit_kosdaq"], out["tbl_misu"]
    ):
        out["status"] = "ok"
    return out


def parse_woori_forex_range(pdf_path: Path) -> dict[str, Any]:
    """Extract Woori Bank Daily Forex Live intraday USD/KRW forecast range (H05)."""
    out: dict[str, Any] = {
        "source": "woori_forex",
        "tbl_fx_low": None,
        "tbl_fx_high": None,
        "tbl_fx_width": None,
        "evidence": None,
        "status": "parse_fail",
    }
    try:
        with pdfplumber.open(pdf_path) as pdf:
            txt = pdf.pages[0].extract_text(x_tolerance=2, y_tolerance=3) or ""
    except Exception as exc:
        out["error"] = str(exc)
        return out

    m = re.search(
        r"(금일\s*달러/?원\s*예상\s*[:：]?\s*([0-9,]+(?:\.[0-9]+)?)\s*[~～\-]\s*([0-9,]+(?:\.[0-9]+)?)\s*원?)",
        txt,
    )
    if not m:
        return out
    low = _to_float(m.group(2))
    high = _to_float(m.group(3))
    if 900.0 <= low < high <= 2500.0 and (high - low) <= 150.0:
        out["tbl_fx_low"] = round(low, 2)
        out["tbl_fx_high"] = round(high, 2)
        out["tbl_fx_width"] = round(high - low, 2)
        out["evidence"] = m.group(1).strip()
        out["status"] = "ok"
    return out


def build_daily_table_features(
    target_dates: list[str],
    table_docs_by_day: dict[str, dict[str, dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run PDF table parsers per day with stale-nulling, cross-checks, and synchronized evidence."""
    daily: dict[str, dict[str, Any]] = {}
    ev_rows: list[dict[str, Any]] = []
    checks_summary: dict[str, Any] = {
        "cross_source_total": 0,
        "cross_source_match": 0,
        "fut_identity_total": 0,
        "fut_identity_pass": 0,
        "fx_fail_count": 0,
        "stale_count": 0,
        "by_day": {},
    }

    prev_fut_sig: tuple | None = None

    for d in target_dates:
        row: dict[str, Any] = {
            "tbl_deposit": None,
            "tbl_credit_kospi": None,
            "tbl_credit_kosdaq": None,
            "tbl_misu": None,
            "tbl_funds_ok": 0,
            "tbl_prog_arb": None,
            "tbl_prog_nonarb": None,
            "tbl_prog_ok": 0,
            "tbl_fut_foreign": None,
            "tbl_fut_inst": None,
            "tbl_fut_indiv": None,
            "tbl_basis": None,
            "tbl_fut_ok": 0,
            "tbl_stale_block": 0,
            "tbl_fx_low": None,
            "tbl_fx_high": None,
            "tbl_fx_width": None,
            "tbl_fx_ok": 0,
            "_k200_close": None,
        }
        day_checks: list[dict[str, Any]] = []
        docs = table_docs_by_day.get(d, {})

        ibk_meta = docs.get("ibk_start")
        yu_meta = docs.get("yuanta_dmv")
        fx_meta = docs.get("woori_forex")

        ibk_res = parse_ibk_start_tables(Path(ibk_meta["local_path"]), ref_date=d) if ibk_meta else None
        yu_res = parse_yuanta_dmv_tables(Path(yu_meta["local_path"]), ref_date=d) if yu_meta else None

        # 1. Resolve Funds block (IBK vs Yuanta, preferring fresher YYYY-MM-DD asof_date)
        funds_winner_meta = None
        funds_asof = None
        if ibk_res and ibk_res["status"] == "ok" and ibk_res["tbl_deposit"] is not None:
            for col in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu"):
                row[col] = ibk_res[col]
            funds_winner_meta = ibk_meta
            funds_asof = ibk_res["funds_asof"]

        if yu_res and yu_res["status"] == "ok":
            if funds_winner_meta is None:
                for col in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu"):
                    row[col] = yu_res[col]
                funds_winner_meta = yu_meta
                funds_asof = yu_res["funds_asof"]
                day_checks.append(
                    {"ok": True, "label": "증시자금 원천", "detail": f"유안타 단독 채택 (기준 {funds_asof})"}
                )
            elif funds_asof and yu_res["funds_asof"] == funds_asof:
                diffs = [
                    abs(ibk_res[c] - yu_res[c])
                    for c in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu")
                    if ibk_res[c] is not None and yu_res[c] is not None
                ]
                checks_summary["cross_source_total"] += 1
                max_diff = max(diffs, default=999.0)
                ok_cross = max_diff <= 1.0
                if ok_cross:
                    checks_summary["cross_source_match"] += 1
                day_checks.append(
                    {
                        "ok": ok_cross,
                        "label": "IBK↔유안타 자금 대조",
                        "detail": f"기준 {funds_asof} · 4항목 최대차이 {max_diff:.1f}십억 (허용 ≤1.0)",
                    }
                )
            elif yu_res["funds_asof"] and (not funds_asof or yu_res["funds_asof"] > funds_asof):
                # Adopt fresher Yuanta funds (and update funds_winner_meta so ev_rows matches!)
                for col in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu"):
                    row[col] = yu_res[col]
                old_asof = funds_asof
                funds_winner_meta = yu_meta
                funds_asof = yu_res["funds_asof"]
                day_checks.append(
                    {
                        "ok": True,
                        "label": "IBK 자금 지연 → 유안타 최신값 채택",
                        "detail": f"IBK {old_asof} → 유안타 {funds_asof} (예탁금 {row['tbl_deposit']:,.0f}십억)",
                    }
                )
            else:
                day_checks.append(
                    {
                        "ok": True,
                        "label": "IBK↔유안타 기준일 차이",
                        "detail": f"IBK {funds_asof} vs 유안타 {yu_res['funds_asof']} (최신 IBK 우선)",
                    }
                )
        elif funds_winner_meta is not None:
            day_checks.append(
                {"ok": True, "label": "증시자금", "detail": f"IBK 단독 (유안타 미도착/파싱실패, 기준 {funds_asof})"}
            )

        if all(row[c] is not None for c in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu")):
            row["tbl_funds_ok"] = 1

        # 2. Program & Futures blocks (IBK Start)
        fut_status = "ok"
        if ibk_res and ibk_res["status"] == "ok":
            row["tbl_prog_arb"] = ibk_res["tbl_prog_arb"]
            row["tbl_prog_nonarb"] = ibk_res["tbl_prog_nonarb"]
            if row["tbl_prog_arb"] is not None and row["tbl_prog_nonarb"] is not None:
                row["tbl_prog_ok"] = 1

            row["_k200_close"] = ibk_res["_k200_close"]
            raw_fut = (ibk_res["tbl_fut_foreign"], ibk_res["tbl_fut_inst"], ibk_res["tbl_fut_indiv"], ibk_res["tbl_basis"])

            # Check stale block vs previous trading day FIRST
            cur_sig = (ibk_res["tbl_fut_foreign"], ibk_res["tbl_fut_inst"], ibk_res["tbl_basis"])
            is_stale = (
                prev_fut_sig is not None
                and all(x is not None for x in cur_sig)
                and cur_sig == prev_fut_sig
            )
            if all(x is not None for x in cur_sig):
                prev_fut_sig = cur_sig

            # Identity check
            id_ok = True
            if raw_fut[0] is not None and raw_fut[1] is not None and raw_fut[2] is not None:
                fsum = raw_fut[0] + raw_fut[1] + raw_fut[2]
                gross = abs(raw_fut[0]) + abs(raw_fut[1]) + abs(raw_fut[2])
                rel = abs(fsum) / gross if gross > 0 else 0.0
                id_ok = rel <= 0.20
                checks_summary["fut_identity_total"] += 1
                if id_ok:
                    checks_summary["fut_identity_pass"] += 1
                day_checks.append(
                    {
                        "ok": id_ok,
                        "label": "선물 합계 항등식",
                        "detail": f"외인({raw_fut[0]:+,})+기관({raw_fut[1]:+,})+개인({raw_fut[2]:+,})={fsum:+,} (잔차 {rel*100:.1f}%)",
                    }
                )

            if is_stale:
                row["tbl_stale_block"] = 1
                checks_summary["stale_count"] += 1
                fut_status = "stale"
                # CRITICAL FIX: Null out stale futures/basis instead of passing corrupt values!
                day_checks.append(
                    {
                        "ok": False,
                        "label": "전일 블록 재사용 → null 차단",
                        "detail": f"선물·베이시스 전일과 동일 {cur_sig} → null 처리 & tbl_fut_ok=0",
                    }
                )
            elif not id_ok:
                fut_status = "hold"
                day_checks.append(
                    {
                        "ok": False,
                        "label": "선물 항등식 이탈 → null 차단",
                        "detail": "잔차 >20% → 선물·베이시스 null 처리 & tbl_fut_ok=0",
                    }
                )
            else:
                row["tbl_fut_foreign"], row["tbl_fut_inst"], row["tbl_fut_indiv"], row["tbl_basis"] = raw_fut
                if all(x is not None for x in raw_fut):
                    row["tbl_fut_ok"] = 1

        # 3. Emit synchronized doc_evidence rows for Funds, Program, and Futures AFTER resolution
        if funds_winner_meta is not None:
            for col in ("tbl_deposit", "tbl_credit_kospi", "tbl_credit_kosdaq", "tbl_misu"):
                if row[col] is not None:
                    ev_rows.append(
                        {
                            "doc_id": funds_winner_meta["doc_id"],
                            "doc_date": funds_winner_meta["doc_date"],
                            "asof_date": funds_asof,
                            "available_at": funds_winner_meta.get("available_at"),
                            "broker": funds_winner_meta["broker"],
                            "series": funds_winner_meta["series"],
                            "pdf_path": funds_winner_meta["pdf_path"],
                            "element": col,
                            "version": SCHEMA_VERSION,
                            "date": d,
                            "value": row[col],
                            "mentioned": 1,
                            "evidence": f"증시주변자금 표 (기준일 {funds_asof})",
                            "evidence_checked": 1,
                            "calls": [],
                            "status": "ok",
                        }
                    )
        if ibk_meta is not None and ibk_res and ibk_res["status"] == "ok":
            for col in ("tbl_prog_arb", "tbl_prog_nonarb"):
                if row[col] is not None:
                    ev_rows.append(
                        {
                            "doc_id": ibk_meta["doc_id"],
                            "doc_date": ibk_meta["doc_date"],
                            "asof_date": None,
                            "available_at": ibk_meta.get("available_at"),
                            "broker": ibk_meta["broker"],
                            "series": ibk_meta["series"],
                            "pdf_path": ibk_meta["pdf_path"],
                            "element": col,
                            "version": SCHEMA_VERSION,
                            "date": d,
                            "value": row[col],
                            "mentioned": 1,
                            "evidence": "1쪽 프로그램(십억원) D-1 표",
                            "evidence_checked": 1,
                            "calls": [],
                            "status": "ok",
                        }
                    )
            for col in ("tbl_fut_foreign", "tbl_fut_inst", "tbl_fut_indiv", "tbl_basis"):
                ev_rows.append(
                    {
                        "doc_id": ibk_meta["doc_id"],
                        "doc_date": ibk_meta["doc_date"],
                        "asof_date": None,
                        "available_at": ibk_meta.get("available_at"),
                        "broker": ibk_meta["broker"],
                        "series": ibk_meta["series"],
                        "pdf_path": ibk_meta["pdf_path"],
                        "element": col,
                        "version": SCHEMA_VERSION,
                        "date": d,
                        "value": row[col],
                        "mentioned": 1 if row[col] is not None else 0,
                        "evidence": "1쪽 선물(계약)·국내증시동향 표",
                        "evidence_checked": 1,
                        "calls": [],
                        "status": fut_status,
                    }
                )

        # 4. Woori Forex range
        if fx_meta:
            fx_res = parse_woori_forex_range(Path(fx_meta["local_path"]))
            if fx_res["status"] == "ok":
                row["tbl_fx_low"] = fx_res["tbl_fx_low"]
                row["tbl_fx_high"] = fx_res["tbl_fx_high"]
                row["tbl_fx_width"] = fx_res["tbl_fx_width"]
                row["tbl_fx_ok"] = 1
                day_checks.append(
                    {
                        "ok": True,
                        "label": "환율 예상 범위(우리은행)",
                        "detail": f"{row['tbl_fx_low']:.0f}~{row['tbl_fx_high']:.0f}원 (폭 {row['tbl_fx_width']:.0f}원)",
                    }
                )
                for col in ("tbl_fx_low", "tbl_fx_high", "tbl_fx_width"):
                    ev_rows.append(
                        {
                            "doc_id": fx_meta["doc_id"],
                            "doc_date": fx_meta["doc_date"],
                            "asof_date": d,
                            "available_at": fx_meta.get("available_at"),
                            "broker": fx_meta["broker"],
                            "series": fx_meta["series"],
                            "pdf_path": fx_meta["pdf_path"],
                            "element": col,
                            "version": SCHEMA_VERSION,
                            "date": d,
                            "value": row[col],
                            "mentioned": 1,
                            "evidence": fx_res["evidence"],
                            "evidence_checked": 1,
                            "calls": [],
                            "status": "ok",
                        }
                    )
            else:
                checks_summary["fx_fail_count"] += 1
                day_checks.append({"ok": False, "label": "환율 범위 파싱 실패", "detail": fx_meta["doc_id"]})
        else:
            day_checks.append({"ok": True, "label": "환율 예상 범위", "detail": "당일 리포트 없음 (null, _ok=0)"})

        daily[d] = row
        checks_summary["by_day"][d] = {"checks": day_checks}

    return daily, ev_rows, checks_summary
