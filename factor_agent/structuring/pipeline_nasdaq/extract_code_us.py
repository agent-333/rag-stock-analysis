"""Deterministic code-based daily features for NASDAQ (v1.1, zero LLM calls).

- Tier A (3-year continuous, 2023-12-10 ~ 2026-12-09):
  SEC EDGAR submissions.zip scanned across all 3,443 Nasdaq CIKs (uniform T-1 counts +
  exact after-hours share using UTC->America/New_York acceptanceDateTime).
- Tier C (2026-01-02 ~ 2026-09-30, audit-only, NEVER in Head):
  Finnhub news.jsonl (H1 + Q3) deduplicated by id + 24h normalized title, uniform T-1.
- QA-only diagnostic loader: VIXCLS + ^IXIC 20D realized vol (never exported into daily feature tables).
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .calendar_us import USCalendar
from .config import (
    ADDON_CACHE_DIR,
    EN_UNCERTAINTY_EXCLUDE_RE,
    EN_UNCERTAINTY_TERMS,
    ET,
    FH_PT_DN_RE,
    FH_PT_UP_RE,
    NASDAQ_LEADERS,
    TIER_C_END,
    TIER_C_START,
    US_DATA_ROOT,
)

_EN_UNCERT_SET = set(EN_UNCERTAINTY_TERMS)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]+")


def compute_en_u_dict_ratio(text: str) -> float | None:
    """Strict English epistemic uncertainty lexicon ratio (excludes calming phrases)."""
    if not text:
        return None
    cleaned = EN_UNCERTAINTY_EXCLUDE_RE.sub(" ", text)
    tokens = [t.lower() for t in _WORD_RE.findall(cleaned)]
    if len(tokens) < 15:
        return None
    hits = sum(1 for tok in tokens if tok in _EN_UNCERT_SET)
    return round(hits / len(tokens), 5)


def load_nasdaq_universe(
    universe_path: Path | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Return (nasdaq_tickers, nasdaq_ciks_10d, leader_ciks_10d)."""
    p = universe_path or (US_DATA_ROOT / "universe" / "us_tickers.json")
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("tickers", raw) if isinstance(raw, dict) else raw
    nasdaq_tickers: set[str] = set()
    nasdaq_ciks: set[str] = set()
    leader_ciks: set[str] = set()
    for x in items:
        if x.get("exchange") != "Nasdaq":
            continue
        tkr = (x.get("ticker") or "").strip()
        cik = str(x.get("cik") or "").zfill(10) if x.get("cik") else ""
        if tkr:
            nasdaq_tickers.add(tkr)
        if cik:
            nasdaq_ciks.add(cik)
            if tkr in NASDAQ_LEADERS:
                leader_ciks.add(cik)
    return nasdaq_tickers, nasdaq_ciks, leader_ciks


def compute_sec_8k_counts(
    target_dates: list[str],
    calendar: USCalendar,
    nasdaq_ciks: set[str],
    leader_ciks: set[str],
    submissions_zip: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute 3-year continuous Nasdaq 8-K filing counts & after-hours share (uniform T-1)."""
    sub_zip = submissions_zip or (US_DATA_ROOT / "sec_edgar" / "data" / "bulk" / "submissions.zip")
    target_set = set(target_dates)
    min_need = calendar.prev_trading_day(target_dates[0]) or target_dates[0]
    min_scan = (date.fromisoformat(min_need) - timedelta(days=7)).isoformat()
    max_need = target_dates[-1]

    result: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        result[d] = {
            "cnt_sec_8k_earn_t1": 0,
            "cnt_sec_8k_earn_ah_t1": 0,
            "cnt_sec_8k_earn_ah_share": None,
            "cnt_sec_8k_leaders_t1": 0,
            "cnt_sec_8k_101_t1": 0,
            "cnt_sec_8k_205_t1": 0,
            "cnt_sec_8k_402_t1": 0,
            "cnt_sec_8k_502_t1": 0,
            "cnt_sec_ok": 0,
        }

    if not sub_zip.exists():
        return result

    seen_acc: set[str] = set()
    max_seen_date = ""

    with zipfile.ZipFile(sub_zip) as zf:
        names = set(zf.namelist())

        def _process_block(rec: dict[str, Any], is_leader: bool) -> None:
            nonlocal max_seen_date
            accs = rec.get("accessionNumber", [])
            fdates = rec.get("filingDate", [])
            adates = rec.get("acceptanceDateTime", [])
            forms = rec.get("form", [])
            items_list = rec.get("items", [])

            for acc, fdt, adt, fm, it in zip(accs, fdates, adates, forms, items_list):
                if fm not in ("8-K", "8-K/A"):
                    continue
                if not fdt or fdt < min_scan or fdt > max_need:
                    continue
                if acc in seen_acc:
                    continue
                seen_acc.add(acc)

                if adt:
                    try:
                        dt_et = datetime.fromisoformat(adt.replace("Z", "+00:00")).astimezone(ET)
                        et_date = dt_et.strftime("%Y-%m-%d")
                        is_regular = (
                            dt_et.weekday() < 5
                            and (dt_et.hour > 9 or (dt_et.hour == 9 and dt_et.minute >= 30))
                            and dt_et.hour < 16
                        )
                        is_after_or_pre = not is_regular
                    except ValueError:
                        et_date = fdt
                        is_after_or_pre = False
                else:
                    et_date = fdt
                    is_after_or_pre = False

                if et_date > max_seen_date:
                    max_seen_date = et_date

                usable = calendar.next_trading_day(et_date)
                if usable not in target_set:
                    continue

                if isinstance(it, list):
                    item_set = {str(x).strip() for x in it}
                else:
                    item_set = {x.strip() for x in str(it).split(",") if x.strip()}

                row = result[usable]
                if "2.02" in item_set:
                    row["cnt_sec_8k_earn_t1"] += 1
                    if is_after_or_pre:
                        row["cnt_sec_8k_earn_ah_t1"] += 1
                    if is_leader:
                        row["cnt_sec_8k_leaders_t1"] += 1
                if "1.01" in item_set:
                    row["cnt_sec_8k_101_t1"] += 1
                if "2.05" in item_set:
                    row["cnt_sec_8k_205_t1"] += 1
                if "4.02" in item_set:
                    row["cnt_sec_8k_402_t1"] += 1
                if "5.02" in item_set:
                    row["cnt_sec_8k_502_t1"] += 1

        for cik in sorted(nasdaq_ciks):
            fn = f"CIK{cik}.json"
            if fn not in names:
                continue
            data = json.loads(zf.read(fn).decode("utf-8"))
            filings = data.get("filings", {})
            rec = filings.get("recent", {})
            is_leader = cik in leader_ciks
            _process_block(rec, is_leader)

            # Audit Fix: also scan archive JSONs when filings.recent truncates above min_scan (e.g. META)
            fdates_recent = rec.get("filingDate", [])
            if fdates_recent and fdates_recent[-1] >= min_scan:
                for arch in filings.get("files", []):
                    aname = arch.get("name", "")
                    fto = arch.get("filingTo", "")
                    ffrom = arch.get("filingFrom", "")
                    if aname in names and fto >= min_scan and ffrom <= max_need:
                        arch_rec = json.loads(zf.read(aname).decode("utf-8"))
                        _process_block(arch_rec, is_leader)

    # Finalize ratios & cnt_sec_ok
    for d in target_dates:
        row = result[d]
        prev_td = calendar.prev_trading_day(d)
        if prev_td and max_seen_date and prev_td <= max_seen_date:
            row["cnt_sec_ok"] = 1
            n_earn = row["cnt_sec_8k_earn_t1"]
            if n_earn > 0:
                row["cnt_sec_8k_earn_ah_share"] = round(row["cnt_sec_8k_earn_ah_t1"] / n_earn, 4)
        else:
            for k in list(row.keys()):
                if k != "cnt_sec_ok":
                    row[k] = None
            row["cnt_sec_ok"] = 0

    return result


def compute_finnhub_features(
    target_dates: list[str],
    calendar: USCalendar,
    nasdaq_tickers: set[str],
    fh_paths: list[Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute Tier C audit-only Finnhub news counts, PT/rating regex & English uncertainty (T-1)."""
    if fh_paths is None:
        fh_paths = []
        p1 = US_DATA_ROOT / "finnhub" / "data" / "news.jsonl"
        p2 = ADDON_CACHE_DIR / "finnhub_q3_7_9.jsonl"
        if p1.exists():
            fh_paths.append(p1)
        if p2.exists():
            fh_paths.append(p2)

    target_set = set(target_dates)
    active_dates = {d for d in target_dates if TIER_C_START <= d <= TIER_C_END}

    result: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        if d in active_dates and fh_paths:
            result[d] = {
                "cnt_fh_nasdaq_t1": 0,
                "cnt_fh_leaders_t1": 0,
                "cnt_fh_pt_up_t1": 0,
                "cnt_fh_pt_down_t1": 0,
                "cnt_fh_pt_net_ratio": None,
                "cnt_fh_pt_ok": 0,
                "lex_fh_uncert_t1": None,
                "cnt_fh_ok": 1,
            }
        else:
            result[d] = {
                "cnt_fh_nasdaq_t1": None,
                "cnt_fh_leaders_t1": None,
                "cnt_fh_pt_up_t1": None,
                "cnt_fh_pt_down_t1": None,
                "cnt_fh_pt_net_ratio": None,
                "cnt_fh_pt_ok": 0,
                "lex_fh_uncert_t1": None,
                "cnt_fh_ok": 0,
            }

    if not active_dates or not fh_paths:
        return result

    seen_ids: set[int | str] = set()
    seen_title_day: set[tuple[str, str]] = set()
    lex_hits_by_day: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [uncert_hits, total_tokens]

    for fp in fh_paths:
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                tkr = obj.get("ticker")
                if tkr not in nasdaq_tickers:
                    continue
                fid = obj.get("id")
                if fid in seen_ids:
                    continue
                seen_ids.add(fid)

                dt_epoch = obj.get("datetime")
                if not dt_epoch:
                    continue
                dt_et = datetime.fromtimestamp(dt_epoch, timezone.utc).astimezone(ET)
                et_date = dt_et.strftime("%Y-%m-%d")
                usable = calendar.next_trading_day(et_date)
                if usable not in active_dates or usable not in target_set:
                    continue

                hl = (obj.get("headline") or "").strip()
                hl_norm = re.sub(r"\W+", "", hl.lower())[:80]
                if hl_norm:
                    td_key = (et_date, hl_norm)
                    if td_key in seen_title_day:
                        continue
                    seen_title_day.add(td_key)

                row = result[usable]
                row["cnt_fh_nasdaq_t1"] += 1
                if tkr in NASDAQ_LEADERS:
                    row["cnt_fh_leaders_t1"] += 1

                if FH_PT_UP_RE.search(hl):
                    row["cnt_fh_pt_up_t1"] += 1
                elif FH_PT_DN_RE.search(hl):
                    row["cnt_fh_pt_down_t1"] += 1

                # Accumulate English uncertainty tokens over headline + summary
                sm = (obj.get("summary") or "").strip()
                combo = f"{hl} {sm}" if sm and sm != hl else hl
                cleaned = EN_UNCERTAINTY_EXCLUDE_RE.sub(" ", combo)
                toks = [t.lower() for t in _WORD_RE.findall(cleaned)]
                if toks:
                    h = sum(1 for tok in toks if tok in _EN_UNCERT_SET)
                    lex_hits_by_day[usable][0] += h
                    lex_hits_by_day[usable][1] += len(toks)

    for d in active_dates:
        row = result[d]
        up = row["cnt_fh_pt_up_t1"] or 0
        dn = row["cnt_fh_pt_down_t1"] or 0
        if up + dn > 0:
            row["cnt_fh_pt_net_ratio"] = round((up - dn) / (up + dn), 4)
            row["cnt_fh_pt_ok"] = 1
        h, tot = lex_hits_by_day.get(d, [0, 0])
        if tot >= 50:
            row["lex_fh_uncert_t1"] = round(h / tot, 5)

    return result


def load_vix_and_vol_for_qa() -> tuple[dict[str, float], dict[str, float]]:
    """Load VIXCLS and ^IXIC 20D realized vol strictly for qa_report.html orthogonality checks."""
    vix_map: dict[str, float] = {}
    vix_p = ADDON_CACHE_DIR / "VIXCLS_1209.json"
    if not vix_p.exists():
        vix_p = US_DATA_ROOT / "fred" / "data" / "VIXCLS.json"
    if vix_p.exists():
        raw = json.loads(vix_p.read_text(encoding="utf-8"))
        for o in raw.get("observations", []):
            val = o.get("value")
            if val not in (None, "", "."):
                try:
                    vix_map[str(o["date"])[:10]] = float(val)
                except ValueError:
                    pass

    vol_map: dict[str, float] = {}
    ixic_p = ADDON_CACHE_DIR / "_IXIC_1209.json"
    if not ixic_p.exists():
        ixic_p = US_DATA_ROOT / "yfinance" / "data" / "market" / "_IXIC.json"
    if ixic_p.exists():
        rows = json.loads(ixic_p.read_text(encoding="utf-8")).get("rows", [])
        rets: list[tuple[str, float]] = []
        prev_c: float | None = None
        for r in rows:
            c = r.get("close")
            if c is not None and prev_c is not None and prev_c > 0:
                rets.append((str(r["date"])[:10], math.log(float(c) / prev_c)))
            if c is not None:
                prev_c = float(c)
        for i in range(19, len(rets)):
            win = [x[1] for x in rets[i - 19 : i + 1]]
            mu = sum(win) / len(win)
            var = sum((x - mu) ** 2 for x in win) / (len(win) - 1)
            vol_map[rets[i][0]] = round(math.sqrt(var) * math.sqrt(252.0), 5)

    return vix_map, vol_map
