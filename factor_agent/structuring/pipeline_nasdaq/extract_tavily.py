"""Tavily US news merger, cleaner, deduplicator, and query-stratified sampler (v1.1).

Audit fixes built in from day 1:
- Strips zero-width Unicode chars (\\u200b/c/d, \\ufeff), normalizes NBSP/curly quotes/dashes.
- Rejects paywall/404/quote/explainer/social/archival-PDF/non-US-macro/Korea-only-tariff docs
  BEFORE checking clean_body_len >= 400 (catches WSJ/FT/MarketWatch chrome paywalls).
- Strips CNBC/Bloomberg/CNN/AP/Yahoo navigation & ad boilerplate from raw_content.
- Deduplicates syndication clones: (1) exact URL, (2) core title within 72h, (3) 5-word shingle
  Jaccard >= 0.65 within 48h, retaining Tier-1 publishers over local syndicate mirrors.
- Computes uncapped cnt_tavily_total_t1 (uniform T-1) AND applies query-stratified round-robin
  daily cap K=15 for balanced LLM scoring.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .calendar_us import USCalendar
from .config import (
    ADDON_CACHE_DIR,
    TAVILY_DAILY_CAP_K,
    TAVILY_EXCLUDED_DOMAINS,
    TAVILY_HIST_PATH,
    TAVILY_INCLUDED_QUERIES,
    TAVILY_MAX_LLM_CHARS,
    TAVILY_MIN_CLEAN_CHARS,
    TAVILY_PUBLISHER_TIER,
    TIER_B_END,
    TIER_B_START,
    US_DATA_ROOT,
)
from .extract_code_us import compute_en_u_dict_ratio
from .timing_us import resolve_et_timing

PAYWALL_RE = re.compile(
    r"(subscribe\s+to\s+(read|unlock|continue)|sign\s+in\s+to\s+(read|continue)|"
    r"create\s+a\s+free\s+account\s+to|already\s+a\s+subscriber\?\s*sign\s+in|"
    r"enable\s+javascript\s+and\s+cookies|access\s+denied|verify\s+you\s+are\s+human|"
    r"we['’]re\s+sorry,\s+the\s+page\s+you\s+requested)",
    re.I,
)
EXPLAINER_TITLE_RE = re.compile(
    r"^(what\s+is\s+a?\s*|how\s+to\s+buy\s+|buy\s+united\s+states\s+treasury|"
    r"treasury\s+bonds:\s+what|stock\s+price,\s+quote\s+and\s+news)",
    re.I,
)
NON_US_MACRO_TITLE_RE = re.compile(r"^(JGBs?\s+|BOJ\s+only|Irish\s+CPI)", re.I)
KOREA_ONLY_RE = re.compile(r"\b(south\s+korea|korean\s+(goods|autos|lumber|pharma|won|exports)|seoul)\b", re.I)
US_BROAD_TECH_RE = re.compile(
    r"\b(s&p\s*500|nasdaq|wall\s+street|supreme\s+court|china|semiconductor|chip|nvidia|apple|microsoft|global\s+tariffs?|universal\s+tariffs?)\b",
    re.I,
)
BOILERPLATE_LINE_RE = re.compile(
    r"^(skip\s+(to\s+(news\s+|main\s+)?)?(navigation|content)|ad\s+feedback|thank\s+you!|"
    r"test\s+your\s+news\s+i\.?q\.?|create\s+your\s+free\s+profile|best\s+gifts\s+for|"
    r"us\s+flag\s+an\s+official\s+website|official\s+websites\s+use\s+\.gov|"
    r"share\s+this\s+article|follow\s+us\s+on|watch\s+live|menu\s+search|sign\s+in\s+subscribe)",
    re.I,
)
PUBLISHER_SUFFIX_RE = re.compile(
    r"\s+[-–—|]\s+(CNBC|WSJ|The Wall Street Journal|Bloomberg(\.com)?|Reuters|AP News|"
    r"Yahoo Finance|MarketWatch|Barron'?s|CNN|Axios|The Motley Fool|Morningstar|"
    r"Kitco(\s+News)?|The Sun Chronicle|Greenwich Time|Bozeman Daily Chronicle|"
    r"Financial Times|BBC|NBC News|CBS News|ABC News|New York Post|Newsweek|HuffPost)\s*$",
    re.I,
)


def normalize_unicode_en(text: str) -> str:
    """Strip invisible zero-width chars, normalize NBSP, curly quotes, and dashes (preserves +-)."""
    if not text:
        return ""
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    s = s.replace("\u00a0", " ")
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", " - ").replace("\u2013", "-").replace("\u2212", "-")
    return s


def _extract_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _core_title(title: str) -> str:
    t = normalize_unicode_en(title or "").strip()
    t = PUBLISHER_SUFFIX_RE.sub("", t).strip()
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _word_shingles(text: str, k: int = 5, max_words: int = 160) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())[:max_words]
    if len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def clean_tavily_body(raw_content: str, content: str, title: str) -> tuple[str, str | None]:
    """Clean Tavily raw_content, check paywall BEFORE length threshold, return (clean_text, reject_reason)."""
    rc = normalize_unicode_en(raw_content or "")
    ct = normalize_unicode_en(content or "")

    # Check paywall on raw text BEFORE stripping or length checks
    head_probe = (rc[:2500] if rc else ct[:2500])
    if PAYWALL_RE.search(head_probe):
        # Allow if clean content beyond paywall banner is actually substantial (>= 1200 chars without paywall)
        if len(rc) < 2500:
            return "", "paywall_stub"

    def _strip_chrome(txt: str) -> str:
        # Remove leading nav/ticker blocks line-by-line
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
        kept: list[str] = []
        body_started = False
        for ln in lines:
            if not ln:
                continue
            if BOILERPLATE_LINE_RE.search(ln):
                continue
            # Strip inline CNBC/Bloomberg mega-nav lines
            if not body_started and (
                "Skip Navigation" in ln
                or "Bloomberg the Company" in ln
                or "Pre-Markets U.S. Markets Currencies" in ln
                or len(ln) < 35
            ):
                # Keep if it looks like the title
                if title and len(ln) >= 20 and ln.lower()[:25] in title.lower():
                    kept.append(ln)
                    body_started = True
                continue
            body_started = True
            # Stop before obvious footer junk
            if re.match(r"^(related\s+articles|more\s+from\s+|most\s+popular|trending\s+now|copyright\s+©)", ln, re.I):
                break
            kept.append(ln)
        return "\n".join(kept).strip()

    cleaned_rc = _strip_chrome(rc) if rc else ""
    if len(cleaned_rc) >= TAVILY_MIN_CLEAN_CHARS:
        if PAYWALL_RE.search(cleaned_rc[:1500]) and len(cleaned_rc) < 1200:
            return "", "paywall_stub"
        return cleaned_rc[:TAVILY_MAX_LLM_CHARS], None

    # Fallback to Tavily `content` snippet ONLY if >= 300 chars and not paywalled
    cleaned_ct = _strip_chrome(ct) if ct else ""
    if len(cleaned_ct) >= 300 and not PAYWALL_RE.search(cleaned_ct):
        return cleaned_ct[:TAVILY_MAX_LLM_CHARS], None

    return "", "too_short_after_clean"


def _doc_id_from_url(url: str) -> str:
    return "tv_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def prepare_tavily_docs(
    target_dates: list[str],
    calendar: USCalendar,
    tavily_paths: list[Path] | None = None,
    daily_cap_k: int = TAVILY_DAILY_CAP_K,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load, clean, dedup, time-align, and query-stratify Tavily docs.

    Returns:
      (selected_llm_docs, excluded_docs, daily_tavily_counts)
    """
    if tavily_paths is None:
        tavily_paths = []
        p1 = US_DATA_ROOT / "tavily" / "data" / "results.jsonl"
        p2 = ADDON_CACHE_DIR / "tavily_h2_1209.jsonl"
        if p1.exists():
            tavily_paths.append(p1)
        if p2.exists():
            tavily_paths.append(p2)
        # 채점 구간이 2026년 앞까지 넓어졌을 때만 과거 기사 파일을 더한다 (기본 동작은 그대로)
        if TIER_B_START < "2026-01-01" and TAVILY_HIST_PATH.exists():
            tavily_paths.insert(0, TAVILY_HIST_PATH)

    target_set = set(target_dates)
    active_b_dates = {d for d in target_dates if TIER_B_START <= d <= TIER_B_END}

    daily_cnts: dict[str, dict[str, Any]] = {}
    for d in target_dates:
        if d in active_b_dates and tavily_paths:
            daily_cnts[d] = {"cnt_tavily_total_t1": 0, "cnt_tavily_ok": 1}
        else:
            daily_cnts[d] = {"cnt_tavily_total_t1": None, "cnt_tavily_ok": 0}

    excluded: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for fp in tavily_paths:
        for raw_ln in fp.read_text(encoding="utf-8", errors="replace").split("\n"):
            if not raw_ln.strip():
                continue
            obj = json.loads(raw_ln)
            url = (obj.get("url") or "").strip()
            did = _doc_id_from_url(url)
            qid = (obj.get("query_id") or "").strip()
            title = normalize_unicode_en(obj.get("title") or "").strip()
            pub_raw = obj.get("published_at") or ""

            if not url or url in seen_urls:
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": "duplicate_url"})
                continue
            seen_urls.add(url)

            if qid not in TAVILY_INCLUDED_QUERIES:
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": f"excluded_query:{qid}"})
                continue

            dom = _extract_domain(url)
            if dom in TAVILY_EXCLUDED_DOMAINS or url.lower().endswith(".pdf") or "congress.gov/crs-product" in url.lower():
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": f"excluded_domain:{dom}"})
                continue

            if EXPLAINER_TITLE_RE.search(title) or NON_US_MACRO_TITLE_RE.search(title):
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": "excluded_explainer_or_non_us"})
                continue

            # Filter bilateral South Korea-only tariff stories (keep US-broad/China/SCOTUS/tech)
            if qid == "tariffs" and KOREA_ONLY_RE.search(title) and not US_BROAD_TECH_RE.search(title):
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": "excluded_korea_only_tariff"})
                continue

            clean_text, rej = clean_tavily_body(obj.get("raw_content") or "", obj.get("content") or "", title)
            if rej is not None:
                excluded.append({"doc_id": did, "doc_date": pub_raw[:10], "title": title, "reason": rej})
                continue

            # Audit Fix: uniform T-1 (next_trading_day(et_date)) for ALL Tavily docs
            # eliminates same-day liveblog / post-close URL-update look-ahead leakage
            tr = resolve_et_timing(pub_raw, calendar, force_t_minus_1=True)
            sess = tr.usable_session

            if sess not in target_set:
                excluded.append(
                    {
                        "doc_id": did,
                        "doc_date": tr.doc_date,
                        "usable_session": sess,
                        "title": title,
                        "reason": "outside_target_dates",
                    }
                )
                continue

            tier = TAVILY_PUBLISHER_TIER.get(dom, 5)
            candidates.append(
                {
                    "doc_id": did,
                    "url": url,
                    "publisher": dom,
                    "publisher_tier": tier,
                    "query_id": qid,
                    "title": title,
                    "core_title": _core_title(title),
                    "doc_date": tr.doc_date,
                    "usable_session": sess,
                    "available_at": tr.available_at.isoformat() if tr.available_at else None,
                    "time_basis": tr.time_basis,
                    "cutoff_passed": tr.cutoff_passed,
                    "score": float(obj.get("score") or 0.0),
                    "llm_text": clean_text,
                    "llm_chars": len(clean_text),
                    "text_hash": hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16],
                    "u_dict_ratio": compute_en_u_dict_ratio(clean_text),
                    "_shingles": _word_shingles(clean_text),
                }
            )

    # Syndication dedup: sort by (publisher_tier ASC, available_at/doc_date ASC, -llm_chars)
    candidates.sort(key=lambda c: (c["publisher_tier"], c["available_at"] or c["doc_date"], -c["llm_chars"]))

    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    kept_by_title: dict[str, list[datetime]] = defaultdict(list)
    kept_shingles: list[tuple[datetime, set[tuple[str, ...]]]] = []

    def _parse_d(d_str: str) -> datetime:
        try:
            return datetime.strptime(d_str[:10], "%Y-%m-%d")
        except ValueError:
            return datetime(2026, 1, 1)

    for c in candidates:
        if c["text_hash"] in seen_hashes:
            excluded.append({"doc_id": c["doc_id"], "doc_date": c["doc_date"], "usable_session": c["usable_session"], "title": c["title"], "reason": "duplicate_text"})
            continue

        dt_c = _parse_d(c["doc_date"])
        # 1) Core title exact match within 72h (3 days)
        ct = c["core_title"]
        if ct and any(abs((dt_c - prev_dt).days) <= 3 for prev_dt in kept_by_title.get(ct, [])):
            excluded.append({"doc_id": c["doc_id"], "doc_date": c["doc_date"], "usable_session": c["usable_session"], "title": c["title"], "reason": "duplicate_core_title_72h"})
            continue

        # 2) 5-word shingle Jaccard >= 0.65 within 48h (2 days)
        sh = c["_shingles"]
        is_near_dup = False
        if sh:
            for prev_dt, prev_sh in kept_shingles:
                if abs((dt_c - prev_dt).days) <= 2 and _jaccard(sh, prev_sh) >= 0.65:
                    is_near_dup = True
                    break
        if is_near_dup:
            excluded.append({"doc_id": c["doc_id"], "doc_date": c["doc_date"], "usable_session": c["usable_session"], "title": c["title"], "reason": "duplicate_syndication_jaccard"})
            continue

        seen_hashes.add(c["text_hash"])
        if ct:
            kept_by_title[ct].append(dt_c)
        if sh:
            kept_shingles.append((dt_c, sh))
        deduped.append(c)

    # Audit Fix: count uncapped cnt_tavily_total_t1 AFTER syndication dedup so clones never inflate volume
    for c in deduped:
        sess = c["usable_session"]
        if sess in active_b_dates and sess in target_set:
            daily_cnts[sess]["cnt_tavily_total_t1"] += 1

    # Query-stratified round-robin daily cap (K = daily_cap_k)
    by_day_q: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for c in deduped:
        by_day_q[c["usable_session"]][c["query_id"]].append(c)

    selected: list[dict[str, Any]] = []
    for sess in sorted(by_day_q.keys()):
        q_buckets = by_day_q[sess]
        for qid in q_buckets:
            q_buckets[qid].sort(key=lambda x: (x["publisher_tier"], -x["score"], -x["llm_chars"]))
        picked_today: list[dict[str, Any]] = []
        overflow_today: list[dict[str, Any]] = []

        # Round-robin across included queries
        q_order = [q for q in TAVILY_INCLUDED_QUERIES if q in q_buckets]
        idx_map = {q: 0 for q in q_order}
        while len(picked_today) < daily_cap_k:
            added_any = False
            for q in q_order:
                if len(picked_today) >= daily_cap_k:
                    break
                i = idx_map[q]
                if i < len(q_buckets[q]):
                    picked_today.append(q_buckets[q][i])
                    idx_map[q] = i + 1
                    added_any = True
            if not added_any:
                break

        for q in q_order:
            overflow_today.extend(q_buckets[q][idx_map[q] :])

        for c in picked_today:
            c.pop("_shingles", None)
            selected.append(c)
        for c in overflow_today:
            excluded.append(
                {
                    "doc_id": c["doc_id"],
                    "doc_date": c["doc_date"],
                    "usable_session": c["usable_session"],
                    "title": c["title"],
                    "reason": f"daily_cap_overflow_k{daily_cap_k}",
                }
            )

    selected.sort(key=lambda x: (x["usable_session"], x["query_id"], x["doc_id"]))
    return selected, excluded, daily_cnts
