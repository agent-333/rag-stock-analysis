"""Layout-aware PDF text extractor, cleaner, and epistemic uncertainty scorer (v1.1).

Audit fixes applied:
- Wraps pdfplumber.open() in try/except with pypdfium2 fallback (never crashes on Meritz EOF).
- Raises MAX_LLM_CHARS to 28,000 and max_pages to 25 (eliminates 70% truncation).
- Dedicated 3-column top commentary crop for IBK Start With IBKS (no horizontal interleaving).
- Daishin morning meeting brief Strategy-only section extraction (strips bundled single-stock previews).
- Fixes _is_high_digit_line (preserves Korean numeric narrative sentences, drops pure chart-axis ticks).
- Fixes DISCLAIMER_RE (catches '본 조사분석자료는', spaceless SK footer) & CONTACT_RE (spaced '@').
- Strict epistemic uncertainty lexicon (u_dict) computed on llm_text.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from .config import (
    EPISTEMIC_UNCERTAINTY_TERMS,
    NON_KOSPI_HEADER_RE,
    UNCERTAINTY_EXCLUDE_RE,
)

DISCLAIMER_RE = re.compile(
    r"(Compliance\s*Notice|본\s*(조사\s*(분석)?)?자료는|본조사분석자료|"
    r"당사는\s*.*(보유|참여|제공)|법적\s*책임|투자등급\s*비율|투자의견\s*비율|"
    r"투자\s*판단의\s*참고자료|무단\s*복제|저작권법|어떠한\s*경우에도\s*본\s*자료|"
    r"작성자\([^)]+\)는\s*본\s*조사)",
    re.I,
)
CONTACT_RE = re.compile(
    r"([A-Za-z0-9._%+-]+\s*@\s*[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b0\d{1,2}[-.\s]\d{3,4}[-.\s]\d{4}\b)",
    re.I,
)
RATING_ONLY_RE = re.compile(
    r"^(투자의견|목표주가|현재주가|Target\s*Price|Buy|Hold|Not\s*Rated)\b",
    re.I,
)
PURE_AXIS_LINE_RE = re.compile(r"^[\d\s.,%+\-()/|·]+$")

# Daishin bundled single-stock preview boundary markers
DAISHIN_COMPANY_SECTION_RE = re.compile(
    r"(Company\s*Brief|기업\s*브리프|Earnings\s*Preview|실적\s*프리뷰|"
    r"투자의견\s*[:：]?\s*(BUY|매수|Marketperform)|목표주가\s*[:：]?\s*[\d,]+원)",
    re.I,
)

MAX_LLM_CHARS = 28000


@dataclass
class ExtractedDocText:
    doc_id: str
    n_pages: int
    raw_chars: int
    clean_text: str
    llm_text: str
    text_hash: str
    u_dict_ratio: float | None
    needs_ocr: bool
    non_kospi_detected: bool
    n_excluded_blocks: int
    pdf_creation_raw: str | None = None
    extract_error: str | None = None


def _detect_column_split(page: pdfplumber.page.Page) -> float | None:
    w, h = float(page.width), float(page.height)
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    if len(words) < 30:
        return None
    body_words = [wd for wd in words if h * 0.10 <= wd["top"] <= h * 0.92]
    if len(body_words) < 25:
        return None

    bins = int(w // 2) + 1
    occ = [0] * bins
    for wd in body_words:
        b0 = max(0, int(wd["x0"] // 2))
        b1 = min(bins - 1, int(wd["x1"] // 2))
        for b in range(b0, b1 + 1):
            occ[b] += 1

    start_b, end_b = int((w * 0.35) // 2), int((w * 0.65) // 2)
    best_len, best_mid, cur_start = 0, None, None
    for b in range(start_b, end_b):
        if occ[b] == 0:
            if cur_start is None:
                cur_start = b
        else:
            if cur_start is not None:
                run = b - cur_start
                if run > best_len:
                    best_len, best_mid = run, (cur_start + b) * 1.0
                cur_start = None
    if cur_start is not None:
        run = end_b - cur_start
        if run > best_len:
            best_len, best_mid = run, (cur_start + end_b) * 1.0

    if best_mid is not None and best_len >= 6:
        left_n = sum(1 for wd in body_words if wd["x1"] <= best_mid)
        right_n = sum(1 for wd in body_words if wd["x0"] >= best_mid)
        if left_n >= 10 and right_n >= 10:
            return best_mid
    return None


def _extract_ibk_start_3col(page: pdfplumber.page.Page) -> str:
    """Extract top 3-column commentary zone of IBK Start With IBKS without horizontal interleaving."""
    w, h = float(page.width), float(page.height)
    # Top commentary sits in y=0..33% across 3 vertical columns (Asia | US&Europe | Midnight News)
    y_end = h * 0.33
    cols = [
        page.crop((0, 0, w * 0.34, y_end)).extract_text(x_tolerance=2, y_tolerance=3) or "",
        page.crop((w * 0.34, 0, w * 0.68, y_end)).extract_text(x_tolerance=2, y_tolerance=3) or "",
        page.crop((w * 0.68, 0, w, y_end)).extract_text(x_tolerance=2, y_tolerance=3) or "",
    ]
    return "\n\n".join(c.strip() for c in cols if c.strip())


def _extract_page_text_ordered(page: pdfplumber.page.Page) -> str:
    split_x = _detect_column_split(page)
    if split_x is None:
        return page.extract_text(x_tolerance=2, y_tolerance=3) or ""
    w, h = float(page.width), float(page.height)
    left = page.crop((0, 0, split_x, h)).extract_text(x_tolerance=2, y_tolerance=3) or ""
    right = page.crop((split_x, 0, w, h)).extract_text(x_tolerance=2, y_tolerance=3) or ""
    return f"{left}\n\n{right}".strip()


def _fallback_pypdfium2(pdf_path: Path, max_pages: int) -> tuple[list[str], int]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    n_pages = len(doc)
    texts = []
    for i in range(min(n_pages, max_pages)):
        tp = doc[i].get_textpage()
        texts.append(tp.get_text_range() or "")
    doc.close()
    return texts, n_pages


def _is_noise_numeric_line(line: str) -> bool:
    """Drop pure numeric/chart-axis ticks while preserving Korean financial narrative sentences."""
    if PURE_AXIS_LINE_RE.match(line):
        return True
    # Keep any line with >= 4 Hangul characters (narrative text, earnings commentary, dates)
    hangul_cnt = len(re.findall(r"[가-힣]", line))
    if hangul_cnt >= 4:
        return False
    stripped = re.sub(r"\s+", "", line)
    if len(stripped) < 8:
        return False
    digits = sum(1 for ch in stripped if ch.isdigit() or ch in ".,%+-/()")
    return (digits / len(stripped)) >= 0.65


def compute_u_dict_ratio(text: str) -> float | None:
    """Strict epistemic uncertainty lexicon ratio (excludes directional/false-positive phrases)."""
    cleaned = UNCERTAINTY_EXCLUDE_RE.sub(" ", text)
    tokens = re.findall(r"[가-힣A-Za-z]+", cleaned)
    if len(tokens) < 20:
        return None
    hits = sum(1 for tok in tokens if any(kw in tok for kw in EPISTEMIC_UNCERTAINTY_TERMS))
    return round(hits / len(tokens), 5)


def extract_clean_pdf_text(
    doc_id: str,
    pdf_path: Path,
    series: str = "",
    max_pages: int = 25,
) -> ExtractedDocText:
    """Extract cleaned body text with series-aware layout handling & pypdfium2 fallback."""
    page_texts: list[str] = []
    n_pages = 0
    pdf_creation_raw: str | None = None

    try:
        with pdfplumber.open(pdf_path) as pdf:
            n_pages = len(pdf.pages)
            pdf_creation_raw = (pdf.metadata or {}).get("CreationDate")
            if series == "ibk_start" and n_pages >= 1:
                page_texts = [_extract_ibk_start_3col(pdf.pages[0])]
            else:
                for p in pdf.pages[:max_pages]:
                    page_texts.append(_extract_page_text_ordered(p))
    except Exception as exc:
        try:
            page_texts, n_pages = _fallback_pypdfium2(pdf_path, max_pages)
        except Exception as exc2:
            return ExtractedDocText(
                doc_id=doc_id,
                n_pages=0,
                raw_chars=0,
                clean_text="",
                llm_text="",
                text_hash="",
                u_dict_ratio=None,
                needs_ocr=True,
                non_kospi_detected=False,
                n_excluded_blocks=0,
                extract_error=f"pdfplumber={exc}; pypdfium2={exc2}",
            )

    # Daishin morning meeting brief: keep Strategy/Market/Macro pages, drop bundled single-stock previews
    if series == "daishin_mm" and len(page_texts) > 2:
        kept_pages = []
        for idx, pt in enumerate(page_texts):
            if idx >= 2 and DAISHIN_COMPANY_SECTION_RE.search(pt):
                break
            kept_pages.append(pt)
        page_texts = kept_pages

    raw_full = "\n\n".join(page_texts)
    raw_chars = len(raw_full.strip())

    # Detect repeated header/footer lines appearing on >=50% of pages (when >=3 pages)
    repeated_lines: set[str] = set()
    if len(page_texts) >= 3:
        line_page_freq: dict[str, int] = {}
        for pt in page_texts:
            lines = [ln.strip() for ln in pt.splitlines() if ln.strip()]
            for el in set(lines[:2] + lines[-2:]):
                if len(el) <= 80:
                    line_page_freq[el] = line_page_freq.get(el, 0) + 1
        thresh = max(2, int(len(page_texts) * 0.5))
        repeated_lines = {ln for ln, c in line_page_freq.items() if c >= thresh}

    cleaned_lines: list[str] = []
    n_excluded = 0
    for pt in page_texts:
        for ln in pt.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s in repeated_lines:
                n_excluded += 1
                continue
            if DISCLAIMER_RE.search(s):
                n_excluded += 1
                continue
            if CONTACT_RE.search(s) and len(s) < 100:
                n_excluded += 1
                continue
            if RATING_ONLY_RE.search(s) and len(s) < 80:
                n_excluded += 1
                continue
            if _is_noise_numeric_line(s):
                n_excluded += 1
                continue
            cleaned_lines.append(s)

    clean_text = "\n".join(cleaned_lines)
    needs_ocr = raw_chars < 200
    # 1A: Detect non-KOSPI foreign equity / credit / EPS LIVE headers in first 1,500 chars
    non_kospi_detected = bool(
        series.startswith("cat_") and NON_KOSPI_HEADER_RE.search(clean_text[:1500])
    )
    llm_text = clean_text[:MAX_LLM_CHARS]
    text_hash = hashlib.sha256(llm_text.encode("utf-8")).hexdigest()[:16]
    u_dict = compute_u_dict_ratio(llm_text)

    return ExtractedDocText(
        doc_id=doc_id,
        n_pages=n_pages,
        raw_chars=raw_chars,
        clean_text=clean_text,
        llm_text=llm_text,
        text_hash=text_hash,
        u_dict_ratio=u_dict,
        needs_ocr=needs_ocr,
        non_kospi_detected=non_kospi_detected,
        n_excluded_blocks=n_excluded,
        pdf_creation_raw=pdf_creation_raw,
    )
