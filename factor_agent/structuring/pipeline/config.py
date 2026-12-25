"""Central configuration for KOSPI unstructured feature pipeline (v1.1)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ._paths import FACTOR_AGENT_ROOT, DRIVE_DIR, WORK_DIR, OUTPUTS_DIR
_STRUCTURING = Path(__file__).resolve().parent.parent
SCHEMA_PATH = _STRUCTURING / "schema" / "kospi_unstructured_v1.json"
PROMPT_PATH = _STRUCTURING / "schema" / "prompt_v1.1.md"
# IBKS Daily 1쪽 코스피 행의 2026년 예상 PER 표. 공유 드라이브의 원본 PDF 에서 만들어 작업 폴더에 둔다
# (pipeline.extract_ibks_daily, prepare 때 없으면 자동 생성). 없으면 PER26·EPS26 칸이 빈다
IBKS_DAILY_CSV = WORK_DIR / "ibks_kospi_forward_2026.csv"

DEFAULT_DRIVE_ROOT = DRIVE_DIR
DEFAULT_DATA_DIR = WORK_DIR
DEFAULT_KR_EXTRA_DIR = DEFAULT_DATA_DIR / "kr_2024_2025"
DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "cache_slice"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "kospi_v1_1"

SCHEMA_VERSION = "v1.1"
CUTOFF_HOUR_KST = 9
CUTOFF_MINUTE_KST = 0

H1_DRIVE_SUBDIR = "한경컨센서스 리포트 (2026.01.01~2026.06.08)"
H2_DRIVE_SUBDIR = "한경컨센서스 리포트 (2026.06.09~2026.12.09)"

# Lead sector by market cap (dynamic lookup map; 2024-2026 KOSPI #1 = 전기·전자 / 반도체)
LEAD_SECTOR_BY_HALF = {
    "2023-H2": "반도체",
    "2024-H1": "반도체",
    "2024-H2": "반도체",
    "2025-H1": "반도체",
    "2025-H2": "반도체",
    "2026-H1": "반도체",
    "2026-H2": "반도체",
}

# Text-judge whitelist patterns (case-insensitive against report title)
DAILY_TEXT_SERIES = [
    ("sk_wakeup", "SK증권", re.compile(r"아침에\s*슼|wake\s*up", re.I)),
    ("ibk_start", "IBK투자증권", re.compile(r"start\s*with\s*ibks", re.I)),
    ("ibk_morning", "IBK투자증권", re.compile(r"ibks?\s*morning\s*brief", re.I)),
    ("daishin_mm", "대신증권", re.compile(r"morning\s*meeting", re.I)),
]

# Excluded from LLM text judge (table-only, gaps, or non-KOSPI foreign/credit/table dumps)
EXCLUDED_TEXT_PATTERNS = [
    ("yuanta_dmv", re.compile(r"daily\s*market\s*view", re.I)),
    ("woori_forex", re.compile(r"forex\s*live", re.I)),
    ("sangsangin_macro", re.compile(r"macro\s*daily", re.I)),
    ("sk_recap", re.compile(r"daily\s*recap", re.I)),
    ("sk_carbon", re.compile(r"carbon\s*daily", re.I)),
    ("eps_live", re.compile(r"eps\s*live", re.I)),
    (
        "foreign_non_kospi",
        re.compile(r"하이일드|중국\s*주식|해외\s*주식|미국\s*주식|신흥국\s*외환|이머징\s*외환", re.I),
    ),
]

# Body-header guard for non-KOSPI foreign equity/credit reports inside 경제/파생 (1A)
NON_KOSPI_HEADER_RE = re.compile(
    r"(해외\s*주식\s*/\s*중국\s*주식|글로벌\s*크레딧|미국\s*하이일드|EPS\s*LIVE\s*#)",
    re.I,
)

# PDF table source matchers
TABLE_SOURCE_PATTERNS = {
    "ibk_start": re.compile(r"start\s*with\s*ibks", re.I),
    "yuanta_dmv": re.compile(r"daily\s*market\s*view", re.I),
    "woori_forex": re.compile(r"forex\s*live", re.I),
}

# Known H01 bad/future-leaking report_idx exclusions (Drive audit H01)
H01_EXCLUDED_DOC_IDS = {"649852"}

# Strict epistemic uncertainty lexicon (removed directional '하락/매도/약세/급락' and false-positive '주의')
EPISTEMIC_UNCERTAINTY_TERMS = [
    "불확실", "변동성", "혼조", "관망", "경계", "우려", "리스크", "불안",
    "신중", "보수적", "불투명", "예측불가", "변수", "긴장", "갈등", "분쟁", "관세",
]
UNCERTAINTY_EXCLUDE_RE = re.compile(
    r"(위험선호|변동성\s*(완화|축소|둔화)|우려\s*(완화|해소)|경계감?\s*(완화|후퇴)|불확실성\s*(완화|해소))",
    re.I,
)

# Official 2024-2027 BOK Monetary Policy Committee & FOMC KST announcement dates
# Note: BOK announces ~10:00 KST (D=0 is pre-announcement at 09:00 KST).
# FOMC announces ~03:00-04:00 KST (D=0 at 09:00 KST is POST-announcement -> tracked via cal_fomc_d0_post).
BOK_DATES = [
    "2024-01-11", "2024-02-22", "2024-04-12", "2024-05-23",
    "2024-07-11", "2024-08-22", "2024-10-11", "2024-11-28",
    "2025-01-16", "2025-02-25", "2025-04-17", "2025-05-29",
    "2025-07-10", "2025-08-28", "2025-10-23", "2025-11-27",
    "2026-01-15", "2026-02-26", "2026-04-10", "2026-05-28",
    "2026-07-16", "2026-08-27", "2026-10-22", "2026-11-26",
    "2027-01-14", "2027-02-25",
]
FOMC_KST_DATES = [
    "2024-02-01", "2024-03-21", "2024-05-02", "2024-06-13",
    "2024-08-01", "2024-09-19", "2024-11-08", "2024-12-19",
    "2025-01-30", "2025-03-20", "2025-05-08", "2025-06-19",
    "2025-07-31", "2025-09-18", "2025-10-30", "2025-12-11",
    "2026-01-29", "2026-03-19", "2026-04-30", "2026-06-18",
    "2026-07-30", "2026-09-17", "2026-10-29", "2026-12-10",
    "2027-01-28",
]

# OpenDART report_nm classification patterns (KOSPI Y original filings only)
DART_EVENT_PATTERNS = {
    "cnt_dart_prelim": re.compile(r"영업\(잠정\)실적"),
    "cnt_dart_supply": re.compile(r"단일판매[ㆍ·]?공급계약체결"),
    "cnt_dart_buyback": re.compile(r"자기주식(취득|신탁계약체결|소각)"),
    "cnt_dart_dilution": re.compile(r"(유상증자결정|전환사채권발행결정|신주인수권부사채권발행결정)"),
    "cnt_dart_pl_change": re.compile(r"매출액\s*또는\s*손익구조"),
    "cnt_dart_dividend": re.compile(r"현금[ㆍ·]?현물배당결정"),
}
DART_CORRECTION_RE = re.compile(r"\[(기재정정|첨부정정|첨부추가)\]")

# Rubric v1.1 field specifications
VOL_FIELDS = ["risk", "uncertainty"]
DIR_FIELDS = [
    "outlook",
    "policy_kr",
    "policy_us",
    "earn_mkt",
    "earn_lead",
    "flow_foreign",
    "fx_krw",
    "macro_kr",
]
VALID_DIR_VALUES = {-1.0, -0.5, 0.0, 0.5, 1.0}
VALID_VOL_VALUES = {0, 1, 2, 3}


def lead_sector_for_date(date_str: str) -> str:
    yr = date_str[:4]
    half = f"{yr}-H1" if date_str[5:7] <= "06" else f"{yr}-H2"
    return LEAD_SECTOR_BY_HALF.get(half, "반도체")


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_prompt(lead_sector: str = "반도체") -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").replace("{lead_sector}", lead_sector)


def classify_text_series(title: str, category: str, subcat: str = "") -> tuple[str | None, bool, str]:
    """Return (source_id, include_for_llm, reason)."""
    t = title or ""
    for ex_id, pat in EXCLUDED_TEXT_PATTERNS:
        if pat.search(t):
            return ex_id, False, f"excluded:{ex_id}"
    for sid, _broker, pat in DAILY_TEXT_SERIES:
        if pat.search(t):
            return sid, True, "daily_whitelist"
    cat = (category or "").strip()
    sc = (subcat or "").strip()
    # 1A: Exclude 해외 subcategory from 파생 (prevents China/US equity contamination)
    if cat == "파생" and sc == "해외":
        return "cat_파생_해외", False, "excluded:foreign_subcat"
    if cat in ("경제", "파생"):
        return f"cat_{cat}", True, f"extra_category:{cat}"
    return None, False, "not_in_text_scope"
