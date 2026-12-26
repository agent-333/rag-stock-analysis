"""Central configuration for NASDAQ unstructured feature pipeline (v1.1)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from ._paths import FACTOR_AGENT_ROOT, DRIVE_DIR, US_DATA_DIR, US_ADDON_DIR, OUTPUTS_DIR
from zoneinfo import ZoneInfo

_STRUCTURING = Path(__file__).resolve().parent.parent
US_DATA_ROOT = US_DATA_DIR
ADDON_CACHE_DIR = US_ADDON_DIR
# 2023-12-10~2025-12-31 미국 시황 기사 (공유 드라이브, 12/21 수집)
TAVILY_HIST_PATH = DRIVE_DIR / "Tavily 미국 시황 기사 (2023.12.10~2025.12.31)" / "results.jsonl"
SCHEMA_PATH = _STRUCTURING / "schema" / "nasdaq_unstructured_v1.json"
PROMPT_PATH = _STRUCTURING / "schema" / "prompt_nasdaq_v1.md"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "nasdaq_v1_1"

SCHEMA_VERSION = "v1.1"
ET = ZoneInfo("America/New_York")
CUTOFF_HOUR_ET = 9
CUTOFF_MINUTE_ET = 0

# Coverage tier boundaries (verified against Drive + local data)
TIER_A_START = "2023-12-10"
TIER_A_END = "2026-12-09"
# 기사 AI 채점 구간의 시작. 과거 기사(2023-12~2025)까지 채점하려면 환경변수 NASDAQ_TIER_B_START=2023-12-11
TIER_B_START = os.environ.get("NASDAQ_TIER_B_START", "2026-01-02")
TIER_B_END = "2026-12-09"
TIER_C_START = "2026-01-02"
TIER_C_END = "2026-09-30"

# Curated ~41 NASDAQ mega-cap / semiconductor / AI / software leaders (all exchange == "Nasdaq")
NASDAQ_LEADERS = {
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "AVGO", "NFLX",
    "COST", "AMD", "ADBE", "CSCO", "PEP", "TMUS", "INTC", "QCOM", "TXN", "AMAT",
    "INTU", "AMGN", "ISRG", "BKNG", "LRCX", "MU", "KLAC", "ASML", "ARM", "PANW",
    "CRWD", "SNPS", "CDNS", "MRVL", "MELI", "PYPL", "PLTR", "APP", "SMCI", "WDAY", "ADP",
}

# Official FOMC policy decision dates (ET, 14:00 ET release -> D=0 at 09:00 ET is pre-announcement, D+1 is post)
FOMC_ET_DATES = [
    # 2023
    "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    # 2027 (horizon buffer so year-end D-days are never null)
    "2027-01-27", "2027-03-17",
]

# Official BLS US CPI release dates (ET, 08:30 ET release -> D=0 at 09:00 ET is POST-release!)
# Verified directly against FRED CPIAUCSL realtime_start vintages
CPI_ET_DATES = [
    "2023-12-12",
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10", "2024-05-15", "2024-06-12",
    "2024-07-11", "2024-08-14", "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13", "2025-06-11",
    "2025-07-15", "2025-08-12", "2025-09-11", "2025-10-24", "2025-12-18",
    "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10",
    "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10",
    "2027-01-13", "2027-02-11",
]

# Official BLS US Employment / NFP release dates (ET, 08:30 ET release -> D=0 at 09:00 ET is POST-release!)
# Verified directly against FRED PAYEMS realtime_start vintages
NFP_ET_DATES = [
    "2023-12-08",
    "2024-01-05", "2024-02-02", "2024-03-08", "2024-04-05", "2024-05-03", "2024-06-07",
    "2024-07-05", "2024-08-02", "2024-09-06", "2024-10-04", "2024-11-01", "2024-12-06",
    "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04", "2025-05-02", "2025-06-06",
    "2025-07-03", "2025-08-01", "2025-09-05", "2025-11-20", "2025-12-16",
    "2026-01-09", "2026-02-11", "2026-03-06", "2026-04-03", "2026-05-08", "2026-06-05",
    "2026-07-02", "2026-08-07", "2026-09-04", "2026-10-02", "2026-11-06", "2026-12-04",
    "2027-01-08", "2027-02-05",
]

# Rubric v1.1-NASDAQ (10 crisp fields)
VOL_FIELDS = ["risk", "uncertainty"]
DIR_FIELDS = [
    "outlook_ndx",
    "fed_policy",
    "inflation_us",
    "macro_us",
    "bigtech_earn",
    "ai_capex",
    "tariff_reg",
]
VALID_DIR_VALUES = {-1.0, -0.5, 0.0, 0.5, 1.0}
VALID_VOL_VALUES = {0, 1, 2, 3}

# Tavily filtering & stratification rules
TAVILY_INCLUDED_QUERIES = [
    "fomc", "us_cpi", "us_jobs", "treasury", "us_equity",
    "ai_chips", "memory", "export_ctrl", "tariffs",
]
TAVILY_DAILY_CAP_K = 15
TAVILY_MAX_LLM_CHARS = 8000
TAVILY_MIN_CLEAN_CHARS = 400

TAVILY_EXCLUDED_DOMAINS = {
    "youtube.com", "youtu.be", "facebook.com", "m.facebook.com",
    "instagram.com", "x.com", "twitter.com", "reddit.com", "tiktok.com",
    "public.com", "ally.com", "cso.ie", "arxiv.org", "ssrn.com",
    "videocardz.com", "pcgamer.com", "ign.com", "kotaku.com",
}

TAVILY_PUBLISHER_TIER = {
    "federalreserve.gov": 1,
    "bls.gov": 1,
    "bea.gov": 1,
    "treasury.gov": 1,
    "reuters.com": 2,
    "apnews.com": 2,
    "cnbc.com": 2,
    "wsj.com": 2,
    "bloomberg.com": 2,
    "ft.com": 2,
    "barrons.com": 3,
    "marketwatch.com": 3,
    "axios.com": 3,
    "investors.com": 3,
    "morningstar.com": 3,
    "schwab.com": 3,
    "finance.yahoo.com": 4,
    "cnn.com": 4,
    "kitco.com": 4,
    "fool.com": 5,
    "greenwichtime.com": 6,
    "thesunchronicle.com": 6,
    "bozemandailychronicle.com": 6,
    "insurancenewsnet.com": 6,
}

# English epistemic uncertainty lexicon (excludes calming/easing phrases)
EN_UNCERTAINTY_TERMS = [
    "uncertain", "uncertainty", "volatile", "volatility", "cautious", "caution",
    "unpredictable", "ambiguity", "ambiguous", "turmoil", "turbulence",
    "headwind", "headwinds", "risk", "risks", "concern", "concerns",
    "worries", "worry", "fear", "fears", "tariff", "tariffs", "stagflation",
    "recession", "selloff", "sell-off", "geopolitical", "tension", "tensions",
]
EN_UNCERTAINTY_EXCLUDE_RE = re.compile(
    r"\b(volatility\s+(eased|easing|calmed|subsided|fell|dropped|declined)|"
    r"uncertainty\s+(eased|easing|faded|lifted|cleared)|"
    r"risk[-\s]on|fears?\s+(eased|easing|subsided|faded)|"
    r"concerns?\s+(eased|easing|subsided))\b",
    re.I,
)

# Finnhub analyst PT / rating revision regexes
FH_PT_UP_RE = re.compile(
    r"\b(raises?|boosts?|hikes?|lifts?|ups|upgrades?)\b.{0,45}"
    r"\b(price\s+target|target\s+price|\bpt\b|to\s+buy|to\s+outperform|to\s+overweight|to\s+strong\s+buy)\b",
    re.I,
)
FH_PT_DN_RE = re.compile(
    r"\b(lowers?|cuts?|slashes?|trims?|reduces?|downgrades?)\b.{0,45}"
    r"\b(price\s+target|target\s+price|\bpt\b|to\s+sell|to\s+underperform|to\s+underweight|to\s+hold|to\s+neutral)\b",
    re.I,
)


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")
