"""Strict pre-market 09:00 ET (DST-aware America/New_York) timing resolver (v1.1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .calendar_us import USCalendar
from .config import CUTOFF_HOUR_ET, CUTOFF_MINUTE_ET, ET


@dataclass
class USTimingResult:
    doc_date: str
    available_at: datetime | None
    time_basis: str  # exact_et | date_only | suspect
    usable_session: str | None
    cutoff_passed: bool


def cutoff_dt_et(date_str: str) -> datetime:
    """Return DST-aware 09:00:00 America/New_York datetime for date_str."""
    y, mo, d = map(int, date_str.split("-"))
    return datetime(y, mo, d, CUTOFF_HOUR_ET, CUTOFF_MINUTE_ET, 0, tzinfo=ET)


def cutoff_iso_et(date_str: str) -> str:
    return cutoff_dt_et(date_str).isoformat()


def resolve_et_timing(
    published_at_raw: str | None,
    calendar: USCalendar,
    force_t_minus_1: bool = False,
) -> USTimingResult:
    """Resolve published_at (ISO UTC or ET string) to usable NASDAQ session under 09:00:00 ET cutoff.

    - Missing, midnight-UTC ('00:00:00'), or midnight-ET (00:00:00 ET) timestamps are treated as
      date-only and rolled uniformly to next_trading_day(date_str).
    - When force_t_minus_1=True (mandatory for Tavily, whose crawled raw_content reflects post-hoc
      intraday/post-close liveblog edits on the same URL), ALL docs roll uniformly to
      next_trading_day(et_date) for airtight zero-leakage.
    """
    raw = (published_at_raw or "").strip()
    if len(raw) < 10:
        return USTimingResult("", None, "suspect", None, False)

    date_part = raw[:10]
    if len(raw) == 10 or "T00:00:00" in raw or " 00:00:00" in raw:
        usable = calendar.next_trading_day(date_part)
        return USTimingResult(
            doc_date=date_part,
            available_at=None,
            time_basis="date_only",
            usable_session=usable,
            cutoff_passed=True,
        )

    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_et = dt.astimezone(ET)
    except ValueError:
        usable = calendar.next_trading_day(date_part)
        return USTimingResult(
            doc_date=date_part,
            available_at=None,
            time_basis="suspect",
            usable_session=usable,
            cutoff_passed=True,
        )

    et_date = dt_et.strftime("%Y-%m-%d")
    # Catch midnight-ET timestamps stored in UTC (e.g. 04:00:00Z EDT / 05:00:00Z EST)
    if dt_et.hour == 0 and dt_et.minute == 0 and dt_et.second == 0:
        usable = calendar.next_trading_day(et_date)
        return USTimingResult(
            doc_date=et_date,
            available_at=None,
            time_basis="date_only",
            usable_session=usable,
            cutoff_passed=True,
        )

    if force_t_minus_1:
        usable = calendar.next_trading_day(et_date)
        passed = True if usable is None else (dt_et <= cutoff_dt_et(usable))
        return USTimingResult(
            doc_date=et_date,
            available_at=dt_et,
            time_basis="uniform_t_minus_1",
            usable_session=usable,
            cutoff_passed=passed,
        )

    first_td = calendar.on_or_after(et_date)
    if first_td is None:
        return USTimingResult(et_date, dt_et, "exact_et", None, False)

    c_dt = cutoff_dt_et(first_td)
    usable = first_td if dt_et <= c_dt else calendar.next_trading_day(first_td)
    passed = True
    if usable is not None:
        passed = dt_et <= cutoff_dt_et(usable)

    return USTimingResult(
        doc_date=et_date,
        available_at=dt_et,
        time_basis="exact_et",
        usable_session=usable,
        cutoff_passed=passed,
    )
