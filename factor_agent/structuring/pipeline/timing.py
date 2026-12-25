"""Strict pre-market 09:00 KST timing & zero-leakage usable_session resolver (v1.1).

Fixes from 3-critic audit:
- Monday evening-prep fix: allows prev_trading_day >= 15:00 KST (Friday 15:00 for Monday), not calendar ld-9h.
- Converts valid UTC/Z/+00 PDF timestamps to KST instead of blindly marking them suspect.
- Template timestamps are keyed by (broker, YYYY-MM-DD HH:MM) across >= 2 distinct list_dates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .calendar_krx import KRXCalendar
from .config import CUTOFF_HOUR_KST, CUTOFF_MINUTE_KST

KST = timezone(timedelta(hours=9))
UTC = timezone.utc

FILENAME_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
PDF_DATE_RE = re.compile(
    r"D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})([+-Z])?(\d{2})?'?(\d{2})?"
)


@dataclass
class TimingResult:
    list_date: str
    ts_filename: datetime | None
    ts_pdf_created: datetime | None
    available_at: datetime | None
    time_basis: str  # filename_stamp | pdf_created | list_date_only | suspect
    usable_session: str | None
    cutoff_passed: bool


def parse_filename_timestamp(orig_filename: str | None) -> datetime | None:
    if not orig_filename:
        return None
    m = FILENAME_TS_RE.match(orig_filename.strip())
    if not m:
        return None
    try:
        y, mo, d, hh, mm, ss = map(int, m.groups())
        if not (2020 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31):
            return None
        return datetime(y, mo, d, hh, mm, ss, tzinfo=KST)
    except ValueError:
        return None


def parse_pdf_creation_date_raw(raw: str | None) -> tuple[datetime | None, bool]:
    """Parse PDF CreationDate string into KST. Accepts +09, Z, +00; rejects malformed/-09."""
    if not raw or not isinstance(raw, str):
        return None, False
    m = PDF_DATE_RE.search(raw)
    if not m:
        return None, False
    y, mo, d, hh, mm, ss = map(int, m.groups()[:6])
    tz_sign, tz_h, tz_m = m.groups()[6:9]
    try:
        if tz_sign == "+" and tz_h == "09" and (tz_m in (None, "00")):
            return datetime(y, mo, d, hh, mm, ss, tzinfo=KST), True
        if tz_sign == "Z" or (tz_sign in ("+", "-") and tz_h == "00" and (tz_m in (None, "00"))):
            return datetime(y, mo, d, hh, mm, ss, tzinfo=UTC).astimezone(KST), True
        # Unknown/ambiguous timezone (e.g. -09) -> suspect
        return datetime(y, mo, d, hh, mm, ss, tzinfo=KST), False
    except ValueError:
        return None, False


def parse_pdf_creation_date(pdf_path: Path | None) -> tuple[datetime | None, bool]:
    if not pdf_path or not pdf_path.exists():
        return None, False
    try:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            raw = (pdf.metadata or {}).get("CreationDate")
        return parse_pdf_creation_date_raw(raw)
    except Exception:
        return None, False


def is_valid_candidate(dt: datetime, list_date: str) -> bool:
    ld = datetime.strptime(list_date, "%Y-%m-%d").replace(tzinfo=KST)
    ld_end = ld.replace(hour=23, minute=59, second=59)
    if dt > ld_end:
        return False
    if dt < ld - timedelta(days=7):
        return False
    return True


def resolve_timing(
    list_date: str,
    calendar: KRXCalendar,
    orig_filename: str | None = None,
    pdf_path: Path | None = None,
    pdf_creation_raw: str | None = None,
    broker: str = "",
    template_timestamps: set[tuple[str, str]] | None = None,
) -> TimingResult:
    """Determine available_at and usable_session strictly under 09:00 KST cutoff."""
    ts_fn = parse_filename_timestamp(orig_filename)
    if pdf_creation_raw is not None:
        ts_pdf, pdf_tz_ok = parse_pdf_creation_date_raw(pdf_creation_raw)
    else:
        ts_pdf, pdf_tz_ok = parse_pdf_creation_date(pdf_path)

    candidates: list[tuple[datetime, str]] = []
    if ts_fn is not None and is_valid_candidate(ts_fn, list_date):
        candidates.append((ts_fn, "filename_stamp"))

    if ts_pdf is not None and pdf_tz_ok:
        key = (broker, ts_pdf.strftime("%Y-%m-%d %H:%M"))
        is_template = bool(template_timestamps and key in template_timestamps)
        if not is_template and is_valid_candidate(ts_pdf, list_date):
            candidates.append((ts_pdf, "pdf_created"))

    if not candidates:
        usable = calendar.next_trading_day(list_date)
        basis = "suspect" if (ts_pdf is not None and not pdf_tz_ok) else "list_date_only"
        return TimingResult(
            list_date=list_date,
            ts_filename=ts_fn,
            ts_pdf_created=ts_pdf,
            available_at=None,
            time_basis=basis,
            usable_session=usable,
            cutoff_passed=True,
        )

    avail_dt, basis = max(candidates, key=lambda x: x[0])

    # If candidate date < list_date, allow previous-trading-day afternoon/evening prep (>= 15:00 KST)
    if avail_dt.strftime("%Y-%m-%d") < list_date:
        prev_td = calendar.prev_trading_day(list_date)
        if prev_td is not None:
            prev_1500 = datetime.strptime(prev_td, "%Y-%m-%d").replace(
                hour=15, minute=0, second=0, tzinfo=KST
            )
            allowed_prep = avail_dt >= prev_1500
        else:
            allowed_prep = False
        if not allowed_prep:
            usable = calendar.next_trading_day(list_date)
            return TimingResult(
                list_date=list_date,
                ts_filename=ts_fn,
                ts_pdf_created=ts_pdf,
                available_at=None,
                time_basis="list_date_only",
                usable_session=usable,
                cutoff_passed=True,
            )

    # First trading day D where available_at <= D 09:00:00 KST (and D >= list_date)
    base_date = max(avail_dt.strftime("%Y-%m-%d"), list_date)
    first_td = calendar.on_or_after(base_date)
    if first_td is None:
        return TimingResult(list_date, ts_fn, ts_pdf, avail_dt, basis, None, False)

    cutoff = datetime.strptime(first_td, "%Y-%m-%d").replace(
        hour=CUTOFF_HOUR_KST, minute=CUTOFF_MINUTE_KST, second=0, tzinfo=KST
    )
    usable = first_td if avail_dt <= cutoff else calendar.next_trading_day(first_td)

    passed = True
    if usable is not None:
        u_cutoff = datetime.strptime(usable, "%Y-%m-%d").replace(
            hour=CUTOFF_HOUR_KST, minute=CUTOFF_MINUTE_KST, second=0, tzinfo=KST
        )
        passed = avail_dt <= u_cutoff

    return TimingResult(
        list_date=list_date,
        ts_filename=ts_fn,
        ts_pdf_created=ts_pdf,
        available_at=avail_dt,
        time_basis=basis,
        usable_session=usable,
        cutoff_passed=passed,
    )


def cutoff_iso(date_str: str) -> str:
    return f"{date_str}T{CUTOFF_HOUR_KST:02d}:{CUTOFF_MINUTE_KST:02d}:00+09:00"
