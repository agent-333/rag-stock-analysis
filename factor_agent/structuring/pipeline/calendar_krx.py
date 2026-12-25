"""KRX trading-day calendar (v1.1).

Restores the 2 missing 2026 KRX trading days (2026-04-23, 2026-10-12) absent from IBKS CSV,
extends trading days through Jan 2027 so year-end BOK/FOMC countdowns never silently become null,
and separates FOMC post-announcement (03:00-04:00 KST -> already happened at 09:00 KST) from BOK pre-announcement.
"""

from __future__ import annotations

import csv
import json
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from pathlib import Path

from .config import BOK_DATES, FACTOR_AGENT_ROOT, FOMC_KST_DATES, IBKS_DAILY_CSV
from ._paths import US_DATA_DIR

KS11_YF_JSON = US_DATA_DIR / "yfinance" / "data" / "market" / "_KS11.json"

# Official KRX trading days verified missing from IBKS Daily CSV + late-Dec 2026 / Jan 2027 weekdays
EXTRA_KRX_DAYS_2026 = ["2026-04-23", "2026-10-12"]
HOLIDAYS_DEC26_JAN27 = {"2026-12-25", "2026-12-31", "2027-01-01"}


def _weekdays_between(start_iso: str, end_iso: str, holidays: set[str]) -> list[str]:
    d = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    out: list[str] = []
    while d <= end:
        iso = d.isoformat()
        if d.weekday() < 5 and iso not in holidays:
            out.append(iso)
        d += timedelta(days=1)
    return out


class KRXCalendar:
    """Ordered list of KRX trading dates (YYYY-MM-DD)."""

    def __init__(self, trading_days: list[str]) -> None:
        self.days = sorted(set(trading_days))
        self._index = {d: i for i, d in enumerate(self.days)}

    @classmethod
    def from_ibks_csv(cls, csv_path: Path = IBKS_DAILY_CSV) -> "KRXCalendar":
        days: set[str] = set(EXTRA_KRX_DAYS_2026)
        if KS11_YF_JSON.exists():
            try:
                ks_data = json.loads(KS11_YF_JSON.read_text(encoding="utf-8"))
                for r in ks_data.get("rows", []):
                    d = str(r.get("date", "")).strip()
                    if len(d) == 10 and d[4] == "-":
                        days.add(d)
            except Exception:
                pass
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    for col in ("report_date", "KOSPI_basis_date"):
                        val = (row.get(col) or "").strip()
                        if len(val) == 10 and val[4] == "-":
                            days.add(val)
        # Extend through 2027-02-28 so year-end BOK/FOMC D-day never becomes null
        days.update(_weekdays_between("2026-12-10", "2027-02-28", HOLIDAYS_DEC26_JAN27))
        return cls(sorted(days))

    def is_trading_day(self, date_str: str) -> bool:
        return date_str in self._index

    def next_trading_day(self, date_str: str) -> str | None:
        pos = bisect_right(self.days, date_str)
        return self.days[pos] if pos < len(self.days) else None

    def on_or_after(self, date_str: str) -> str | None:
        pos = bisect_left(self.days, date_str)
        return self.days[pos] if pos < len(self.days) else None

    def prev_trading_day(self, date_str: str) -> str | None:
        pos = bisect_left(self.days, date_str) - 1
        return self.days[pos] if pos >= 0 else None

    def slice_days(self, start_date: str, end_date: str) -> list[str]:
        return [d for d in self.days if start_date <= d <= end_date]

    def trading_days_until(
        self, from_date: str, event_dates: list[str], strict_future: bool = False
    ) -> int | None:
        """Trading days from from_date until next event date (>= or strictly > from_date)."""
        if from_date not in self._index:
            return None
        cur_idx = self._index[from_date]
        for ev in sorted(event_dates):
            if (ev > from_date) if strict_future else (ev >= from_date):
                ev_td = self.on_or_after(ev)
                if ev_td is not None and ev_td in self._index:
                    return self._index[ev_td] - cur_idx
        return None

    def calendar_features(self, date_str: str) -> dict[str, int | None]:
        # BOK announces ~10:00 KST -> at 09:00 KST on BOK day, days_to_bok = 0 (1h pre-announcement)
        # FOMC announces ~03:00-04:00 KST -> at 09:00 KST on FOMC day, it ALREADY happened!
        # So cal_fomc_d0_post = 1 on FOMC day, and cal_days_to_fomc counts strictly upcoming FOMC.
        fomc_post = 1 if date_str in FOMC_KST_DATES else 0
        return {
            "cal_days_to_bok": self.trading_days_until(date_str, BOK_DATES, strict_future=False),
            "cal_days_to_fomc": self.trading_days_until(date_str, FOMC_KST_DATES, strict_future=True),
            "cal_fomc_d0_post": fomc_post,
        }
