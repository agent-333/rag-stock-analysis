"""US NASDAQ trading-day calendar & macro event countdowns (v1.1)."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from pathlib import Path

from .config import (
    ADDON_CACHE_DIR,
    CPI_ET_DATES,
    FOMC_ET_DATES,
    NFP_ET_DATES,
    US_DATA_ROOT,
)

# US NYSE/NASDAQ market holidays in late Dec 2026 - Feb 2027 (buffer after 2026-12-09)
US_HOLIDAYS_BUFFER = {
    "2026-12-25",  # Christmas
    "2027-01-01",  # New Year's Day
    "2027-01-18",  # MLK Jr. Day
    "2027-02-15",  # Presidents' Day
}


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


def _is_third_friday(iso: str) -> bool:
    d = date.fromisoformat(iso)
    return d.weekday() == 4 and 15 <= d.day <= 21


class USCalendar:
    """Ordered list of NASDAQ trading dates (YYYY-MM-DD) from yfinance ^IXIC."""

    def __init__(self, trading_days: list[str]) -> None:
        self.days = sorted(set(trading_days))
        self._index = {d: i for i, d in enumerate(self.days)}

    @classmethod
    def from_ixic_json(cls, ixic_path: Path | None = None) -> "USCalendar":
        if ixic_path is None:
            cand = ADDON_CACHE_DIR / "_IXIC_1209.json"
            ixic_path = cand if cand.exists() else (US_DATA_ROOT / "yfinance" / "data" / "market" / "_IXIC.json")
        raw = json.loads(ixic_path.read_text(encoding="utf-8"))
        rows = raw.get("rows", raw.get("data", []))
        days = {str(r["date"])[:10] for r in rows if r.get("date")}
        if days:
            last_d = max(days)
            next_start = (date.fromisoformat(last_d) + timedelta(days=1)).isoformat()
            if next_start <= "2027-02-28":
                days.update(_weekdays_between(next_start, "2027-02-28", US_HOLIDAYS_BUFFER))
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
        """Compute zero-leakage US macro calendar features at 09:00:00 ET.

        - FOMC announces at 14:00 ET -> at 09:00 ET on FOMC day, days_to_fomc = 0 (5h pre-decision);
          on the next trading day (D+1), cal_fomc_d1_post = 1.
        - CPI & NFP announce at 08:30 ET -> at 09:00 ET on release day, they ALREADY happened!
          So cal_macro_d0_post = 1 on CPI/NFP day, and cal_days_to_cpi / cal_days_to_nfp count strictly upcoming releases.
        """
        prev_td = self.prev_trading_day(date_str)
        fomc_d1_post = 1 if (prev_td is not None and prev_td in FOMC_ET_DATES) else 0
        cpi_set = set(CPI_ET_DATES)
        nfp_set = set(NFP_ET_DATES)
        macro_d0_post = 1 if (date_str in cpi_set or date_str in nfp_set) else 0
        opex_d0 = 1 if _is_third_friday(date_str) else 0

        return {
            "cal_days_to_fomc": self.trading_days_until(date_str, FOMC_ET_DATES, strict_future=False),
            "cal_fomc_d1_post": fomc_d1_post,
            "cal_days_to_cpi": self.trading_days_until(date_str, CPI_ET_DATES, strict_future=True),
            "cal_days_to_nfp": self.trading_days_until(date_str, NFP_ET_DATES, strict_future=True),
            "cal_macro_d0_post": macro_d0_post,
            "cal_opex_d0": opex_d0,
            "cal_ok": 1,
        }
