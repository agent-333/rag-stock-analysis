"""미국 데이터 적재 규칙 테스트: 시장별 공개일과 개정 지표의 첫 발표값."""
from datetime import date

from app.ingest.us_market import parse_fred, parse_yf


def yf_doc(tz: str) -> dict:
    return {"ticker": "^X", "description": "X", "exchange_timezone": tz,
            "rows": [{"date": "2026-06-29", "close": 10.0}, {"date": "2026-06-30", "close": None}]}


def test_yf_us_available_next_day_asia_same_day() -> None:
    assert [r for _, r in parse_yf(yf_doc("America/New_York"))] == [("yf:^X:close", date(2026, 6, 29), 10.0, date(2026, 6, 30))]
    assert [r for _, r in parse_yf(yf_doc("Asia/Tokyo"))] == [("yf:^X:close", date(2026, 6, 29), 10.0, date(2026, 6, 29))]


def test_fred_vintage_keeps_first_release() -> None:
    doc = {"series_id": "CPIAUCSL", "description_ko": "CPI", "mode": "vintage", "meta": {}, "observations": [
        {"date": "2026-05-01", "value": 334.1, "realtime_start": "2026-07-15", "realtime_end": "2026-06-30"},
        {"date": "2026-05-01", "value": 333.9, "realtime_start": "2026-06-10", "realtime_end": "2026-07-14"}]}
    assert [r for _, r in parse_fred(doc)] == [("fred:CPIAUCSL", date(2026, 5, 1), 333.9, date(2026, 6, 10))]


def test_fred_latest_available_next_day() -> None:
    doc = {"series_id": "DGS10", "description_ko": "10년", "mode": "latest", "meta": {},
           "observations": [{"date": "2026-06-30", "value": 4.44}, {"date": "2026-07-01", "value": None}]}
    assert [r for _, r in parse_fred(doc)] == [("fred:DGS10", date(2026, 6, 30), 4.44, date(2026, 7, 1))]


def test_collect_reads_both_folder_layouts(tmp_path) -> None:
    import json
    from app.ingest.us_market import collect
    fred = {"series_id": "DGS10", "description_ko": "10년", "mode": "latest", "meta": {},
            "observations": [{"date": "2026-12-09", "value": 4.1}]}
    for yf_dir, fred_dir in (("yfinance/data/market", "fred/data"), ("yfinance/market", "fred")):
        root = tmp_path / yf_dir.split("/")[1]
        for d, doc in ((yf_dir, yf_doc("America/New_York")), (fred_dir, fred)):
            (root / d).mkdir(parents=True)
            (root / d / "x.json").write_text(json.dumps(doc))
        series, _ = collect(root)
        assert set(series) == {"yf:^X:close", "fred:DGS10"}
