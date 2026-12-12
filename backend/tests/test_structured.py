"""정형 데이터 적재 규칙 테스트: 언제 알 수 있었나(available_at)와 장중 값 버리기."""
from datetime import date

from app.ingest.structured import parse_file


def rows(src: str, dataset: str, doc: dict) -> list:
    return [r for _, r in parse_file(src, dataset, doc)]


def test_fred_available_next_day() -> None:
    doc = {"fetched_at": "2026-12-10T09:00:00+09:00", "meta": {}, "data": [{"date": "2026-12-08", "value": 21.8}]}
    assert rows("fred", "VIX", doc) == [("fred:VIX", date(2026, 12, 8), 21.8, date(2026, 12, 9))]


def test_ecos_monthly_available_next_month() -> None:
    doc = {"fetched_at": "2026-12-10T09:00:00+09:00", "meta": {"cycle": "M", "desc": "CPI"},
           "data": [{"TIME": "202611", "DATA_VALUE": "120.4", "UNIT_NAME": "2020=100"}]}
    assert rows("ecos", "cpi", doc) == [("ecos:cpi", date(2026, 11, 1), 120.4, date(2026, 12, 5))]


def test_toss_drops_same_day_partial_candle() -> None:
    doc = {"fetched_at": "2026-12-10T09:22:15+09:00", "meta": {}, "data": [
        {"timestamp": "2026-12-09T00:00:00.000+09:00", "closePrice": "5400", "volume": "1"},
        {"timestamp": "2026-12-10T00:00:00.000+09:00", "closePrice": "5381", "volume": "1"}]}
    closes = [r for r in rows("toss", "candles_1d_KOSPI", doc) if r[0] == "toss:KOSPI:closePrice"]
    assert closes == [("toss:KOSPI:closePrice", date(2026, 12, 9), 5400.0, date(2026, 12, 9))]


def test_toss_investor_net_from_buy_sell_when_missing() -> None:
    doc = {"fetched_at": "2026-12-10T09:00:00+09:00", "meta": {}, "data": [
        {"date": "2026-12-09", "institution": {"buyAmount": "100", "sellAmount": "30"}}]}
    assert rows("toss", "investor_1d_KOSPI", doc) == [("toss:KOSPI:institution_net", date(2026, 12, 9), 70.0, date(2026, 12, 9))]


def test_krx_idx_skips_empty_and_keeps_market_in_key() -> None:
    from app.ingest.structured import parse_krx_idx
    got = [r for _, r in parse_krx_idx([
        {"BAS_DD": "20260630", "IDX_CLSS": "KOSPI", "IDX_NM": "전기·전자", "CLSPRC_IDX": "1,234.5"},
        {"BAS_DD": "20260630", "IDX_CLSS": "KOSPI", "IDX_NM": "코스피", "CLSPRC_IDX": ""}])]
    assert got == [("krx:KOSPI:전기·전자:close", date(2026, 6, 30), 1234.5, date(2026, 6, 30))]
