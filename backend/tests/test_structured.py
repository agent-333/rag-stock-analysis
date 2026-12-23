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


def test_krx_web_valuation_and_file_filter() -> None:
    from app.ingest.structured import parse_krx_web
    doc = {"output": [{"TRD_DD": "2016/12/29", "WT_PER": "13.92", "WT_STKPRC_NETASST_RTO": "1.00", "DIV_YD": "-"}]}
    got = sorted(r for _, r in parse_krx_web("index_valuation_daily_kospi200_2016", doc))
    d = date(2016, 12, 29)
    assert got == [("krx:KOSPI200:pbr", d, 1.0, d), ("krx:KOSPI200:per", d, 13.92, d)]
    assert list(parse_krx_web("short_investor_daily_kospi_volume_2017", doc)) == []  # 수량은 안 넣음
    assert list(parse_krx_web("foreign_holding_stock_kospi_20261130", doc)) == []  # 종목별은 안 넣음


def test_krx_web_short_value_total() -> None:
    from app.ingest.structured import parse_krx_web
    doc = {"OutBlock_1": [{"TRD_DD": "2026/11/30", "STR_CONST_VAL1": "1", "STR_CONST_VAL5": "184,689,389,632"}]}
    d = date(2026, 11, 30)
    assert [r for _, r in parse_krx_web("short_investor_daily_kosdaq_value", doc)] == [
        ("krx:KOSDAQ:short_value", d, 184689389632.0, d)]


def test_토스_추가분은_exported_at_당일을_버림(tmp_path):
    import json

    from app.ingest.structured import collect_toss_since
    d = tmp_path / "toss_since_20261210"
    d.mkdir()
    row = lambda day: {"date": day, "foreigner": {"netAmount": 5}}
    (d / "investor_1d_KOSPI.json").write_text(json.dumps(
        {"exported_at": "2026-12-21T21:00:00+09:00", "data": [row("2026-12-18"), row("2026-12-21")]}))
    assert [r[1].isoformat() for _, r in collect_toss_since(tmp_path)] == ["2026-12-18"]


def test_refresh_krx_saves_where_collect_krx_reads(monkeypatch, tmp_path) -> None:
    """매일 받은 KRX 파일을 전체 적재 코드도 그대로 읽는지. 휴장일(빈 응답)과 실패한 날은 건너뜀."""
    import httpx

    from app.ingest import refresh_index as ri
    from app.ingest.structured import collect_krx

    def fake_get(url, params, **_):
        day = params["basDd"]
        rows = [] if day == "20261221" else [
            {"BAS_DD": day, "IDX_CLSS": "KOSPI", "IDX_NM": "코스피", "CLSPRC_IDX": "5,150.48"}]
        return httpx.Response(500 if day == "20261218" else 200, json={"OutBlock_1": rows}, request=httpx.Request("GET", url))

    monkeypatch.setattr(ri, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ri.httpx, "get", fake_get)
    _, obs = ri.refresh_krx("k", date(2026, 12, 22))
    days = {d for _, d in obs}
    assert date(2026, 12, 22) in days and not days & {date(2026, 12, 18), date(2026, 12, 19), date(2026, 12, 21)}
    assert {r[:3] for _, r in collect_krx(tmp_path)} == {r[:3] for r in obs.values()}
