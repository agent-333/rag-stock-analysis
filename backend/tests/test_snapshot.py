"""스냅샷의 물가 상승률 계산과 공시 요약을 확인합니다 (DB 없이)."""
from datetime import date

import app.report.snapshot as snapshot
from app.report.check import check_report
from app.report.snapshot import filing_summary, macro_rows


def test_물가는_1년전_같은달과_비교():
    cpi = [(date(2026, 8 - i, 1) if i < 8 else date(2025, 20 - i, 1), 103.0 if i == 0 else 100.0) for i in range(13)]
    rows = macro_rows([(date(2026, 9, 15), 3.0)], cpi)
    assert rows[0]["value"] == 3.0 and rows[1] == {
        "name": "소비자물가 상승률(전년 같은 달 대비)", "date": "2026-08", "value": 3.0, "unit": "%"}
    assert len(macro_rows([], cpi[:12])) == 0  # 1년 치가 없으면 상승률을 내지 않음


def test_공시_요약은_종류별로_세고_해지는_빼고_예시는_중복없이():
    rows = [("가", "Y", "단일판매ㆍ공급계약체결"), ("가", "Y", "단일판매ㆍ공급계약체결"),
            ("나", "K", "주요사항보고서(유상증자결정)"), ("다", "Y", "주요사항보고서(자기주식취득신탁계약해지결정)")]
    s = filing_summary(rows)
    assert s["counts"] == {"공급계약": 2, "유상증자": 1}
    assert s["kospi_examples"] == ["가: 단일판매ㆍ공급계약체결"]


def test_공시_건수와_금리는_한줄요약에_써도_됨():
    snap = {"korea": [], "flows": [], "macro": [{"value": 3.0}], "filings": {"counts": {"공급계약": 31}}}
    draft = {"one_line": "공급계약 공시 31건, 기준금리 3.0%", "yesterday": {"text": "", "sources": []},
             "us_impact": {"text": "", "sources": []}, "factors": [], "sectors": [], "risks": []}
    assert check_report(draft, snap, {}) == []
    draft["one_line"] = "공급계약 공시 40건"
    assert check_report(draft, snap, {})


def test_마감선_한국은_어제까지_간밤은_오늘_날짜_제외(monkeypatch):
    calls = []
    monkeypatch.setattr(snapshot, "prev_trading_day", lambda d: date(2026, 11, 27))
    monkeypatch.setattr(snapshot, "latest_filings", lambda d: None)
    monkeypatch.setattr(snapshot, "latest_values", lambda keys, as_of, n, available_by=None:
                        calls.append((keys, as_of, n, available_by)) or {k: [] for k in keys})
    s = snapshot.build_snapshot(date(2026, 11, 30))  # 월요일 아침
    kr = next(c for c in calls if snapshot.KOREA["KOSPI"] in c[0])
    us = next(c for c in calls if snapshot.OVERNIGHT["S&P500"] in c[0])
    assert s["base_date"] == "2026-11-27" and (kr[1], kr[3]) == (date(2026, 11, 27), None)
    # 간밤 값은 오늘(30일) 이전 날짜만: 오늘 오후에 끝나는 닛케이 등 아시아 장은 날짜가 30일이라 못 들어옴
    assert (us[1], us[3]) == (date(2026, 11, 29), date(2026, 11, 30))
    assert us[2] >= 10  # 긴 연휴 뒤에도 비교 기준(어제 전 마지막 장)이 남을 만큼 넉넉히


def test_간밤_변화는_어제_한국_장_전에_끝난_미국_종가_대비():
    # 10/9 한국 휴장 → 10/12 아침: 10/8·10/9 미국 장 둘 다 어제(10/8) 한국 장 뒤에 열림 → 10/7 종가 대비 누적
    ewy = [(date(2026, 10, 9), 177.24), (date(2026, 10, 8), 176.29), (date(2026, 10, 7), 183.69)]
    r = snapshot.overnight_row("EWY", ewy, date(2026, 10, 8))
    assert (r["date"], r["since"], r["change_pct"]) == ("2026-10-09", "2026-10-07", -3.51)
    # 평일: 어제 미국 장 하루치
    us = [(date(2026, 11, 24), 101.0), (date(2026, 11, 23), 100.0)]
    assert snapshot.overnight_row("S&P500", us, date(2026, 11, 24))["change_pct"] == 1.0
    # 11/26 미국 휴장(추수감사절) → 11/27 아침: 11/25 장은 어제(11/26) 한국 장이 이미 반영 → 행 없음
    us = [(date(2026, 11, 25), 101.0), (date(2026, 11, 24), 100.0)]
    assert snapshot.overnight_row("S&P500", us, date(2026, 11, 26)) is None


def test_묵은_공시는_어제_것처럼_보이지_않음(monkeypatch):
    monkeypatch.setattr(snapshot, "prev_trading_day", lambda d: date(2026, 12, 11))
    monkeypatch.setattr(snapshot, "latest_values", lambda keys, as_of, n, available_by=None: {k: [] for k in keys})
    fake = lambda day: (lambda d: {"date": day, "counts": {}, "kospi_examples": []})
    monkeypatch.setattr(snapshot, "latest_filings", fake("2026-12-10"))  # 어제(12/11) 공시가 아직 안 들어옴
    assert snapshot.build_snapshot(date(2026, 12, 14))["filings"] is None
    monkeypatch.setattr(snapshot, "latest_filings", fake("2026-12-11"))
    assert snapshot.build_snapshot(date(2026, 12, 14))["filings"]["date"] == "2026-12-11"


def test_미국_주식시장이_쉬었으면_간밤_표_없음(monkeypatch):
    monkeypatch.setattr(snapshot, "prev_trading_day", lambda d: date(2026, 11, 26))
    monkeypatch.setattr(snapshot, "latest_filings", lambda d: None)
    vix = [(date(2026, 11, 26), 26.8), (date(2026, 11, 25), 28.29)]  # VIX 는 추수감사절(11/26)에도 값이 있음
    other = [(date(2026, 11, 25), 1.0), (date(2026, 11, 24), 1.0)]
    monkeypatch.setattr(snapshot, "latest_values", lambda keys, as_of, n, available_by=None:
                        {k: vix if k == snapshot.OVERNIGHT["VIX"] else other for k in keys})
    assert snapshot.build_snapshot(date(2026, 11, 27))["overnight"] == []


def test_오래된_값은_표에서_뺌():
    vals = {"k": [(date(2026, 11, 10), 2.0), (date(2026, 11, 9), 1.0)],
            "j": [(date(2026, 11, 27), 2.0), (date(2026, 11, 26), 1.0)]}
    rows = snapshot.fresh_rows({"끊긴 자료": "k", "어제 자료": "j"}, vals, date(2026, 11, 27))
    assert [r["name"] for r in rows] == ["어제 자료"]


def test_토스_종가가_없는_날만_KRX_종가로_채움():
    toss = [(date(2026, 12, 9), 100.0), (date(2026, 12, 8), 99.0)]
    krx = [(date(2026, 12, 11), 103.0), (date(2026, 12, 10), 102.0), (date(2026, 12, 9), 555.0)]
    assert snapshot.merge_fallback(toss, krx, 3) == [
        (date(2026, 12, 11), 103.0), (date(2026, 12, 10), 102.0), (date(2026, 12, 9), 100.0)]


def test_yahoo_종가는_거래소_날짜로_읽고_장중인_마지막_봉은_뺌():
    from app.ingest.refresh_index import yahoo_rows
    chart = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "Asia/Seoul",
                 "currentTradingPeriod": {"regular": {"start": 1766534400, "end": 1766557800}}},
        "timestamp": [1766361600, 1766448000, 1766534400],  # 2025-12-22·23·24 09:00 KST
        "indicators": {"quote": [{"close": [100.0, None, 102.0]}]}}]}}
    assert yahoo_rows(chart, now=1766560000)[1] == [{"date": "2025-12-22", "close": 100.0}, {"date": "2025-12-24", "close": 102.0}]
    assert yahoo_rows(chart, now=1766540000)[1] == [{"date": "2025-12-22", "close": 100.0}]  # 24일 장중
    chart["chart"]["result"][0]["meta"]["currentTradingPeriod"]["regular"] = {"start": 1766620800, "end": 1766644200}
    assert len(yahoo_rows(chart, now=1766600000)[1]) == 2  # 다음 장이 아직 안 열림: 끝난 24일 종가는 둠


def test_한투_투자자_매매는_백만원을_원으로_바꾸고_오늘_값은_장_끝난_뒤만():
    from datetime import date
    from app.ingest.refresh_index import kis_rows
    out = [{"stck_bsop_date": "20261221", "frgn_ntby_tr_pbmn": "-1234", "orgn_ntby_tr_pbmn": "500", "prsn_ntby_tr_pbmn": ""},
           {"stck_bsop_date": "20261218", "frgn_ntby_tr_pbmn": "10", "orgn_ntby_tr_pbmn": "-20", "prsn_ntby_tr_pbmn": "10"}]
    _, obs = kis_rows(out, "KOSPI", date(2026, 12, 21), after_close=False)
    assert sorted(obs) == [("kis:KOSPI:foreigner_net", date(2026, 12, 18)), ("kis:KOSPI:individual_net", date(2026, 12, 18)),
                           ("kis:KOSPI:institution_net", date(2026, 12, 18))]
    _, obs = kis_rows(out, "KOSPI", date(2026, 12, 21), after_close=True)
    assert obs[("kis:KOSPI:foreigner_net", date(2026, 12, 21))][2] == -1_234_000_000
    assert ("kis:KOSPI:individual_net", date(2026, 12, 21)) not in obs  # 빈 값은 뺌
    import app.report.snapshot as snapshot
    assert snapshot.FALLBACK["toss:KOSPI:foreigner_net"] == ("kis:KOSPI:foreigner_net",)
