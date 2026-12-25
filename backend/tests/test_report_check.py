from datetime import date

import pytest

from app.report.check import check_report, missing_dates
from app.report.graph import pick_docs, route_after_check

SNAP = {
    "base_date": "2026-11-27",
    "korea": [{"name": "KOSPI", "close": 2510.32, "change": -45.9, "change_pct": -1.8}],
    "flows": [{"who": "외국인", "net_eok": -21000, "net_5d_eok": -35400}],
    "overnight": [{"name": "필라델피아 반도체", "close": 5000.0, "change": 150.0, "change_pct": 3.1}],
}


def _draft(line: str, sources: list[str]) -> dict:
    return {"one_line": line, "yesterday": {"text": "외국인 순매도가 컸다", "sources": []},
            "us_impact": {"text": "간밤 반도체가 올랐다", "sources": []},
            "factors": [{"title": "t", "explanation": "e", "sources": sources}], "sectors": [], "risks": []}


def test_통과():
    assert check_report(_draft("외국인 2.1조 원 순매도, KOSPI 1.8% 하락, 간밤 반도체 3.1% 상승", ["a"]), SNAP, {"a": ""}) == []


def test_없는_출처와_지어낸_숫자를_잡음():
    errs = check_report(_draft("KOSPI 3.2% 하락", ["zz"]), SNAP, {"a": ""})
    assert any("zz" in e for e in errs) and any("3.2%" in e for e in errs)


def test_출처_없는_요인():
    assert check_report(_draft("하락", []), SNAP, {"a": ""})


def test_섹터도_출처_필수():
    d = _draft("하락", ["a"])
    d["sectors"] = [{"name": "반도체", "view": "약세", "sources": []}]
    assert any("섹터 '반도체'" in e for e in check_report(d, SNAP, {"a": ""}))


def test_요인_숫자는_출처_문서에_있으면_통과():
    d = _draft("하락", ["a"])
    d["factors"][0]["explanation"] = "HBM 매출이 35% 늘었다"
    assert check_report(d, SNAP, {"a": "HBM 매출 35% 증가"}) == []
    assert any("35%" in e for e in check_report(d, SNAP, {"a": "HBM 매출 증가"}))


def test_리스크_숫자와_단정_표현을_잡음():
    d = _draft("하락", ["a"])
    d["risks"] = ["원/달러가 1,600원까지 오른다", "반도체는 무조건 반등한다"]
    errs = check_report(d, SNAP, {"a": ""})
    assert any("1,600원" in e for e in errs) and any("무조건" in e for e in errs)


def test_해설_숫자도_검사():
    d = _draft("하락", ["a"])
    d["yesterday"]["text"] = "외국인 매도로 KOSPI가 5.5% 빠졌다"
    assert any("어제 장 해설의 '5.5%'" in e for e in check_report(d, SNAP, {"a": ""}))


def test_예측_숫자는_써도_되고_지어내면_잡음():
    pred = {"base_close": 2510.32, "daily_move_pct": 1.2, "p_high_pct": 30,
            "horizons": [{"h": 1, "q50": 2490.0, "q50_pct": -0.81, "range80": [2400.0, 2580.0], "range90": None}]}
    snap = {**SNAP, "prediction": pred}
    assert check_report(_draft("예측 중앙값은 어제보다 0.81% 낮고 하루 움직임은 ±1.2%", ["a"]), snap, {"a": ""}) == []
    assert check_report(_draft("예측 중앙값은 어제보다 2.5% 낮다", ["a"]), snap, {"a": ""})


def test_구간_이름은_그_구간이_있을_때만_통과():
    pred = {"horizons": [{"h": 1, "q50": 2490.0, "q50_pct": -0.81, "range80": [2400.0, 2580.0], "range90": None}]}
    snap = {**SNAP, "prediction": pred}
    assert check_report(_draft("80% 구간은 2,400~2,580", ["a"]), snap, {"a": ""}) == []
    assert any("90%" in e for e in check_report(_draft("90% 구간 안에서 움직일 수 있다", ["a"]), snap, {"a": ""}))
    pred["horizons"][0]["range90"] = [2380.0, 2600.0]
    assert check_report(_draft("90% 범위는 2,380~2,600", ["a"]), snap, {"a": ""}) == []
    assert check_report(_draft("80%·90% 신뢰구간은 2,400~2,580과 2,380~2,600", ["a"]), snap, {"a": ""}) == []
    assert any("2,999" in e for e in check_report(_draft("80% 구간은 2,400~2,999", ["a"]), snap, {"a": ""}))
    # 쉼표 목록 속 80%는 구간 이름으로 안 봄 (지어낸 '확률 80%'가 빠져나가지 않게)
    assert any("80%" in e for e in check_report(_draft("상승 확률 80%, 90% 범위는 2,380~2,600", ["a"]), snap, {"a": ""}))
    # 구간 이름이 아닌 90 은 여전히 검사
    assert any("90억" in e for e in check_report(_draft("외국인 90억원 순매수", ["a"]), snap, {"a": ""}))


def test_반올림_방식이_달라도_통과_물가_하락도_통과():
    snap = {**SNAP, "overnight": [{"name": "NASDAQ", "close": 100.0, "change": 1.25, "change_pct": 1.25}],
            "macro": [{"value": -0.3}]}
    assert check_report(_draft("나스닥 1.3% 상승, 물가 0.3% 하락", ["a"]), snap, {"a": ""}) == []
    assert any("0.25%p" in e for e in check_report(_draft("금리 0.25%p 상승", ["a"]), SNAP, {"a": ""}))


def test_조_억_섞어_쓴_금액():
    # 표: 외국인 -21,000억, 5일 합 -35,400억
    assert check_report(_draft("외국인 2조 1,000억원 순매도, 5일 합 3조 5,400억원", ["a"]), SNAP, {"a": ""}) == []
    assert any("3조 5,500억" in e for e in check_report(_draft("외국인 3조 5,500억원 순매도", ["a"]), SNAP, {"a": ""}))
    d = _draft("하락", ["a"])
    d["factors"][0]["explanation"] = "영업이익 1조 2,345억원"
    assert check_report(d, SNAP, {"a": "영업이익은 1조 2,345억원으로"}) == []
    assert check_report(d, SNAP, {"a": "영업이익 증가"})


def test_단위_없는_지수와_어림_수준():
    # 표: KOSPI 2,510.32
    assert check_report(_draft("KOSPI 2,510 마감, 2,500선 지지", ["a"]), SNAP, {"a": ""}) == []
    errs = check_report(_draft("KOSPI 2,777 마감, 3,000선 돌파 기대", ["a"]), SNAP, {"a": ""})
    assert any("'2,777'" in e for e in errs) and any("'3,000선'" in e for e in errs)
    # '○대'는 그 구간 안, '○선'은 ±2% 안, '대비'는 어림 표현이 아님
    assert check_report(_draft("KOSPI 2,000대 중반, 2,500대", ["a"]), SNAP, {"a": ""}) == []
    for wrong in ("2,600대", "2,600선", "2,600 대비 하락"):
        assert check_report(_draft(f"KOSPI {wrong}", ["a"]), SNAP, {"a": ""}), wrong
    snap = {**SNAP, "korea": SNAP["korea"] + [{"name": "원/달러", "close": 1432.5, "change": 3.5, "change_pct": 0.24}]}
    assert check_report(_draft("환율 1,400원대, 1,430원선", ["a"]), snap, {"a": ""}) == []
    assert check_report(_draft("환율 1,500원대", ["a"]), snap, {"a": ""})


def test_어제보다_앞선_문서는_날짜를_밝혀야_함():
    d = _draft("하락", ["a"])
    d["yesterday"] = {"text": "반도체 고점 논란으로 외국인이 팔았다", "sources": ["old"]}
    docs, dates = {"a": "", "old": ""}, {"old": date(2026, 11, 20)}
    assert any("2026-11-20" in e for e in check_report(d, SNAP, docs, dates))
    d["yesterday"]["text"] = "지난 11월 20일 리포트에 따르면 반도체 고점 논란이 있었다"
    assert check_report(d, SNAP, docs, dates) == []


def test_날짜는_숫자_경계로_찾고_어제_문서는_괜찮음():
    base, old = date(2026, 11, 27), {"x": date(2026, 11, 1)}
    assert missing_dates("지난 21일 리포트", ["x"], old, base) == [date(2026, 11, 1)]  # 1일 ≠ 21일
    assert missing_dates("11/1 리포트에 따르면", ["x"], old, base) == []
    assert missing_dates("11월 1일 리포트에 따르면", ["x"], old, base) == []
    assert missing_dates("11/01 리포트에 따르면", ["x"], old, base) == []
    assert missing_dates("최근 1일 동안", ["x"], old, base) == [date(2026, 11, 1)]  # 월 없는 '1일'은 날짜가 아님
    assert missing_dates("어제 리포트", ["x"], {"x": base}, base) == []


def test_문서별로_묶고_조각_2개까지():
    hits = [{"doc_id": "a", "title": "", "broker": "", "published_at": "", "score": s, "content": c}
            for s, c in [(0.9, "1"), (0.8, "2"), (0.7, "3")]]
    hits.append({"doc_id": "b", "title": "", "broker": "", "published_at": "", "score": 0.85, "content": "x"})
    docs = pick_docs(hits)
    assert [d["doc_id"] for d in docs] == ["a", "b"] and docs[0]["chunks"] == ["1", "2"]


def test_최근_리포트가_조금_덜_맞아도_앞선다():
    hits = [{"doc_id": "old", "title": "", "broker": "", "published_at": date(2026, 11, 1), "score": 0.030, "content": "o"},
            {"doc_id": "new", "title": "", "broker": "", "published_at": date(2026, 12, 9), "score": 0.020, "content": "n"}]
    assert [d["doc_id"] for d in pick_docs(hits, date(2026, 12, 11))] == ["new", "old"]


def test_다시쓰기는_최대_2번():
    assert route_after_check({"errors": ["x"], "attempts": 2}) == "draft"
    assert route_after_check({"errors": ["x"], "attempts": 3}) == "finalize"
    assert route_after_check({"errors": [], "attempts": 1}) == "finalize"


def test_쉬는_날이_끼면_어제_대신_지난_거래일이라고_쓰게_함():
    from app.report.graph import _system
    assert "지난 거래일(12/24)" in _system("2026-12-28", "2026-12-24")
    assert "지난 거래일" not in _system("2026-12-24", "2026-12-23")


@pytest.mark.parametrize("hour, early", [(23, True), (9, False)])
def test_아침_8시_전에_만든_리포트는_미리보기로_적음(monkeypatch, hour, early):
    from datetime import date, datetime
    from app.report import graph

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 27 if early else 28, hour, tzinfo=tz)
    monkeypatch.setattr(graph, "datetime", Clock)
    monkeypatch.setattr(graph, "add_evidence", lambda report, texts, record: report)
    monkeypatch.setattr(graph, "track_record", lambda base: None)
    note = {"text": "", "sources": []}
    snap = {"report_date": "2026-12-28", "base_date": "2026-12-24", "korea": [], "flows": [], "macro": [], "filings": None, "overnight": []}
    draft = {"one_line": "", "yesterday": note, "us_impact": note, "factors": [], "sectors": [], "risks": []}
    r = graph.finalize_node({"draft": draft, "snapshot": snap, "docs": [], "prediction": {}, "errors": [], "attempts": 1,
                             "writer": "AI", "report_date": date(2026, 12, 28)})["report"]
    assert r.get("preview") == ("2026-12-27 23:00" if early else None)
    assert ("2026-12-27 23:00까지" if early else "아침 8시까지") in r["cutoff"]["뉴스"]
