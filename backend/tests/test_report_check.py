from app.report.graph import check_report, pick_docs, route_after_check

SNAP = {
    "indices": [{"name": "KOSPI", "close": 2510.32, "change": -45.9, "change_pct": -1.8}],
    "flows": [{"who": "외국인", "net_eok": -21000, "net_5d_eok": -35400}],
}


def _draft(line: str, sources: list[str]) -> dict:
    return {"money_flow_one_line": line, "drivers": [{"title": "t", "explanation": "e", "sources": sources}],
            "sectors": [], "risks": []}


def test_통과():
    assert check_report(_draft("외국인 2.1조 원 순매도, KOSPI 1.8% 하락", ["a"]), SNAP, {"a": ""}) == []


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
    d["drivers"][0]["explanation"] = "HBM 매출이 35% 늘었다"
    assert check_report(d, SNAP, {"a": "HBM 매출 35% 증가"}) == []
    assert any("35%" in e for e in check_report(d, SNAP, {"a": "HBM 매출 증가"}))


def test_리스크_숫자와_단정_표현을_잡음():
    d = _draft("하락", ["a"])
    d["risks"] = ["원/달러가 1,600원까지 오른다", "반도체는 무조건 반등한다"]
    errs = check_report(d, SNAP, {"a": ""})
    assert any("1,600원" in e for e in errs) and any("무조건" in e for e in errs)


def test_문서별로_묶고_조각_2개까지():
    hits = [{"doc_id": "a", "title": "", "broker": "", "published_at": "", "score": s, "content": c}
            for s, c in [(0.9, "1"), (0.8, "2"), (0.7, "3")]]
    hits.append({"doc_id": "b", "title": "", "broker": "", "published_at": "", "score": 0.85, "content": "x"})
    docs = pick_docs(hits)
    assert [d["doc_id"] for d in docs] == ["a", "b"] and docs[0]["chunks"] == ["1", "2"]


def test_최근_리포트가_조금_덜_맞아도_앞선다():
    from datetime import date
    hits = [{"doc_id": "old", "title": "", "broker": "", "published_at": date(2026, 11, 1), "score": 0.030, "content": "o"},
            {"doc_id": "new", "title": "", "broker": "", "published_at": date(2026, 12, 9), "score": 0.020, "content": "n"}]
    assert [d["doc_id"] for d in pick_docs(hits, date(2026, 12, 11))] == ["new", "old"]


def test_다시쓰기는_최대_2번():
    assert route_after_check({"errors": ["x"], "attempts": 2}) == "draft"
    assert route_after_check({"errors": ["x"], "attempts": 3}) == "finalize"
    assert route_after_check({"errors": [], "attempts": 1}) == "finalize"
