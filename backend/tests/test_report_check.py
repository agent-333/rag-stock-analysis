from app.report.graph import check_report, pick_docs, route_after_check

SNAP = {
    "indices": [{"name": "KOSPI", "close": 2510.32, "change": -45.9, "change_pct": -1.8}],
    "flows": [{"who": "외국인", "net_eok": -21000, "net_5d_eok": -35400}],
}


def _draft(line: str, sources: list[str]) -> dict:
    return {"money_flow_one_line": line, "drivers": [{"title": "t", "explanation": "e", "sources": sources}],
            "sectors": [], "risks": []}


def test_통과():
    assert check_report(_draft("외국인 2.1조 원 순매도, KOSPI 1.8% 하락", ["a"]), SNAP, {"a"}) == []


def test_없는_출처와_지어낸_숫자를_잡음():
    errs = check_report(_draft("KOSPI 3.2% 하락", ["zz"]), SNAP, {"a"})
    assert any("zz" in e for e in errs) and any("3.2%" in e for e in errs)


def test_출처_없는_요인():
    assert check_report(_draft("하락", []), SNAP, {"a"})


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
