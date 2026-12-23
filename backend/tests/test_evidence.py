from datetime import date

import anthropic
import httpx
from app.report import graph
from app.report.check import banned_phrases
from app.report.evidence import add_evidence, choose_frame, code_draft
from app.report.predict import track_record

PRED = {"index": "KOSPI", "model": "m", "base_date": "2026-11-27", "base_close": 2510.32, "summary": "오늘(11/30) KOSPI 예측 중앙값 2,490.",
        "daily_move_pct": 1.2, "p_high_pct": 80,
        "horizons": [{"h": 1, "target_date": "2026-11-30", "q50": 2490.0, "q50_pct": -0.81, "range80": None, "range90": [2400.0, 2580.0]}]}
TABLE = {
    "korea": [{"name": "KOSPI", "date": "2026-11-27", "close": 2510.32, "change": -45.9, "change_pct": -1.8}],
    "flows": [{"who": "외국인", "market": "KOSPI", "date": "2026-11-27", "net_eok": -21000, "net_5d_eok": -35400}],
    "overnight": [{"name": "필라델피아 반도체", "date": "2026-11-27", "close": 5000.0, "change": 150.0, "change_pct": 3.1}],
    "macro": [], "filings": {"counts": {}}, "prediction": PRED}
RECORD = {"n": 100, "in90_pct": 90.0, "hit_pct": 60.0, "up_pct": 60.0}


def _body(**over) -> dict:
    return {**TABLE, "as_of": "2026-11-30", "base_date": "2026-11-27", "one_line": "KOSPI는 2,400~2,580 범위에서 움직일 수 있다.",
            "yesterday": {"text": "KOSPI는 1.8% 내렸다. 외국인은 21,000억원 순매도했다.", "sources": []},
            "us_impact": {"text": "간밤 필라델피아 반도체 지수가 3.1% 올랐다.", "sources": []},
            "factors": [{"title": "HBM", "explanation": "가나증권은 HBM 매출이 35% 늘었다고 봤다.", "sources": ["a"]}],
            "sectors": [], "risks": ["외국인 순매도가 이어질 수 있다."],
            "sources": [{"doc_id": "a", "title": "반도체", "broker": "가나증권", "published_at": "2026-11-26"}],
            "check": {"passed": True, "errors": [], "attempts": 1}, **over}


def _names(body: dict, ids: list[str]) -> list[str]:
    return [r["name"] for r in body["evidence"]["ledger"] if r["id"] in ids]


def test_문장마다_맞는_근거_번호():
    out = add_evidence(_body(), {"a": "HBM 매출 35% 증가"}, RECORD)
    first, second = out["evidence"]["sections"]["yesterday"]
    assert _names(out, first["evidence"]) == ["KOSPI"] and _names(out, second["evidence"]) == ["KOSPI 외국인 순매수"]
    assert _names(out, out["evidence"]["sections"]["factors"][0]["sentences"][0]["evidence"]) == ["가나증권 「반도체」"]
    assert out["check"]["passed"] and not out["evidence"]["replaced"]


def test_우연히_같은_숫자에는_번호를_안_붙임():
    body = _body(factors=[{"title": "게임", "explanation": "나다게임즈가 3%대 올랐다.", "sources": ["a"]}])
    out = add_evidence(body, {"a": "나다게임즈 3.5% 상승"}, RECORD)  # 필라델피아 반도체 3.1%와 우연히 겹침
    assert _names(out, out["evidence"]["sections"]["factors"][0]["sentences"][0]["evidence"]) == ["가나증권 「반도체」"]


def test_걸린_문장만_빠지고_나머지는_남음():
    body = _body(yesterday={"text": "KOSPI는 1.8% 내렸다. 외국인은 99,999억원 순매도했다.", "sources": []})
    out = add_evidence(body, {"a": "35%"}, RECORD)
    assert out["yesterday"]["text"] == "KOSPI는 1.8% 내렸다." and "99,999억" in out["evidence"]["replaced"][0]["why"]


def test_모두_걸리면_코드_문장으로_바뀌고_점검을_통과():
    body = _body(one_line="KOSPI는 반드시 오른다.", risks=["내일 세상이 바뀐다."], yesterday={"text": "KOSPI가 9.9% 올랐다.", "sources": []},
                 factors=[{"title": "x", "explanation": "매출이 77% 늘었다.", "sources": ["a"]}])
    out = add_evidence(body, {"a": ""}, RECORD)
    assert "2,400~2,580" in out["one_line"] and "1.80% 내렸다" in out["yesterday"]["text"] and out["factors"] and out["risks"]
    assert out["check"]["passed"], out["evidence"]["checks"]


def test_마감선_뒤_문서는_점검_실패():
    late = [{"doc_id": "a", "title": "반도체", "broker": "가나증권", "published_at": "2026-11-30"}]
    assert not add_evidence(_body(sources=late), {"a": "35%"}, RECORD)["check"]["passed"]


def test_날짜를_안_밝힌_옛날_문서는_해설을_통째로_바꿈():
    out = add_evidence(_body(yesterday={"text": "반도체 고점 논란이 있었다.", "sources": ["a"]}), {"a": "35%"}, RECORD)
    assert "고점 논란" not in out["yesterday"]["text"] and "1.80% 내렸다" in out["yesterday"]["text"]


def test_틀은_변동성_확률로_고름():
    assert choose_frame({"p_high_pct": 70}, RECORD)["order"][0] == "forecast"
    assert choose_frame({"p_high_pct": 69}, RECORD)["order"][0] == "yesterday"
    assert choose_frame({}, None)["id"] == "flow_first"
    assert choose_frame({}, RECORD)["weak_direction"] and not choose_frame({}, {**RECORD, "hit_pct": 63.1})["weak_direction"]


def test_금지_표현():
    for bad in ("반드시 오른다", "매수 추천", "KOSPI는 상승할 것이다."):
        assert banned_phrases(bad), bad
    for ok in ("고변동성 국면 확률 100%", "가나증권은 반등할 것으로 예상했다.", "오를 수 있다"):
        assert not banned_phrases(ok), ok


def test_지난_성적은_그날까지_나온_결과만(tmp_path, monkeypatch):
    f = tmp_path / "k.csv"
    f.write_text("base_date,h,target_date,q05,q50,q95\n2026-01-01,1,2026-01-02,90,101,110\n"
                 "2026-01-02,1,2026-01-03,90,101,103\n2026-01-03,1,2026-01-04,1,1,1\n")
    closes = [(date(2026, 1, 3), 99.0), (date(2026, 1, 2), 105.0), (date(2026, 1, 1), 100.0)]
    monkeypatch.setattr("app.report.predict.latest_values", lambda keys, d, n: {keys[0]: closes})
    assert track_record(date(2026, 1, 3), path=f) == {"n": 2, "in90_pct": 100.0, "hit_pct": 100.0, "up_pct": 50.0}


def test_AI를_못_쓰는_날에도_리포트가_나옴(monkeypatch):
    def down(*a, **k):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    snap = {k: v for k, v in TABLE.items() if k != "prediction"} | {"report_date": "2026-11-30", "base_date": "2026-11-27"}
    monkeypatch.setattr(graph, "_ask", down)
    monkeypatch.setattr(graph, "build_snapshot", lambda d: snap)
    monkeypatch.setattr(graph, "predict", lambda *a: PRED)
    monkeypatch.setattr(graph, "track_record", lambda *a: RECORD)
    monkeypatch.setattr(graph, "pick_sectors", lambda *a: [])
    monkeypatch.setattr(graph, "evidence_docs", lambda *a: [])
    out = graph.generate_report(date(2026, 11, 30))
    assert out["check"]["writer"] == "코드" and out["check"]["passed"] and not out["check"]["errors"], out["evidence"]["checks"]
    assert code_draft(TABLE)["one_line"] == out["one_line"]
