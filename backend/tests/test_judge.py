from app.ingest.doc_evidence import group_quotes
from app.report.graph import add_quotes
from app.report.judge import CRITERIA, settle


def _all(v: str) -> dict:
    return {k: v for k in (*CRITERIA, "overall")}


def test_순서를_바꿔도_이겨야_승리():
    assert settle(_all("1"), _all("2"))["overall"] == "우리"
    assert settle(_all("2"), _all("1"))["overall"] == "상대"
    assert settle(_all("1"), _all("1"))["overall"] == "비김"  # 늘 앞의 글을 고른 것
    assert settle(_all("같음"), _all("2"))["overall"] == "비김"


def test_원문과_맞는_문장_인용만_붙임():
    row = {"doc_id": "1", "element": "llm_risk", "mentioned": 1, "evidence_checked": 1, "evidence": "경계감", "value": 1}
    rows = [row, {**row, "evidence_checked": 0}, {**row, "element": "tbl_deposit"}, {**row, "url": "https://a.com/x"}]
    got = group_quotes(rows)
    assert got["hankyung:1"] == [{"label": "위험", "score": 1, "quote": "경계감"}]
    assert len(got) == 2 and any(k.startswith("news:tavily:") for k in got)


def test_검색된_문서에는_덧붙이고_없던_문서는_더함():
    base = {"title": "t", "broker": "b", "published_at": None}
    e = {**base, "source": "news", "quotes": [{"label": "위험", "score": 1, "quote": "q"}]}
    out = add_quotes([{**base, "doc_id": "a", "chunks": ["본문"]}], [{**e, "doc_id": "a"}, {**e, "doc_id": "n"}])
    assert len(out[0]["chunks"]) == 2 and out[1]["doc_id"] == "n" and out[1]["kind"] == "뉴스"
