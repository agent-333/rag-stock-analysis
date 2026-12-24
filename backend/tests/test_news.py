"""뉴스 RSS 읽기와 뉴스 시간 범위를 확인합니다 (인터넷·DB 없이)."""
from datetime import date, datetime

import httpx
import pytest

import app.report.graph as graph
from app.ingest.news import Blocked, _get, parse_article, parse_feed, parse_finnhub
from app.rag.search import take_turns

ITEM = "<item><title><![CDATA[{t}]]></title><link>{l}</link><pubDate>{d}</pubDate><description><![CDATA[{s}]]></description></item>"


def feed(*items: dict) -> bytes:
    return ("<rss><channel>" + "".join(ITEM.format(**i) for i in items) + "</channel></rss>").encode()


def test_기사를_읽고_시각을_한국시각으로_맞춤():
    ok = {"t": "코스피 &amp; 반도체", "l": "https://a.kr/news/12?x=1", "d": "Fri, 18 Dec 2026 23:30:00 +0000", "s": "<b>외국인</b> 순매도"}
    rows = parse_feed(feed(ok, {**ok, "t": "[부고] 누구"}, {**ok, "d": "모름"}, {**ok, "l": "javascript:1"}), "매체", "a")
    assert rows == [{"doc_id": "news:a:12", "press": "매체", "title": "코스피 & 반도체", "summary": "외국인 순매도",
                     "url": "https://a.kr/news/12?x=1", "published_ts": "2026-12-19T08:30:00+09:00"}]
    assert len(parse_feed(feed({**ok, "d": "Sat, 19 Dec 2026 11:39:10 +09:00"}), "매일경제", "mk")) == 1  # 매경 시각 모양


def test_뉴스는_어제_장_시작부터_오늘_아침_8시까지만():
    since, until = graph.news_window(date(2026, 12, 18), date(2026, 12, 21))
    at = lambda s: datetime.fromisoformat(s + "+09:00")
    assert since <= at("2026-12-20T10:00") <= until  # 주말 뉴스 포함
    assert not since <= at("2026-12-21T08:01") <= until and not since <= at("2026-12-18T08:59") <= until


def test_검색_단계는_뉴스를_따로_찾아_붙임(monkeypatch):
    calls = {}
    hit = {"doc_id": "hankyung:1", "title": "리포트", "broker": "A증권", "published_at": date(2026, 12, 18), "content": "본문", "score": 1.0}
    monkeypatch.setattr(graph, "hybrid_search", lambda q, d, k, categories: calls.update(cats=categories) or [hit])
    monkeypatch.setattr(graph, "news_search", lambda qs, a, b, k: calls.update(until=b) or [
        {**hit, "doc_id": "news:yna:1", "broker": "연합뉴스", "published_at": date(2026, 12, 21)}])
    monkeypatch.setattr(graph, "evidence_docs", lambda *a: [])
    docs = graph.retrieve_node({"queries": ["반도체"], "report_date": date(2026, 12, 21), "snapshot": {"base_date": "2026-12-18"}})["docs"]
    assert [d["doc_id"] for d in docs] == ["hankyung:1", "news:yna:1"] and "뉴스" not in calls["cats"]
    assert calls["until"].hour == 8 and 'kind="뉴스"' in graph._docs_text(docs) and 'kind="증권사 리포트"' in graph._docs_text(docs)


def test_지난_기사는_소개_태그만_읽고_나중에_고친_시각을_씀():
    page = ('<meta property="og:title" content="美 고용 &#039;깜짝&#039;" /><meta property="article:section" content="미국">'
            '<meta property="og:description" content="美 고용 &#039;깜짝&#039;, 예상치&amp;hellip;3배" />'
            '<meta property="article:published_time" content="2026-09-04T22:38:08+09:00">본문')
    r = parse_article(page, "https://www.hankyung.com/article/123i", "2026-09-07T09:00:00+09:00")
    assert r["title"] == "美 고용 '깜짝'" and r["summary"] == "예상치…3배" and r["doc_id"] == "news:hankyung:123i"
    assert r["published_ts"] == "2026-09-07T09:00:00+09:00"  # 9/7 아침 8시 리포트에는 안 들어감
    assert parse_article("<html></html>", "https://www.hankyung.com/article/1", "2026-09-07T09:00:00+09:00") is None


def test_뉴스는_질문마다_돌아가며_뽑고_같은_제목은_한_번만():
    a = [{"title": "美 고용 '깜짝 증가'…금리"}, {"title": "美 고용 '깜짝 증가' 금리"}, {"title": "미 국채"}]
    b = [{"title": "코스피 1%대 강세"}]
    assert [r["title"] for r in take_turns([a, b], 3)] == ["美 고용 '깜짝 증가'…금리", "코스피 1%대 강세", "미 국채"]
    assert take_turns([], 3) == []


def test_서버_오류는_다시_받고_막히면_바로_멈춤():
    codes = iter([522, 200, 403])
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(next(codes))))
    assert _get(client, "https://a.kr/1", wait=0).status_code == 200
    with pytest.raises(Blocked):
        _get(client, "https://a.kr/2", wait=0)
    assert next(codes, None) is None  # 막힌 주소는 한 번만 요청


def test_미국_뉴스는_finnhub_시각을_한국시각으로_바꾸고_빈_제목은_뺌():
    rows = parse_finnhub([
        {"id": 7, "source": "Reuters", "headline": " Fed holds ", "summary": "s", "url": "https://x.com/a", "datetime": 1766275200},
        {"id": 8, "source": "CNBC", "headline": "", "summary": "", "url": "https://x.com/b", "datetime": 1766275200},
    ])
    assert [r["doc_id"] for r in rows] == ["news:finnhub:7"]
    assert rows[0]["title"] == "Fed holds" and rows[0]["published_ts"].endswith("+09:00")
