"""Claude·DB를 부르지 않도록 가짜 함수로 바꿔서 API 규칙만 시험합니다."""
import pytest
from fastapi.testclient import TestClient

import app.main as main

calls = []


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    calls.clear()
    main._cached_report.cache_clear()
    monkeypatch.setattr(main, "build_snapshot", lambda d: {"indices": [] if d.year < 2017 else [{"name": "KOSPI"}]})
    monkeypatch.setattr(main, "generate_report", lambda d: calls.append(d) or {"as_of": d.isoformat()})


client = TestClient(main.app)


def test_리포트와_캐시():
    assert client.get("/report", params={"as_of": "2026-12-08"}).json() == {"as_of": "2026-12-08"}
    client.get("/report", params={"as_of": "2026-12-08"})
    assert len(calls) == 1  # 두 번째는 다시 만들지 않음


def test_미래_날짜는_거절():
    assert client.get("/report", params={"as_of": "2999-01-01"}).status_code == 400


def test_데이터_없는_날짜():
    assert client.get("/report", params={"as_of": "2010-01-04"}).status_code == 404


def test_날짜_형식_오류():
    assert client.get("/report", params={"as_of": "12월8일"}).status_code == 422


def test_health():
    assert client.get("/health").json() == {"status": "ok"}
