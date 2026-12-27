"""Claude·DB를 부르지 않도록 가짜 함수로 바꿔서 API 규칙만 시험합니다."""
from datetime import date, datetime

import pytest
from fastapi.testclient import TestClient

import app.main as main

calls = []
saved: dict = {}


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    calls.clear()
    saved.clear()
    monkeypatch.setattr(main, "build_snapshot", lambda d: {"korea": [] if d.year < 2017 else [{"name": "KOSPI"}]})
    # 12/11 은 아직 종가 자료가 안 들어온 날로 침
    monkeypatch.setattr(main, "has_close", lambda d: d.year >= 2017 and d != date(2026, 12, 11))
    monkeypatch.setattr(main, "generate_report",
                        lambda d: calls.append(d) or {"as_of": d.isoformat(), "check": {"passed": d.day != 9}})
    monkeypatch.setattr(main, "load_report", saved.get)
    monkeypatch.setattr(main, "build_charts", lambda d: {"base_date": d, "charts": []})
    monkeypatch.setattr(main, "save_report", saved.__setitem__)
    monkeypatch.setattr(main, "extras", lambda d: {"prediction_us": None, "scores": None})


client = TestClient(main.app)


def test_리포트와_저장():
    assert client.get("/report", params={"as_of": "2026-12-08"}).json()["as_of"] == "2026-12-08"
    client.get("/report", params={"as_of": "2026-12-08"})
    assert len(calls) == 1  # 두 번째는 저장된 것을 씀


def test_만들지_않기를_고르면_요금_없이_저장본이나_숫자만(monkeypatch):
    snap = {"base_date": "2026-12-07", "korea": [{"name": "KOSPI"}], "flows": [], "macro": [], "overnight": [], "filings": None}
    monkeypatch.setattr(main, "build_snapshot", lambda d: snap)
    monkeypatch.setattr(main, "predict", lambda base, index: {"base_date": base.isoformat()})
    monkeypatch.setattr(main, "track_record", lambda base: None)
    ask = lambda: client.get("/report", params={"as_of": "2026-12-08", "make": "false"}).json()
    body = ask()
    assert body["format"] == "numbers" and body["korea"] and "one_line" not in body
    assert body["prediction"] == {"base_date": "2026-12-07"}  # 예측도 어제(기준일) 것
    assert not calls and not saved
    saved[date(2026, 12, 8)] = {"one_line": "저장된 리포트"}
    assert ask() == {"one_line": "저장된 리포트", "prediction_us": None, "scores": None} and not calls  # 저장본에도 새 칸을 붙임


def test_검수_실패한_리포트는_저장하지_않음():
    client.get("/report", params={"as_of": "2026-12-09"})
    client.get("/report", params={"as_of": "2026-12-09"})
    assert len(calls) == 2 and not saved


def test_화면_주소에서_부를_수_있음():
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_미래_날짜는_거절():
    assert client.get("/report", params={"as_of": "2999-01-01"}).status_code == 400


@pytest.mark.parametrize("now, as_of, code", [
    ("2026-12-25 22:00", "2026-12-28", 200),  # 금요일(성탄절) 밤 → 월요일
    ("2026-12-27 10:00", "2026-12-28", 200),  # 주말에는 낮에도 됨
    ("2026-12-28 20:00", "2026-12-29", 200),
    ("2026-12-28 14:00", "2026-12-29", 400),  # 오늘 장이 아직 안 끝남
    ("2026-12-25 22:00", "2026-12-29", 400),  # 하루 더 뒤
    ("2026-12-28 20:00", "2026-12-30", 400),
])
def test_다음_평일은_미리_볼_수_있고_저장하지_않음(monkeypatch, now, as_of, code):
    monkeypatch.setattr(main, "_now", lambda: datetime.fromisoformat(now))
    monkeypatch.setattr(main, "build_snapshot", lambda d: {"korea": [{"name": "KOSPI"}], "base_date": "2026-12-24" if d.day == 28 else "2026-12-28"})
    assert client.get("/report", params={"as_of": as_of}).status_code == code
    assert bool(calls) == (code == 200) and not saved


def test_데이터_없는_날짜():
    assert client.get("/report", params={"as_of": "2010-01-04"}).status_code == 404


def test_주말은_거절():
    assert client.get("/report", params={"as_of": "2026-12-12"}).status_code == 400  # 토요일


def test_그날_종가가_아직_없는_지난_날짜는_만들지_않음():
    # 자료가 늦게 들어오면 '어제'를 더 앞 날짜로 잘못 잡은 리포트가 저장될 수 있음
    assert client.get("/report", params={"as_of": "2026-12-11"}).status_code == 404
    assert not calls


def test_오늘_리포트는_자료가_묵었으면_거절하고_저장하지_않음(monkeypatch):
    monkeypatch.setattr(main, "_today", lambda: date(2026, 12, 16))
    snap = lambda base: (lambda d: {"korea": [{"name": "KOSPI"}], "base_date": base})
    monkeypatch.setattr(main, "build_snapshot", snap("2026-12-09"))  # 시장 자료가 12/9에서 멈춤
    assert client.get("/report", params={"as_of": "2026-12-16"}).status_code == 503 and not calls
    monkeypatch.setattr(main, "build_snapshot", snap("2026-12-15"))
    assert client.get("/report", params={"as_of": "2026-12-16"}).json()["as_of"] == "2026-12-16"
    assert calls and not saved  # 오늘 리포트는 저장하지 않음
    monkeypatch.setattr(main, "build_snapshot", lambda d: {"korea": [], "base_date": None})
    assert client.get("/report", params={"as_of": "2026-12-16"}).status_code == 404


def test_날짜_형식_오류():
    assert client.get("/report", params={"as_of": "12월8일"}).status_code == 422


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_그래프_값은_리포트와_같은_날짜_규칙():
    assert client.get("/charts", params={"as_of": "2026-12-08"}).json() == {"base_date": "2026-12-08", "charts": []}
    assert client.get("/charts", params={"as_of": "2026-12-05"}).status_code == 400  # 토요일
    assert not calls  # 그래프는 리포트를 만들지 않음 (Claude 요금 없음)
