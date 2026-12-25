"""한 번에 실행하는 흐름: 언제 수집하고, 언제 새로 쓰고, 언제 저장하는지."""
from datetime import date, datetime

import pytest

from app import daily

TODAY, PAST = date(2026, 12, 23), date(2026, 12, 1)


@pytest.fixture
def flow(monkeypatch, tmp_path):
    """바깥 단계(수집·DB·Claude)를 가짜로 바꾸고, 불린 순서를 적는 목록을 돌려줍니다."""
    calls = []

    def setup(hour=8, stored=None, passed=True, failed=()):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 12, 23, hour, tzinfo=tz)
        body = {"base_date": "2026-11-30", "prediction": {"horizons": []}, "check": {"passed": passed, "errors": [], "writer": "AI"}}
        monkeypatch.setattr(daily, "datetime", Clock)
        monkeypatch.setattr(daily, "collect", lambda: calls.append("수집") or list(failed))
        monkeypatch.setattr(daily, "check_date", lambda d: calls.append("날짜"))
        monkeypatch.setattr(daily, "load_report", lambda d: stored and body)
        monkeypatch.setattr(daily, "generate_report", lambda d: calls.append("작성") or body)
        monkeypatch.setattr(daily, "save_report", lambda d, b: calls.append("DB"))
        monkeypatch.setattr(daily, "build_charts", lambda d: {})
        monkeypatch.setattr(daily, "render", lambda b, c: "<html>")
        return calls, tmp_path / "새 폴더" / "r.html"
    return setup


def test_오늘은_수집부터_하고_저장함(flow, capsys):
    calls, out = flow()
    daily.run(TODAY, out)
    assert calls == ["수집", "날짜", "작성", "DB"] and out.read_text() == "<html>"
    assert "base_date 2026-11-30" in capsys.readouterr().out  # 예측이 비면 알려 줌


def test_지난_날짜는_수집하지_않고_저장된_것을_씀(flow):
    calls, out = flow(stored=True)
    daily.run(PAST, out)
    assert calls == ["날짜"] and out.exists()
    daily.run(PAST, out, new=True)
    assert calls == ["날짜", "날짜", "작성", "DB"]


@pytest.mark.parametrize("case", [{"hour": 7}, {"failed": ["뉴스"]}, {"passed": False}])
def test_자료가_덜_들어왔거나_검사에_떨어지면_DB에_저장하지_않음(flow, case):
    calls, out = flow(**case)
    daily.run(TODAY, out)
    assert "DB" not in calls and out.exists()


def test_다음_날짜는_수집하고_만들지만_저장하지_않음(flow):
    calls, out = flow(hour=20)
    daily.run(date(2026, 12, 24), out)
    assert calls == ["수집", "날짜", "작성"] and out.exists()


def test_수집이_하나_실패해도_나머지는_계속함(monkeypatch):
    ran = []
    monkeypatch.setattr(daily.subprocess, "run", lambda cmd, cwd: ran.append(cmd[-1]) or type("R", (), {"returncode": len(ran) == 1})())
    assert daily.collect() == ["뉴스"] and ran == list(daily.COLLECT.values())
