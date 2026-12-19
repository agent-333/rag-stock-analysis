"""그래프 값 계산과 HTML 만들기를 확인합니다 (DB 없이)."""
from datetime import date

from app.report.charts import change_points
from app.report.render import chart_svg, spread, ticks

D = [date(2026, 9, i) for i in (1, 2, 3, 4)]


def test_변화는_시작일을_0으로_계산():
    vals = list(zip(D, (100.0, 200.0, 210.0, 190.0)))
    assert change_points(vals, D[1], "pct") == [(D[1], 0.0), (D[2], 5.0), (D[3], -5.0)]
    assert change_points([(D[0], 3.5), (D[2], 3.62)], D[1], "bp") == [(D[1], 0.0), (D[2], 12.0)]  # 시작일 휴장 → 앞 값 기준
    assert change_points([(D[2], 1.0)], D[1], "pct") == []  # 기준 값이 없으면 그리지 않음


def test_누적_순매수는_시작일_다음날부터_더함():
    vals = [(D[0], 9e12), (D[1], 1e12), (D[2], -3e12)]
    assert change_points(vals, D[0], "sum") == [(D[0], 0.0), (D[1], 1.0), (D[2], -2.0)]


def test_그래프는_이름을_안전하게_쓰고_이름표가_안_겹침():
    html = chart_svg("<제목>", "pct", [{"name": "S&P<500>", "points": [(D[0], 0.0), (D[1], 1.5)]}])
    assert "S&amp;P&lt;500&gt;" in html and "<제목>" not in html and "+1.5%" in html
    ys = sorted(spread([100, 101, 102]))
    assert all(b - a >= 15 for a, b in zip(ys, ys[1:]))
    assert 0 in ticks(-4, 9) and len(ticks(6000, 8600)) <= 6
