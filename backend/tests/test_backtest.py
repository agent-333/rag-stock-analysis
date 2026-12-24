"""백테스트 적중 계산을 가짜 종가로 확인합니다."""
from datetime import date

from app.report.backtest import score_predictions


def test_다음날_방향과_비교():
    closes = [(date(2026, 7, i), c) for i, c in [(1, 100), (2, 101), (3, 99), (6, 99)]]
    preds = {date(2026, 7, 1): "up", date(2026, 7, 2): "up", date(2026, 7, 3): None}
    # 7/1→7/2 상승(맞음), 7/2→7/3 하락(틀림), 7/3 은 예측 없음 → 제외
    assert score_predictions(closes, preds.get) == {"n": 2, "hits": 1, "always_up_hits": 1}
