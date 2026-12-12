"""예측팀 모델이 들어올 자리. 약속한 모양: predict(as_of, index) -> dict."""
from datetime import date

from app.report.snapshot import INDICES, latest_values


def predict(as_of: date, index: str = "KOSPI") -> dict:
    """as_of까지의 데이터만 써서 다음 거래일 방향을 예측합니다.

    shortcut: '직전 하루 방향이 이어진다'는 단순 기준선(baseline), 예측팀 모델이 나오면 이 함수 안만 바꾸기.
    """
    vals = latest_values([INDICES[index]], as_of, 2)[INDICES[index]]
    direction = None if len(vals) < 2 else ("up" if vals[0][1] >= vals[1][1] else "down")
    return {"index": index, "horizon": "1d", "direction": direction, "value": None,
            "confidence": None, "model": "baseline-persistence"}
