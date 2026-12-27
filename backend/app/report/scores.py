"""정헌 님 'AI 점수' 표(글·재무를 숫자로 바꾼 것)에서 리포트 날짜의 값만 읽습니다. Claude 를 쓰지 않습니다.

파일: DATA_DIR(공유 드라이브)/비정형_재무_피처_3년치 (2026.12.26)/ 안의 ZIP. 압축을 풀지 않고 읽습니다.
  - KOSPI 글 점수의 date = 리포트 날짜 T (그날 아침 9시 전까지 나온 글)
  - 미국 점수의 date = 미국 거래일. T 보다 앞선 마지막 미국 거래일 것만 씁니다 (그날 뉴욕 아침 9시 전까지 나온 글)
그 날짜의 줄이 없으면 None 입니다 (지금 자료는 2026-12-09 까지, KOSPI 재무는 12-01 까지).
"""
import csv
import io
import zipfile
from datetime import date
from functools import lru_cache

from app.config import DATA_DIR

FOLDER = "*(2026.12.26)"  # 한글 이름은 컴퓨터마다 저장 방식이 달라 영문·숫자 부분으로 찾음
FILES = {  # (시장, 종류) → (ZIP 이름, 안에 든 표)
    ("한국", "글"): ("KOSPI_*_v1.1_*.zip", "daily_kospi_head.csv"),
    ("미국", "글"): ("NASDAQ_*_v1.2_*.zip", "daily_nasdaq_head_3y_llm.csv"),
    ("한국", "재무"): ("*_live_v1.1_*.zip", "kospi/fin_head_kospi_daily.csv"),
    ("미국", "재무"): ("*_live_v1.1_*.zip", "nasdaq/fin_head_nasdaq_daily.csv"),
}
ROWS = (  # (종류, 열, 화면 이름, 뜻)
    ("글", "head_llm_dir_composite", "글의 분위기", "-1 나쁘게 봄 ~ +1 좋게 봄"),
    ("글", "head_llm_risk_outlook", "위험을 말하는 정도", "0 거의 없음 ~ 3 강함"),
    ("글", "head_llm_uncert_outlook", "불확실하다는 정도", "0 거의 없음 ~ 3 강함"),
    ("재무", "fin_llm_earnings", "기업 실적", "-1 나쁨 ~ +1 좋음"),
    ("재무", "fin_llm_quality", "이익의 질", "-1 나쁨 ~ +1 좋음"),
    ("재무", "fin_llm_forward", "앞으로의 기대", "-1 낮아짐 ~ +1 높아짐"),
    ("재무", "fin_llm_valuation", "주가 수준", "-1 비싼 편 ~ +1 싼 편"),
)


@lru_cache
def _table(pattern: str, name: str) -> dict[str, dict]:
    """ZIP 안의 표 하나를 {날짜: 줄} 로. 파일이 없으면 빈 표."""
    path = next(iter(sorted(DATA_DIR.glob(f"{FOLDER}/{pattern}"))), None)
    if path is None:
        return {}
    with zipfile.ZipFile(path) as z:
        return {r["date"]: r for r in csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))}


def daily_scores(report_date: date, us_date: date | None) -> list[dict] | None:
    """[{name, scale, 한국, 미국}]. us_date = 리포트 날짜 전에 끝난 마지막 미국 거래일. 값이 하나도 없으면 None."""
    day = {"한국": report_date, "미국": us_date}
    line = {k: _table(*f).get(str(day[k[0]]), {}) for k, f in FILES.items()}
    num = lambda market, kind, col: float(v) if (v := line[market, kind].get(col)) else None
    rows = [{"name": name, "scale": scale, "한국": num("한국", kind, col), "미국": num("미국", kind, col)} for kind, col, name, scale in ROWS]
    return rows if any(r["한국"] is not None or r["미국"] is not None for r in rows) else None
