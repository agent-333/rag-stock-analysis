"""오늘 볼 업종 3개를 코드가 고릅니다 (AI 안 씀).

점수(100점) = 움직임 50 (어제 코스피와 다르게 움직인 폭이 그 업종의 평소 폭보다 얼마나 큰가)
            + 언급 50 (어제 나온 증권사 리포트 제목 + 오늘 아침 8시까지의 뉴스에 얼마나 많이 나왔나)
시험: cd backend && .venv/bin/python -m app.report.sectors 2026-09-07
"""
import re
import sys
from datetime import date, datetime
from statistics import pstdev

import psycopg

from app.config import DATABASE_URL, require
from app.report.snapshot import latest_values

TOP = 3
USUAL_DAYS = 60  # '평소 폭'을 재는 거래일 수
FULL_TALK = 5     # 언급 만점에 필요한 최소 글 수 (1건뿐인 날 그 업종이 만점을 받지 않게)
MARKET = "krx:KOSPI:코스피:close"
# 화면 이름: (한국거래소 업종 지수, 글에서 찾을 말). 종이·섬유처럼 아주 작은 업종과, 여러 업종을 합친 '제조'는 뺌
SECTORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "전기전자(반도체·2차전지)": ("전기전자", ("반도체", "삼성전자", "하이닉스", "HBM", "2차전지", "이차전지", "배터리", "전력기기", "디스플레이")),
    "운송장비(자동차·조선·방산)": ("운송장비·부품", ("자동차", "현대차", "기아", "조선", "방산")),
    "기계·장비(원전·로봇)": ("기계·장비", ("기계", "원전", "두산에너빌리티", "로봇")),
    "금융(은행·지주)": ("금융", ("은행", "금융지주")),
    "보험": ("보험", ("보험", "손보", "생보")),
    "증권": ("증권", ("증권주", "증권업", "증권사 실적")),
    "제약·바이오": ("제약", ("제약", "바이오", "신약")),
    "화학·정유": ("화학", ("화학", "정유", "화장품")),
    "금속(철강)": ("금속", ("철강", "비철", "포스코", "POSCO", "고려아연")),
    "건설": ("건설", ("건설", "주택", "분양")),
    "유통": ("유통", ("유통", "백화점", "편의점", "면세")),
    "음식료": ("음식료·담배", ("음식료", "식품", "라면", "담배")),
    "통신": ("통신", ("통신주", "통신사", "통신업", "SK텔레콤", "SKT", "LG유플러스")),
    "전기·가스": ("전기·가스", ("한국전력", "한전", "가스공사", "전기요금")),
    "운송(항공·해운)": ("운송·창고", ("항공", "해운", "물류", "HMM")),
    "IT 서비스(인터넷·게임)": ("IT 서비스", ("네이버", "NAVER", "카카오", "게임", "인터넷", "플랫폼")),
}
_key = lambda index: f"krx:KOSPI:{index}:close"


def _returns(vals: list[tuple[date, float]]) -> dict[date, float]:
    """날짜별 등락률(%) (vals 는 최신순)."""
    return {d: (v / prev - 1) * 100 for (d, v), (_, prev) in zip(vals, vals[1:])}


def count_mentions(texts: list[str]) -> dict[str, int]:
    """업종마다 그 업종을 말한 글의 수 (글 하나는 한 번만 셈)."""
    return {name: sum(any(w in t for w in words) for t in texts) for name, (_, words) in SECTORS.items()}


def rank(vals: dict[str, list[tuple[date, float]]], mentions: dict[str, int], base: date, top: int = TOP) -> list[dict]:
    """점수가 높은 업종 top 개. 어제(base) 업종 지수가 없으면 그 업종은 뺍니다."""
    market = _returns(vals.get(MARKET, []))
    most = max(mentions.values(), default=0)
    rows = []
    for name, (index, _) in SECTORS.items():
        own = _returns(vals.get(_key(index), []))
        gap = {d: r - market[d] for d, r in own.items() if d in market}
        past = [g for d, g in gap.items() if d < base]
        if base not in gap or len(past) < 20 or not (usual := pstdev(past)):
            continue
        move = min(abs(gap[base]) / usual, 3) / 3 * 50
        talk = mentions[name] / max(most, FULL_TALK) * 50
        rows.append({"name": name, "index": index, "date": base.isoformat(), "change_pct": round(own[base], 2),
                     "excess_pct": round(gap[base], 2), "mentions": mentions[name], "score": round(move + talk)})
    return sorted(rows, key=lambda r: (-r["score"], -abs(r["excess_pct"])))[:top]


def pick_sectors(base: date, since: datetime, until: datetime) -> list[dict]:
    """어제(base) 업종 지수 + 어제 리포트 제목 + since~until 뉴스로 오늘 볼 업종을 고릅니다."""
    vals = latest_values([MARKET, *(_key(i) for i, _ in SECTORS.values())], base, USUAL_DAYS + 2)
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            """select title, title from documents d where source <> 'news' and published_at = %s
                 and (select count(distinct published_at) from documents o
                      where o.source <> 'news' and o.title = d.title and o.published_at <= d.published_at) < 3
               union all
               select d.title, c.content from documents d join chunks c using (doc_id)
               where d.source = 'news' and (d.meta->>'published_ts')::timestamptz between %s and %s""",
            (base, since, until)).fetchall()
    # 위: 매일 같은 제목으로 나오는 리포트('[인터넷/게임] Daily')는 그날 소식이 아니라서 뺌
    unique = {re.sub(r"\W", "", title): text for title, text in rows}  # 지면·온라인에 두 번 나온 기사는 하나로
    return rank(vals, count_mentions(list(unique.values())), base)


def sector_queries(rows: list[dict]) -> list[str]:
    """고른 업종의 이유를 찾을 검색어."""
    return [" ".join(SECTORS[r["name"]][1][:3]) + " 업종 전망" for r in rows]


def fact_sentence(r: dict, day: str = "어제") -> str:
    """업종 첫 문장 (숫자는 코드가 넣음). day: 쉬는 날이 끼면 '지난 거래일'."""
    c, x = r["change_pct"], r["excess_pct"]
    move = "그대로였고" if c == 0 else f"{abs(c):.2f}% {'올랐고' if c > 0 else '내렸고'}"
    gap = "같았다" if x == 0 else f"{abs(x):.2f}%p {'높았다' if x > 0 else '낮았다'}"
    return f"{day} {r['name']} 업종 지수는 {move}, 등락률이 코스피{'와' if x == 0 else '보다'} {gap}."


if __name__ == "__main__":
    from app.report.graph import news_window
    from app.report.snapshot import prev_trading_day

    day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    d = prev_trading_day(day)
    for x in pick_sectors(d, *news_window(d, day)):
        print(x["score"], fact_sentence(x), f"언급 {x['mentions']}건")
