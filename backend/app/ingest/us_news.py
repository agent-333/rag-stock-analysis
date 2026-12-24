"""정헌 님이 Tavily 로 모은 미국 시황 기사(금리·물가·고용·관세·반도체·환율 등 10개 주제)를 뉴스로 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.us_news [results.jsonl ...]
드라이브의 '4팀_미국데이터*.zip' 들을 풀지 않고 바로 읽습니다. 이미 넣은 기사는 건너뜁니다.
종목별 뉴스(Finnhub, 130만 건 이상)와 실적 발표 원문(SEC)은 지수 시황과 거리가 멀고 커서 넣지 않습니다.
"""
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timedelta
from typing import Iterator

from app.config import DATA_DIR, DATABASE_URL, require
from app.ingest.news import KST, _clean, insert

MIN_SCORE = 0.3  # Tavily 관련도. 이보다 낮으면 주제와 무관한 기사가 많음
SOCIAL = ("facebook.com", "youtube.com", "reddit.com", "x.com", "instagram.com", "tiktok.com")
MAX_CHARS = 800  # 기사 1건 = 조각 1개 (한경 리포트 조각과 비슷한 길이)


def parse_row(r: dict) -> dict | None:
    """Tavily 결과 1줄 → 뉴스 1건. 날짜만 있는 기사는 미국의 그날이 끝난 때(다음 날 14시 KST)에 나온 것으로 봅니다."""
    site = r["url"].split("/")[2].removeprefix("www.")
    if not r["published_at"] or r["score"] < MIN_SCORE or site.endswith(SOCIAL):
        return None
    ts = datetime.fromisoformat(r["published_at"])
    if ts.strftime("%H%M%S") == "000000":
        ts += timedelta(hours=29)  # 미국 동부 자정(겨울 시간) = 다음 날 05:00 UTC
    return {"doc_id": f"news:tavily:{hashlib.sha1(r['url'].encode()).hexdigest()[:12]}", "press": site,
            "title": _clean(r["title"]), "summary": _clean(r["content"])[:MAX_CHARS], "url": r["url"],
            "published_ts": ts.astimezone(KST).isoformat()}


def read_zips() -> Iterator[dict]:
    """드라이브의 미국 데이터 압축 파일들에서 Tavily 결과만 읽습니다."""
    for path in sorted(DATA_DIR.glob("4*.zip")):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if "/tavily/" in name and name.endswith("/results.jsonl"):
                    yield from (json.loads(line) for line in z.open(name) if line.strip())


def main() -> None:
    require("DATABASE_URL", DATABASE_URL)
    require("DATA_DIR", DATA_DIR)
    # 파일을 주면 그 파일(수집 스크립트가 새로 만든 results.jsonl), 없으면 드라이브 zip
    raw = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()] or list(read_zips())
    rows = {x["doc_id"]: x for r in raw if (x := parse_row(r))}
    print(f"미국 기사 {len(raw)}건 중 쓸 것 {len(rows)}건, 새로 저장 {len(insert(list(rows.values())))}건")


if __name__ == "__main__":
    main()
