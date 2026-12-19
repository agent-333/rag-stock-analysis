"""언론사가 공개하는 RSS 에서 증시·경제 뉴스(제목·요약·링크·시각)를 받아 documents / chunks 에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.news
RSS 는 최근 하루 이틀 치만 주므로 매일(개장 전 8시 앞) 돌려야 빠지지 않습니다. 이미 넣은 기사는 건너뜁니다.
기사 본문은 저작권 때문에 긁지 않습니다. 받은 원본은 DATA_DIR/뉴스/날짜.jsonl 에도 남깁니다 (팀 공유용).
"""
import html
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import httpx
import psycopg

from app.config import DATA_DIR, DATABASE_URL, require
from app.rag.embed import embed
from app.rag.text import search_tokens

KST = timezone(timedelta(hours=9))
FEEDS = [  # (언론사, 짧은 이름, 주소)
    ("한국경제", "hankyung", "https://www.hankyung.com/feed/finance"),
    ("한국경제", "hankyung", "https://www.hankyung.com/feed/international"),
    ("매일경제", "mk", "https://www.mk.co.kr/rss/50200011/"),
    ("연합뉴스", "yna", "https://www.yna.co.kr/rss/market.xml"),
    ("연합뉴스", "yna", "https://www.yna.co.kr/rss/economy.xml"),
]
SKIP = re.compile(r"^\s*\[(부고|인사|게시판|포토|사진|그래픽|표)[^\]]*\]")  # 시황과 무관한 알림


def _clean(s: str | None) -> str:
    """태그와 줄바꿈을 지운 글."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s or ""))).strip()


def parse_feed(xml: bytes, press: str, code: str) -> list[dict]:
    """RSS 한 개 → 기사 목록. 제목·링크·시각 중 하나라도 없으면 뺍니다."""
    rows = []
    for item in ElementTree.fromstring(xml).iter("item"):
        title, link = _clean(item.findtext("title")), (item.findtext("link") or "").strip()
        try:
            ts = parsedate_to_datetime((item.findtext("pubDate") or "").replace("+09:00", "+0900"))
        except ValueError:
            continue
        if not title or not link.startswith("https://") or ts.tzinfo is None or SKIP.match(title):
            continue
        rows.append({"doc_id": f"news:{code}:{link.split('?')[0].rstrip('/').rsplit('/', 1)[-1]}", "press": press,
                     "title": title, "summary": _clean(item.findtext("description")), "url": link,
                     "published_ts": ts.astimezone(KST).isoformat()})
    return rows


def fetch() -> list[dict]:
    """모든 RSS 를 받아 같은 기사는 하나로 합칩니다. 한 곳이 안 열려도 나머지는 계속합니다."""
    found: dict[str, dict] = {}
    for press, code, url in FEEDS:
        try:
            r = httpx.get(url, timeout=20, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (compatible; rss-reader)"})
            r.raise_for_status()
            rows = parse_feed(r.content, press, code)
        except (httpx.HTTPError, ElementTree.ParseError) as e:
            print(f"  건너뜀: {press} {url} ({type(e).__name__})")
            continue
        print(f"  {press} {url}: {len(rows)}건")
        found.update({x["doc_id"]: x for x in rows})
    return list(found.values())


def save(rows: list[dict]) -> int:
    """새 기사만 DB 와 원본 파일에 저장하고 개수를 돌려줍니다."""
    with psycopg.connect(DATABASE_URL) as conn:
        done = {r[0] for r in conn.execute("select doc_id from documents where source = 'news'")}
        new = [r for r in rows if r["doc_id"] not in done]
        if not new:
            return 0
        texts = [f"{r['title']} {r['summary']}".strip() for r in new]
        for r, text, vec in zip(new, texts, embed(texts)):
            day = r["published_ts"][:10]
            conn.execute("""insert into documents (doc_id, source, category, published_at, title, broker, meta)
                            values (%s, 'news', '뉴스', %s, %s, %s, %s)""",
                         (r["doc_id"], day, r["title"], r["press"],
                          json.dumps({"url": r["url"], "published_ts": r["published_ts"]})))
            conn.execute("""insert into chunks (doc_id, chunk_idx, content, fts, embedding, published_at, category)
                            values (%s, 0, %s, to_tsvector('simple', %s), %s::extensions.halfvec, %s, '뉴스')""",
                         (r["doc_id"], text, search_tokens(text), vec, day))
    folder = DATA_DIR / "뉴스"
    folder.mkdir(exist_ok=True)
    with (folder / f"{datetime.now(KST):%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
    return len(new)


def main() -> None:
    require("DATABASE_URL", DATABASE_URL)
    require("DATA_DIR", DATA_DIR)
    rows = fetch()
    if not rows:
        raise SystemExit("받은 뉴스가 없습니다. 인터넷 연결이나 RSS 주소를 확인해 주세요.")
    print(f"받은 기사 {len(rows)}건 중 새로 저장 {save(rows)}건")


if __name__ == "__main__":
    main()
