"""언론사가 공개하는 RSS 에서 증시·경제 뉴스(제목·요약·링크·시각)를 받아 documents / chunks 에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.news                                      # 오늘 (RSS)
      .venv/bin/python -m app.ingest.news --since 2026-09-04 --until 2026-09-07    # 지난 날짜 (한국경제만, 2025-01-01부터)
RSS 는 최근 하루 이틀 치만 주므로 매일(개장 전 8시 앞) 돌려야 빠지지 않습니다. 이미 넣은 기사는 건너뜁니다.
지난 날짜는 한국경제가 공개하는 날짜별 기사 목록(사이트맵)에서 주소를 얻어, 기사 페이지의 소개 태그(제목·요약)만 읽습니다.
2024년까지의 기사는 사이트가 자동 접근을 막아(403) 받지 않습니다. 중간에 막히면 우회하지 않고 멈춥니다.
하루 허용량이 있습니다: 2026-12-19 에 2천여 건을 요청한 뒤 429(24시간 뒤 다시)를 받았습니다. 하루에 3~4일치만 받으세요.
매일경제·연합뉴스는 robots.txt 에서 AI 학습용 수집을 막아 지난 기사를 받지 않습니다.
미국 뉴스는 Finnhub 무료 시장 뉴스(최근 100건, 키 FINNHUB_API_KEY)를 같이 받습니다. 키가 없으면 건너뜁니다.
기사 본문은 저작권 때문에 긁지 않습니다. 받은 원본은 DATA_DIR/뉴스/날짜.jsonl (지난 뉴스는 지난뉴스_연-월.jsonl) 에도 남깁니다 (팀 공유용).
"""
import argparse
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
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
UA = {"User-Agent": "Mozilla/5.0 (compatible; rss-reader)"}
SITEMAP = "https://www.hankyung.com/sitemap/daily-article/{:%Y%m%d}.xml"
SECTIONS = {  # 지난 기사에서 남길 분류 (생활·사건·연예 등은 뺌)
    "증권 일반", "시황", "시장동향", "전망", "특징주", "종목분석", "기업분석", "해외증시", "환율", "채권", "경제 일반", "금융",
    "정책/제도", "산업", "업계동향", "글로벌경제", "국제 일반", "미국", "아시아", "유럽", "중동"}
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
            r = httpx.get(url, timeout=20, follow_redirects=True, headers=UA)
            r.raise_for_status()
            rows = parse_feed(r.content, press, code)
        except (httpx.HTTPError, ElementTree.ParseError) as e:
            print(f"  건너뜀: {press} {url} ({type(e).__name__})")
            continue
        print(f"  {press} {url}: {len(rows)}건")
        found.update({x["doc_id"]: x for x in rows})
    return list(found.values())


def parse_article(page: str, url: str, lastmod: str) -> dict | None:
    """기사 페이지의 소개 태그에서 제목·요약·분류를 읽습니다.

    시각은 발행과 마지막 수정 중 늦은 쪽: 나중에 고친 기사가 예전 리포트에 섞여 미래 정보가 새는 것을 막습니다.
    """
    meta = dict(re.findall(r'<meta property="(og:title|og:description|article:section|article:published_time)" content="([^"]*)"', page))
    title = _clean(html.unescape(meta.get("og:title", "")))
    if not title or SKIP.match(title) or "article:published_time" not in meta:
        return None
    ts = max(datetime.fromisoformat(meta["article:published_time"]), datetime.fromisoformat(lastmod)).astimezone(KST)
    summary = _clean(html.unescape(meta.get("og:description", ""))).removeprefix(title).lstrip(", ")
    return {"doc_id": f"news:hankyung:{url.rstrip('/').rsplit('/', 1)[-1]}", "press": "한국경제", "title": title,
            "summary": summary, "url": url, "published_ts": ts.isoformat(), "section": meta.get("article:section", "")}


class Blocked(Exception):
    """사이트가 자동 접근을 막음."""


def _get(client: httpx.Client, url: str, wait: float = 3) -> httpx.Response:
    """주소 하나를 받습니다. 서버 오류·끊김은 두 번 더 해 보고, 막히면(403·429) 바로 Blocked."""
    for i in range(3):
        try:
            r = client.get(url)
            if r.status_code in (403, 429):
                raise Blocked(f"{r.status_code}, {r.headers.get('retry-after', '?')}초 뒤 다시, {url}")
            r.raise_for_status()
            return r
        except httpx.HTTPError as e:
            if i == 2 or (isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500):
                raise
            time.sleep(wait * (i + 1))
    raise AssertionError  # 여기까지 오지 않음


def fetch_past(day: date) -> list[dict]:
    """지난 하루치 한국경제 기사 (증시·경제와 관련된 분류만)."""
    with httpx.Client(timeout=20, follow_redirects=True, headers=UA) as client:
        r = _get(client, SITEMAP.format(day))
        urls = re.findall(r"<loc>(https://www\.hankyung\.com/article/\w+)</loc>\s*<lastmod>([^<]+)</lastmod>", r.text)

        def one(x: tuple[str, str]) -> dict | None:
            time.sleep(0.5)  # 사이트에 부담을 주지 않게 천천히
            try:
                return parse_article(_get(client, x[0]).text, *x)
            except httpx.HTTPError as e:
                print(f"  건너뜀: {x[0]} ({type(e).__name__})")
                return None

        with ThreadPoolExecutor(4) as pool:
            rows = [x for x in pool.map(one, urls) if x and x["section"] in SECTIONS]
    return rows


def parse_finnhub(items: list[dict]) -> list[dict]:
    """Finnhub /news 응답 → 기사 목록. 제목·주소가 없으면 뺍니다."""
    return [{"doc_id": f"news:finnhub:{n['id']}", "press": f"Finnhub/{n.get('source') or '?'}",
             "title": n["headline"].strip(), "summary": (n.get("summary") or "").strip(), "url": n["url"],
             "published_ts": datetime.fromtimestamp(n["datetime"], KST).isoformat()}
            for n in items if (n.get("headline") or "").strip() and (n.get("url") or "").startswith("https://")]


def fetch_us() -> list[dict]:
    """미국 시장 뉴스(Finnhub 무료, 최근 100건). 키가 없거나 실패하면 빈 목록 (한국 뉴스 저장은 계속)."""
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        return []
    try:
        r = httpx.get("https://finnhub.io/api/v1/news", params={"category": "general"},
                      headers={"X-Finnhub-Token": key}, timeout=20)
        r.raise_for_status()
    except httpx.HTTPError as e:
        print(f"미국 뉴스(Finnhub) 실패: {type(e).__name__}")
        return []
    return parse_finnhub(r.json())


def insert(rows: list[dict]) -> list[dict]:
    """새 기사만 DB 에 넣고, 넣은 기사들을 돌려줍니다."""
    with psycopg.connect(DATABASE_URL) as conn:
        done = {r[0] for r in conn.execute("select doc_id from documents where source = 'news'")}
        new = [r for r in rows if r["doc_id"] not in done]
        if not new:
            return []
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
    return new


def save(rows: list[dict], name: str = "") -> int:
    """새 기사만 DB 와 원본 파일(이름이 없으면 오늘 날짜)에 저장하고 개수를 돌려줍니다."""
    new = insert(rows)
    if not new:
        return 0
    folder = DATA_DIR / "뉴스"
    folder.mkdir(exist_ok=True)
    with (folder / f"{name or datetime.now(KST).date()}.jsonl").open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
    return len(new)


def main() -> None:
    require("DATABASE_URL", DATABASE_URL)
    require("DATA_DIR", DATA_DIR)
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=date.fromisoformat, help="지난 뉴스 시작 날짜 (없으면 오늘 RSS)")
    ap.add_argument("--until", type=date.fromisoformat, help="지난 뉴스 끝 날짜 (없으면 시작 날짜 하루)")
    args = ap.parse_args()
    if args.since:
        failed = []
        for i in range(((args.until or args.since) - args.since).days + 1):
            day = args.since + timedelta(days=i)
            try:
                rows = fetch_past(day)
            except Blocked as e:
                raise SystemExit(f"{day}: 사이트가 막아 멈춥니다 ({e}). 이 날짜부터 나중에 다시 실행하세요.")
            except httpx.HTTPError as e:
                failed.append(str(day))
                print(f"{day}: 실패 ({type(e).__name__})", flush=True)
                continue
            n = save(rows, f"지난뉴스_{day:%Y-%m}")
            print(f"{day}: 증시·경제 기사 {len(rows)}건 중 새로 저장 {n}건", flush=True)  # 하루씩 저장 (끊겨도 남음)
        print("다시 받을 날짜:", ", ".join(failed) or "없음")
        return
    rows = fetch() + fetch_us()
    if not rows:
        raise SystemExit("받은 뉴스가 없습니다. 인터넷 연결이나 RSS 주소를 확인해 주세요.")
    print(f"받은 기사 {len(rows)}건 중 새로 저장 {save(rows)}건")


if __name__ == "__main__":
    main()
