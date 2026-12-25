"""Tavily 뉴스 검색 결과 수집 (무료 Researcher 플랜 기준).

용도: 리포트 RAG에 넣을 미국·글로벌 시황 뉴스를 문서 기간(기본 2023-12-10 ~ 2026-12-09, 3년치)에 걸쳐
미리 모아 둔다. 리포트를 쓰는 순간에 Tavily를 부르면 as_of 이후 기사가 섞이므로
(12/7 회의: LLM 웹 검색 OFF), 수집은 여기서 끝내고 리포트 단계는 저장된 문서만 쓴다.

무료 플랜 (docs.tavily.com, 2026-12-11 확인): 월 1,000 크레딧, 분당 100회.
basic 검색 1회 = 1 크레딧. 검색 결과에 본문(raw_content)을 붙여도 추가 크레딧 없음.

방식: 주제 질의 × 기간 창(기본 14일)마다 topic=news 검색 1회, 최대 20건.
  기본값 10개 질의 × 13개 창 = 130 크레딧.
  filter_by_published_date=true → 게시일을 알 수 없는 결과는 버린다.

as_of 기준: published_at (Tavily published_date를 UTC로 변환).
  Tavily 문서상 이 날짜는 "게시 또는 마지막 수정 시각의 추정치"라 원래 게시일보다 늦을 수 있다.
  늦게 찍히면 해당 as_of에서 빠질 뿐 미래 정보가 섞이지는 않는다.
  반대로 게시 후 본문이 고쳐졌는데 날짜가 그대로인 기사(실시간 업데이트 기사)는 거를 수 없다.

저장: data/results.jsonl (한 줄 = 기사 1건, URL 기준 중복 제거), data/_done.txt (받은 질의·창)

사용법 (이 폴더의 상위 폴더에서):
    python tavily/download_tavily.py --dry-run      # 크레딧 사용량만 계산
    python tavily/download_tavily.py

API 키: 환경변수 TAVILY_API_KEY 또는 상위 폴더/이 폴더의 .env (tvly-로 시작).
표준 라이브러리만 사용한다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

API = "https://api.tavily.com/search"
HERE = Path(__file__).resolve().parent
REQUEST_INTERVAL = 0.7   # 분당 100회 한도보다 여유 있게

# (질의 ID, 검색어). 한국 증시에 영향을 주는 미국·글로벌 요인 위주.
QUERIES: list[tuple[str, str]] = [
    ("fomc", "Federal Reserve FOMC interest rate decision"),
    ("us_cpi", "US CPI inflation report"),
    ("us_jobs", "US jobs report nonfarm payrolls unemployment"),
    ("treasury", "Treasury yields bond market"),
    ("us_equity", "US stock market S&P 500 Nasdaq selloff rally"),
    ("ai_chips", "AI chip demand data center capex"),
    ("memory", "DRAM HBM memory chip prices"),
    ("export_ctrl", "semiconductor export controls China"),
    ("tariffs", "US tariffs trade policy South Korea"),
    ("dollar_won", "dollar Korean won exchange rate"),
]

_last_request = 0.0
API_KEY = ""


class OutOfCredits(Exception):
    pass


def load_api_key() -> str:
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        for env_file in (HERE.parent / ".env", HERE / ".env"):
            if env_file.exists():
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    m = re.match(r"\s*TAVILY_API_KEY\s*=\s*['\"]?([^'\"\s]+)", line)
                    if m:
                        key = m.group(1)
                        break
            if key:
                break
    if not key:
        sys.exit("TAVILY_API_KEY가 없습니다. .env에 TAVILY_API_KEY=tvly-... 를 넣으세요.")
    return key


def http_post_json(url: str, payload: dict, headers: dict) -> Any:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={**headers, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 401:
                sys.exit("Tavily 키 오류 (401)")
            if e.code in (432, 433):
                # 문서의 응답 코드 목록에 있는 플랜·크레딧 한도 코드
                raise OutOfCredits(f"HTTP {e.code}: {body[:200]}") from None
            if e.code == 429 or e.code >= 500:
                pause = int(e.headers.get("Retry-After") or 2 ** attempt * 10)
                print(f"    HTTP {e.code}, {pause}초 후 재시도")
                time.sleep(pause)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body[:300]}") from None
        except urllib.error.URLError as e:
            pause = 2 ** attempt * 5
            print(f"    연결 오류({e.reason}), {pause}초 후 재시도")
            time.sleep(pause)
    raise RuntimeError("재시도 5번 모두 실패")


def search(query: str, start: date, end: date, max_results: int) -> Any:
    global _last_request
    wait = REQUEST_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    return http_post_json(API, {
        "query": query,
        "topic": "news",
        "search_depth": "basic",
        "max_results": max_results,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "filter_by_published_date": True,
        "include_raw_content": "text",
        "include_answer": False,
        "include_usage": True,
    }, {"Authorization": f"Bearer {API_KEY}"})


def parse_published(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)          # "Tue, 11 Mar 2025 17:00:00 GMT"
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def windows(start: date, end: date, days: int) -> list[tuple[date, date]]:
    out, s = [], start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        out.append((s, e))
        s = e + timedelta(days=1)
    return out


def pending_windows(qid: str, start: date, end: date, days: int, done: set[str]) -> list[tuple[date, date]]:
    """[start, end] 중 이 질의로 아직 검색하지 않은 날짜를 최대 days일 창으로 나눈다.
    이미 받은 창(_done.txt의 "질의|시작|끝")과 날짜가 겹치면 그 날짜는 건너뛴다.
    기간을 바꿔도 창 경계가 달라져 같은 날짜를 다시 검색하는 일이 없다."""
    covered: set[date] = set()
    for line in done:
        parts = line.split("|")
        if len(parts) == 3 and parts[0] == qid:
            s, e = date.fromisoformat(parts[1]), date.fromisoformat(parts[2])
            covered.update(s + timedelta(n) for n in range((e - s).days + 1))
    out, run = [], []
    d = start
    while d <= end + timedelta(1):
        if d <= end and d not in covered:
            run.append(d)
        elif run:
            out += windows(run[0], run[-1], days)
            run = []
        d += timedelta(1)
    return out


def main() -> None:
    global API_KEY
    p = argparse.ArgumentParser(description="Tavily 뉴스 수집")
    p.add_argument("--start", default="2023-12-10", help="기본 2023-12-10 (3년치)")
    p.add_argument("--end", default="2026-12-09")
    p.add_argument("--window-days", type=int, default=14, help="검색 1회가 덮는 기간 (일)")
    p.add_argument("--max-results", type=int, default=20, help="검색 1회당 최대 결과 (최대 20)")
    p.add_argument("--only", nargs="*", help="질의 ID만 지정 (예: fomc memory)")
    p.add_argument("--max-credits", type=int, default=300, help="이번 실행에서 쓸 최대 크레딧")
    p.add_argument("--dry-run", action="store_true", help="요청 없이 크레딧 계산만")
    p.add_argument("--out", default=str(HERE / "data"))
    args = p.parse_args()

    queries = QUERIES
    if args.only:
        known = {q[0] for q in QUERIES}
        unknown = set(args.only) - known
        if unknown:
            sys.exit(f"없는 질의 ID: {sorted(unknown)} (가능: {sorted(known)})")
        queries = [q for q in QUERIES if q[0] in args.only]

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    out = Path(args.out)
    done_path, results_path = out / "_done.txt", out / "results.jsonl"
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    todo = [(qid, q, s, e) for qid, q in queries
            for s, e in pending_windows(qid, start, end, args.window_days, done)]
    n_all = len(windows(start, end, args.window_days))
    print(f"기간 {start} ~ {end}: 질의 {len(queries)}개 × 창 {n_all}개 = {len(queries) * n_all}회 분량, "
          f"이미 받은 날짜를 빼고 남은 요청 {len(todo)}회 = 약 {len(todo)} 크레딧 (무료 월 1,000)")
    if args.dry_run:
        return
    if len(todo) > args.max_credits:
        print(f"이번 실행은 {args.max_credits}회까지만 보냅니다 (--max-credits로 조정).")

    API_KEY = load_api_key()
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            seen.add(json.loads(line)["url"])

    credits = added = dup = outside = 0
    try:
        with results_path.open("a", encoding="utf-8") as fout, done_path.open("a", encoding="utf-8") as dlog:
            for qid, q, s, e in todo:
                if credits >= args.max_credits:
                    break
                resp = search(q, s, e, args.max_results)
                credits += int((resp.get("usage") or {}).get("credits", 1))
                retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                n_new = 0
                for r in resp.get("results", []):
                    pub = parse_published(r.get("published_date"))
                    # 창 밖 날짜는 한 번 더 거른다. Tavily 날짜 필터가 시간대를 어떻게 다루는지
                    # 확인하지 못해 앞뒤 하루는 허용한다 (창이 겹쳐도 URL 중복 제거로 한 번만 저장).
                    if pub is None or not (s - timedelta(1) <= pub.date() <= e + timedelta(1)):
                        outside += 1
                        continue
                    if r["url"] in seen:
                        dup += 1
                        continue
                    seen.add(r["url"])
                    fout.write(json.dumps({
                        "query_id": qid, "query": q, "window_start": str(s), "window_end": str(e),
                        "url": r["url"], "title": r.get("title"),
                        "published_date_raw": r.get("published_date"),
                        "published_at": pub.isoformat(),
                        "score": r.get("score"),
                        "content": r.get("content"), "raw_content": r.get("raw_content"),
                        "retrieved_at": retrieved_at,
                    }, ensure_ascii=False) + "\n")
                    n_new += 1
                added += n_new
                dlog.write(f"{qid}|{s}|{e}\n")
                fout.flush(); dlog.flush()
                print(f"  {qid:11} {s}~{e}: {len(resp.get('results', []))}건 중 새 기사 {n_new}건")
    except OutOfCredits as ex:
        print(f"\n크레딧 한도: {ex}\n다음 달에 같은 명령을 다시 실행하면 남은 부분만 받습니다.")
        sys.exit(2)
    finally:
        print(f"\n크레딧 약 {credits} 사용, 기사 {added}건 추가 "
              f"(중복 {dup}건, 날짜 불명·기간 밖 {outside}건 제외) → {results_path}")


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력할 수 없는 문자가 서버 메시지에 섞여도 멈추지 않게
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()
