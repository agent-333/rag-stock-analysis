"""Finnhub 다운로드 (무료 플랜, 전체 종목 대상).

회사를 고르지 않는다. universe/us_tickers.json(SEC 등록 티커 전부)을 차례로 받는다.
무료 플랜으로 받을 수 있는 것만 받는다 (finnhub.io/static/swagger.json의 freeTier 표기 기준).

부분 (--parts), 모두 한 줄 = 1건인 JSONL로 쌓는다:
기본으로 받는 것
- news           : 회사 뉴스 (제목·요약·URL, 본문 없음). 기본 2023-12-10 ~ 2026-12-09.
                   무료 플랜은 실행일 기준 최근 1년만 주므로 그보다 앞은 요청하지 않는다. → data/news.jsonl
- insider_sentiment : 월별 내부자 순매수 강도 MSPR (-100~100). 2016년부터. → data/insider_sentiment.jsonl
--parts로 지정해야 받는 것 (무료 범위가 수집 기간과 거의 안 겹친다, 2026-12-12 실제 응답 확인)
- earnings       : 실적 EPS 실제치 vs 컨센서스. 최근 4분기만 준다.        → data/earnings.jsonl
- recommendation : 월별 투자의견 분포. 최근 4개월만 준다.                  → data/recommendation.jsonl

분당 60회 제한 (응답 헤더 x-ratelimit-limit로 확인).
소요 시간 (2026-12-12 표본 측정): insider_sentiment는 티커당 1회라 약 3시간 반.
news는 시총 1위 265회, 100위 37회, 700위 이하 1회로 전체 약 2만 5천 회, 8~11시간.
끊겨도 다시 실행하면 받은 (부분, 티커)는 건너뛴다.
news는 티커마다 받은 기간을 _news_done.txt에 "티커<TAB>시작<TAB>끝"으로 적고, 기간을 바꾸면
아직 안 받은 날짜만 요청한다. 날짜 없이 티커만 적힌 줄은 2026-01-01 ~ 06-30을 받은 것이다.

뉴스: 티커마다 전체 기간을 한 번에 요청하고, 결과가 --split-threshold 건 이상이면
기간을 반으로 나눠 다시 요청한다 (하루 단위까지). 요청 한 번에 약 250건까지만 오기 때문이다.

뺀 것: 실적 캘린더(무료는 과거 1개월뿐), 주가(유료), 목표가·등급 변경(유료),
내부자 개별 거래(EDGAR가 원천).

as_of 기준: 뉴스는 published_at(UTC). 나머지는 기간(period/월)만 있고 발표 시각이 없다.

사용법 (이 폴더의 상위 폴더에서):
    python universe/download_universe.py        # 먼저 종목 목록
    python finnhub/download_finnhub.py
    python finnhub/download_finnhub.py --parts news --limit 50   # 앞 50개만 시험

API 키: 환경변수 FINNHUB_API_KEY 또는 상위 폴더/이 폴더의 .env.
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
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

API = "https://finnhub.io/api/v1"
HERE = Path(__file__).resolve().parent
UNIVERSE = HERE.parent / "universe" / "us_tickers.json"
# 무료 플랜은 분당 60회 (응답 헤더로 확인). 1.1초 간격으로 보내고, 429가 오면 기다렸다 재시도한다.
REQUEST_INTERVAL = 1.1
ALL_PARTS = ["news", "insider_sentiment", "earnings", "recommendation"]
DEFAULT_PARTS = ["news", "insider_sentiment"]

_last_request = 0.0
API_KEY = ""


class Skip(Exception):
    """이 티커는 Finnhub에 없거나 접근 불가 (건너뛴다)."""


class Blocked(Exception):
    """Finnhub가 요청 전체를 거부하고 있다."""


MAX_SUSPECT = 20   # 연속 거부가 이만큼 쌓이면 계정 전체가 막힌 것인지 확인


def load_api_key() -> str:
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        for env_file in (HERE.parent / ".env", HERE / ".env"):
            if env_file.exists():
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    m = re.match(r"\s*FINNHUB_API_KEY\s*=\s*['\"]?([^'\"\s]+)", line)
                    if m:
                        key = m.group(1)
                        break
            if key:
                break
    if not key:
        sys.exit("FINNHUB_API_KEY가 없습니다. .env에 FINNHUB_API_KEY=키 를 넣으세요.")
    return key


def load_universe() -> list[str]:
    if not UNIVERSE.exists():
        sys.exit("universe/us_tickers.json이 없습니다. 먼저 python universe/download_universe.py 를 실행하세요.")
    rows = json.loads(UNIVERSE.read_text(encoding="utf-8"))["tickers"]
    return list(dict.fromkeys(r["ticker"] for r in rows if r.get("ticker")))


def http_get_json(url: str, headers: dict) -> Any:
    for attempt in range(6):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except MemoryError:
            # PC 메모리가 잠깐 모자랄 때(2026-12-12 전체 수집 중 한 번 발생). 비우고 다시 요청한다.
            import gc
            gc.collect()
            print("    메모리 부족, 60초 후 재시도")
            time.sleep(60)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 401:
                sys.exit("Finnhub 키 오류 (401)")
            if e.code == 429 or e.code >= 500:
                pause = min(2 ** attempt * 10, 120)
                print(f"    HTTP {e.code}, {pause}초 후 재시도")
                time.sleep(pause)
                continue
            raise Skip(f"HTTP {e.code}: {body[:120]}") from None   # 403 등: 이 티커는 접근 불가
        except urllib.error.URLError as e:
            pause = 2 ** attempt * 5
            print(f"    연결 오류({e.reason}), {pause}초 후 재시도")
            time.sleep(pause)
        except (TimeoutError, ConnectionError) as e:
            # 응답 본문을 읽다가 끊기는 경우 (2026-12-17 7~9월 수집 중 발생). URLError로 감싸지지 않는다.
            pause = 2 ** attempt * 5
            print(f"    응답 읽기 실패({type(e).__name__}), {pause}초 후 재시도")
            time.sleep(pause)
    raise RuntimeError("재시도 6번 모두 실패")


def finnhub(path: str, **params) -> Any:
    global _last_request
    wait = REQUEST_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    # 키는 URL 대신 헤더로 보낸다 (로그·에러 메시지에 키가 찍히지 않게).
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    return http_get_json(url, {"X-Finnhub-Token": API_KEY})


def fetch_news(ticker: str, start: date, end: date, threshold: int) -> list[dict]:
    items = finnhub("/company-news", symbol=ticker, **{"from": start.isoformat(), "to": end.isoformat()})
    if not isinstance(items, list):
        raise Skip(f"예상과 다른 응답: {str(items)[:120]}")
    if len(items) >= threshold and start < end:
        mid = start + (end - start) // 2
        return fetch_news(ticker, start, mid, threshold) + fetch_news(ticker, mid + timedelta(1), end, threshold)
    return items


LEGACY_NEWS_RANGE = (date(2026, 1, 1), date(2026, 6, 30))   # 날짜 없는 done 줄이 뜻하는 기간


def news_covered(done_path: Path) -> dict[str, list[tuple[date, date]]]:
    cov: dict[str, list[tuple[date, date]]] = {}
    if done_path.exists():
        for line in done_path.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if not f[0]:
                continue
            rng = (date.fromisoformat(f[1]), date.fromisoformat(f[2])) if len(f) == 3 else LEGACY_NEWS_RANGE
            cov.setdefault(f[0], []).append(rng)
    return cov


def news_gaps(covered: list[tuple[date, date]], start: date, end: date) -> list[tuple[date, date]]:
    """[start, end]에서 covered 구간들을 뺀 나머지 구간."""
    gaps, cur = [], start
    for s, e in sorted(covered):
        if e < cur or s > end:
            continue
        if s > cur:
            gaps.append((cur, s - timedelta(1)))
        cur = max(cur, e + timedelta(1))
        if cur > end:
            break
    if cur <= end:
        gaps.append((cur, end))
    return gaps


def rows_for(part: str, ticker: str, args, gaps=None) -> list[dict]:
    if part == "news":
        seen, out = set(), []
        items = []
        for s, e in gaps:
            items += fetch_news(ticker, s, e, args.split_threshold)
        for it in items:
            if it.get("id") in seen:
                continue
            seen.add(it.get("id"))
            it["ticker"] = ticker
            it["published_at"] = datetime.fromtimestamp(it["datetime"], timezone.utc).isoformat()
            out.append(it)
        return out
    if part == "earnings":
        data = finnhub("/stock/earnings", symbol=ticker)
    elif part == "recommendation":
        data = finnhub("/stock/recommendation", symbol=ticker)
    else:
        data = finnhub("/stock/insider-sentiment", symbol=ticker,
                       **{"from": args.start.isoformat(), "to": args.end.isoformat()}).get("data", [])
    if not isinstance(data, list):
        raise Skip(f"예상과 다른 응답: {str(data)[:120]}")
    return [{**r, "ticker": ticker} for r in data if isinstance(r, dict)]


def main() -> None:
    global API_KEY
    today = date.today()
    p = argparse.ArgumentParser(description="Finnhub 다운로드 (무료 플랜, 전체 종목)")
    p.add_argument("--parts", nargs="*", default=DEFAULT_PARTS, choices=ALL_PARTS)
    p.add_argument("--news-start", type=date.fromisoformat, default=date(2023, 12, 10),
                   help="뉴스 시작일 (기본 3년치). 무료 플랜은 오늘부터 1년 전까지만 있어 그 앞은 자동으로 뺀다")
    p.add_argument("--news-end", type=date.fromisoformat, default=date(2026, 12, 9))
    p.add_argument("--paid-plan", action="store_true",
                   help="유료 키일 때: 1년보다 앞선 뉴스도 요청한다")
    p.add_argument("--start", type=date.fromisoformat, default=date(2016, 7, 1), help="insider_sentiment 시작일")
    p.add_argument("--end", type=date.fromisoformat, default=date(2026, 6, 30))
    p.add_argument("--split-threshold", type=int, default=100,
                   help="뉴스 결과가 이 건수 이상이면 기간을 나눠 다시 요청")
    p.add_argument("--limit", type=int, help="목록 앞에서 N개 티커만 (시험용)")
    p.add_argument("--out", default=str(HERE / "data"))
    args = p.parse_args()

    free_floor = today - timedelta(days=364)
    if args.news_start < free_floor and not args.paid_plan and "news" in args.parts:
        print(f"뉴스: 무료 플랜은 {free_floor} 이후만 있어 {args.news_start} ~ {free_floor - timedelta(1)}은 요청하지 않습니다 "
              f"(유료 키면 --paid-plan).")
        args.news_start = free_floor
    tickers = load_universe()[: args.limit]
    API_KEY = load_api_key()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for part in args.parts:
        data_path, done_path, skip_path = out / f"{part}.jsonl", out / f"_{part}_done.txt", out / f"_{part}_skipped.txt"
        if part == "news":
            cov = news_covered(done_path)
            gaps_of = {t: news_gaps(cov.get(t, []), args.news_start, args.news_end) for t in tickers}
            todo = [t for t in tickers if gaps_of[t]]
            print(f"[news] {args.news_start} ~ {args.news_end}, 안 받은 날짜가 있는 티커 {len(todo):,}개 (전체 {len(tickers):,}개)")
        else:
            gaps_of = {}
            done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
            todo = [t for t in tickers if t not in done]
            print(f"[{part}] 티커 {len(todo):,}개 남음 (전체 {len(tickers):,}개)")

        def done_line(t: str) -> str:
            if part != "news":
                return t + "\n"
            return "".join(f"{t}\t{s}\t{e}\n" for s, e in gaps_of[t])
        n_rows = n_skip = 0
        with data_path.open("a", encoding="utf-8") as fout, done_path.open("a", encoding="utf-8") as dlog, \
                skip_path.open("a", encoding="utf-8") as slog:
            # 연속으로 거부된 티커는 바로 "처리함"으로 적지 않고 모아 둔다. 계정이 막히면
            # 모든 티커가 거부되기 때문이다. MAX_SUSPECT개가 쌓이면 방금까지 잘 되던 티커를
            # 다시 요청해 보고, 그것도 거부되면 멈춘다 (모아 둔 티커는 다음 실행에서 다시 받는다).
            pending: list[tuple[str, str]] = []
            last_ok: str | None = None

            def flush_pending() -> None:
                nonlocal n_skip
                for pt, pe in pending:
                    slog.write(f"{pt}\t{pe}\n")
                    dlog.write(done_line(pt))
                n_skip += len(pending)
                pending.clear()

            def settle() -> None:
                if not pending:
                    return
                probe = last_ok or tickers[0]
                try:
                    finnhub("/stock/insider-sentiment", symbol=probe,
                            **{"from": args.start.isoformat(), "to": args.end.isoformat()})
                except Skip as e:
                    raise Blocked(f"연속 {len(pending)}개 거부 후 확인 요청({probe})도 거부됨: {e}") from None
                flush_pending()

            for i, t in enumerate(todo, 1):
                try:
                    rows = rows_for(part, t, args, gaps_of.get(t))
                except Skip as e:
                    pending.append((t, str(e)))
                    if len(pending) >= MAX_SUSPECT:
                        settle()
                    continue
                flush_pending()      # 방금 성공했으니 그 앞의 거부는 계정 차단이 아니다
                last_ok = t
                for r in rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                dlog.write(done_line(t))
                n_rows += len(rows)
                if i % 50 == 0:
                    fout.flush(); dlog.flush(); slog.flush()
                    print(f"    {i:,}/{len(todo):,} 티커, 누적 {n_rows:,}행, 건너뜀 {n_skip}")
            settle()
        print(f"[{part}] {n_rows:,}행 추가, 건너뜀 {n_skip}개 → {data_path}")
    print("\n완료")


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력할 수 없는 문자가 서버 메시지에 섞여도 멈추지 않게
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    try:
        main()
    except Blocked as e:
        print(f"\n중단: Finnhub가 요청을 거부하고 있습니다 ({e}).\n키와 한도를 확인한 뒤 같은 명령을 다시 실행하면 이어 받습니다.")
        sys.exit(3)
