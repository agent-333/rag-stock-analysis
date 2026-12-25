"""yfinance 일봉 다운로드 (지수·선물 + 전체 종목).

Yahoo Finance 비공식 API라 공식 출처(FRED·EDGAR)보다 신뢰도가 낮다. 금리·환율·VIX·유가는
FRED가 원천이라 여기서 받지 않는다.

두 묶음 (--group):
- market : 지수·선물·ETF 17개 (아래 MARKET).                       → data/market/<티커>.json
- stocks : universe/us_tickers.json의 티커 전부 (회사를 고르지 않는다). → data/stocks/<티커>.json
           약 1만 개, 종목당 1초 남짓이라 3~4시간. 전체 약 3GB.
           Yahoo에 데이터가 없는 티커는 data/_failed.txt에 적고 넘어간다.
           끊겨도 다시 실행하면 받은 파일과 실패 기록은 건너뛴다.

rows: date(거래소 현지 날짜), open, high, low, close, adj_close, volume, dividends, splits

주의 두 가지
1) adj_close는 이후 배당·분할을 반영해 과거 값을 다시 계산한 값이다. 수익률 계산에는 맞지만
   가격 수준 자체를 피처로 쓰면 미래 정보(이후 배당)가 섞인다. 가격 수준은 close를 쓴다.
2) date는 각 거래소 현지 날짜다. 미국 D일 종가는 한국 시간 D+1일 아침에 나오므로,
   KOSPI D+1일 예측에 쓸 수 있다. 한국·미국 데이터를 같은 날짜로 그냥 붙이면 안 된다.

사용법 (이 폴더의 상위 폴더에서, yfinance 설치 필요):
    uv run --no-project --with yfinance python yfinance/download_yfinance.py --group market
    uv run --no-project --with yfinance python yfinance/download_yfinance.py --group stocks
    (--limit 50 으로 앞 50개만 시험, --force 로 다시 받기, --retry-failed 로 실패 기록 재시도)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    import yfinance as yf
except ImportError:
    sys.exit("yfinance가 없습니다. uv run --no-project --with yfinance python yfinance/download_yfinance.py 로 실행하세요.")

HERE = Path(__file__).resolve().parent
UNIVERSE = HERE.parent / "universe" / "us_tickers.json"
LOOKBACK_DAYS = 400       # FRED와 같게: 시작일 이전 1년여 (전년 대비·이동평균 계산용)
REQUEST_INTERVAL = 1.0    # Yahoo 차단(YFRateLimitError)을 피하려고 종목 사이 간격
CANARY = "^GSPC"          # 차단 여부를 가리는 기준 티커 (항상 데이터가 있는 지수)
MAX_SUSPECT = 25          # 연속 실패가 이만큼 쌓이면 차단 여부를 확인


class Blocked(Exception):
    """Yahoo가 요청을 막고 있다."""

# 시장 지표 (회사가 아닌 것). (티커, 설명)
MARKET: list[tuple[str, str]] = [
    ("EWY", "iShares MSCI Korea ETF (미국 상장)"),
    ("^KS11", "KOSPI (KRX 원천 데이터 교차 검증용)"),
    ("^KQ11", "KOSDAQ (교차 검증용)"),
    ("^GSPC", "S&P 500"),
    ("^IXIC", "Nasdaq Composite"),
    ("^DJI", "Dow Jones"),
    ("^SOX", "PHLX 반도체 지수"),
    ("^RUT", "Russell 2000"),
    ("^N225", "닛케이 225"),
    ("^TWII", "대만 가권"),
    ("000001.SS", "상하이 종합"),
    ("^HSI", "항셍"),
    ("ES=F", "S&P 500 선물"),
    ("NQ=F", "Nasdaq 100 선물"),
    ("GC=F", "금 선물"),
    ("HG=F", "구리 선물"),
    ("DX-Y.NYB", "달러 인덱스(ICE)"),
]


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker)


def num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def load_universe() -> list[tuple[str, str]]:
    if not UNIVERSE.exists():
        sys.exit("universe/us_tickers.json이 없습니다. 먼저 python universe/download_universe.py 를 실행하세요.")
    rows = json.loads(UNIVERSE.read_text(encoding="utf-8"))["tickers"]
    seen: dict[str, str] = {}
    for r in rows:
        if r.get("ticker") and r["ticker"] not in seen:
            seen[r["ticker"]] = r.get("name") or ""
    return list(seen.items())


def download(ticker: str, desc: str, start: date, end: date) -> dict | None:
    """데이터가 없으면 None."""
    fetch_start = start - timedelta(days=LOOKBACK_DAYS)
    # end는 포함하지 않으므로 하루 더한다. auto_adjust=False → close와 adj_close를 둘 다 받는다.
    df = yf.Ticker(ticker).history(start=fetch_start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                                   interval="1d", auto_adjust=False, actions=True)
    if df.empty:
        return None
    tz = str(df.index.tz) if df.index.tz is not None else None
    rows = []
    for ts, r in df.iterrows():
        rows.append({
            "date": ts.date().isoformat(),
            "open": num(r.get("Open")), "high": num(r.get("High")),
            "low": num(r.get("Low")), "close": num(r.get("Close")),
            "adj_close": num(r.get("Adj Close")), "volume": num(r.get("Volume")),
            "dividends": num(r.get("Dividends")), "splits": num(r.get("Stock Splits")),
        })
    return {
        "ticker": ticker, "description": desc, "source": "Yahoo Finance (yfinance)",
        "yfinance_version": yf.__version__,
        "exchange_timezone": tz,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request": {"start": fetch_start.isoformat(), "end_inclusive": end.isoformat(),
                    "interval": "1d", "auto_adjust": False},
        "rows": rows,
    }


def run_group(name: str, targets: list[tuple[str, str]], start: date, end: date, out: Path,
              force: bool, retry_failed: bool) -> int:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    failed_path = out / "_failed.txt"
    failed = set()
    if failed_path.exists() and not retry_failed:
        failed = {line.split("\t")[0] for line in failed_path.read_text(encoding="utf-8").splitlines()}
    todo = [(t, d) for t, d in targets
            if (force or not (folder / f"{safe_name(t)}.json").exists()) and t not in failed]
    print(f"[{name}] {len(todo):,}개 남음 (전체 {len(targets):,}개)")
    n_ok = n_fail = 0
    # 연속으로 데이터가 안 나온 티커는 바로 기록하지 않고 모아 둔다. Yahoo가 차단하면
    # 멀쩡한 티커도 빈 응답이 오기 때문이다. MAX_SUSPECT개가 쌓이면 지수(CANARY)를 받아 보고,
    # 그것도 안 되면 차단으로 보고 멈춘다 (모아 둔 티커는 기록하지 않아 다음 실행에서 다시 받는다).
    pending: list[tuple[str, str]] = []

    def settle(flog) -> None:
        nonlocal n_fail
        if not pending:
            return
        try:
            canary = download(CANARY, "", end - timedelta(days=30), end)
        except Exception as e:
            raise Blocked(f"연속 {len(pending)}개 실패 후 {CANARY}도 오류 ({type(e).__name__})") from None
        if canary is None:
            raise Blocked(f"연속 {len(pending)}개 실패 후 {CANARY}도 받지 못함")
        for t, r in pending:
            flog.write(f"{t}\t{r[:150]}\n")
        flog.flush()
        n_fail += len(pending)
        pending.clear()

    with failed_path.open("a", encoding="utf-8") as flog:
        for i, (ticker, desc) in enumerate(todo, 1):
            data, reason = None, "데이터 없음"
            for attempt in range(3):
                try:
                    data = download(ticker, desc, start, end)
                    break
                except Exception as e:  # Yahoo 일시 차단 등
                    reason = f"오류 {type(e).__name__}: {e}"
                    time.sleep(5 * (attempt + 1))
            if data is None:
                pending.append((ticker, reason))
                if len(pending) >= MAX_SUSPECT:
                    settle(flog)
            else:
                rows = data["rows"]
                # 종목 수가 많아 들여쓰기 없이 저장한다 (용량 절반).
                (folder / f"{safe_name(ticker)}.json").write_text(
                    json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                n_ok += 1
                # 방금 성공했으니 그 앞의 실패는 차단이 아니다.
                for t, r in pending:
                    flog.write(f"{t}\t{r[:150]}\n")
                flog.flush()
                n_fail += len(pending)
                pending.clear()
                if name == "market":
                    print(f"  {ticker:9} {desc}: {len(rows):,}행 {rows[0]['date']} ~ {rows[-1]['date']}")
            if name != "market" and i % 100 == 0:
                print(f"    {i:,}/{len(todo):,} (받음 {n_ok:,}, 데이터 없음 {n_fail:,})")
            time.sleep(REQUEST_INTERVAL)
        settle(flog)
    print(f"[{name}] 받음 {n_ok:,}개, 데이터 없음 {n_fail:,}개")
    return n_fail


def main() -> None:
    p = argparse.ArgumentParser(description="yfinance 일봉 다운로드")
    p.add_argument("--group", choices=["market", "stocks", "all"], default="all")
    p.add_argument("--start", default="2016-07-01", help="기본 2016-07-01 (10년치)")
    p.add_argument("--end", default="2026-06-30", help="기획 기준 종료일, 이 날짜 포함")
    p.add_argument("--limit", type=int, help="stocks에서 목록 앞 N개만 (시험용)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--retry-failed", action="store_true", help="_failed.txt에 적힌 티커도 다시 시도")
    p.add_argument("--out", default=str(HERE / "data"))
    args = p.parse_args()

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # 상장폐지 티커 경고로 화면이 덮이지 않게
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    market_failed = 0
    try:
        if args.group in ("market", "all"):
            market_failed = run_group("market", MARKET, start, end, out, args.force, args.retry_failed)
        if args.group in ("stocks", "all"):
            run_group("stocks", load_universe()[: args.limit], start, end, out, args.force, args.retry_failed)
    except Blocked as e:
        print(f"\n중단: Yahoo 차단으로 판단 ({e}).\n한두 시간 뒤 같은 명령을 다시 실행하면 이어 받습니다.")
        sys.exit(3)
    if market_failed:
        sys.exit(1)
    print("\n완료")


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력할 수 없는 문자가 섞여도 멈추지 않게
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()
