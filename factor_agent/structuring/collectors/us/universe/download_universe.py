"""미국 상장 종목 전체 목록 (SEC company_tickers_exchange.json).

회사를 고르지 않고 SEC에 등록된 티커 전부를 대상으로 삼는다.
Finnhub·yfinance 스크립트가 이 파일(universe/us_tickers.json)을 읽는다.

사용법 (상위 폴더에서):
    python universe/download_universe.py

SEC_USER_AGENT(연락처 이메일 포함)가 환경변수나 .env에 있어야 한다.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://www.sec.gov/files/company_tickers_exchange.json"


def load_user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        env_file = HERE.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*SEC_USER_AGENT\s*=\s*['\"]?(.+?)['\"]?\s*$", line)
                if m and m.group(1):
                    ua = m.group(1)
                    break
    if not ua or "@" not in ua:
        sys.exit("SEC_USER_AGENT가 없습니다. .env에 SEC_USER_AGENT=팀이름 이름 이메일 형식으로 넣으세요.")
    return ua


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": load_user_agent(), "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    raw = json.loads(body)
    fields = raw["fields"]                      # ['cik', 'name', 'ticker', 'exchange']
    rows = [dict(zip(fields, r)) for r in raw["data"]]
    out = {
        "source": URL,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(rows),
        "tickers": rows,
    }
    path = HERE / "us_tickers.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    by_ex: dict[str, int] = {}
    for r in rows:
        by_ex[str(r["exchange"])] = by_ex.get(str(r["exchange"]), 0) + 1
    print(f"{len(rows):,}개 티커 저장: {path}")
    print("거래소별: " + ", ".join(f"{k} {v:,}" for k, v in sorted(by_ex.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()
