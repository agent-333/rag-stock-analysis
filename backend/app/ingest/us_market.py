"""정헌 님 '4팀_미국데이터' 의 지수·선물 17개(yfinance)와 거시지표 20개(FRED)를 series / observations 에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.us_market <압축 푼 폴더>
본 자료(yfinance/data/market, fred/data)와 추가분(yfinance/market, fred) 폴더 모양을 모두 읽습니다.
종목 시세·뉴스·공시는 무료 DB 용량 때문에 넣지 않습니다. 여러 번 실행해도 안전합니다 (같은 날짜 값은 덮어씀).
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

from app.config import DATABASE_URL, require
from app.ingest.structured import Row, load


def parse_yf(doc: dict) -> Iterator[tuple[dict, Row]]:
    """yfinance market 파일 1개 → 종가 시리즈. 아시아 시장은 당일, 나머지(미국·선물)는 한국 다음 날 공개."""
    t = doc["ticker"]
    s = {"series_key": f"yf:{t}:close", "source": "yfinance", "name": f"{doc['description']} 종가", "unit": None, "freq": "D"}
    lag = timedelta(days=0 if doc["exchange_timezone"].startswith("Asia/") else 1)
    for r in doc["rows"]:
        if r.get("close") is not None:
            d = date.fromisoformat(r["date"])
            yield s, (s["series_key"], d, float(r["close"]), d + lag)


def parse_fred(doc: dict) -> Iterator[tuple[dict, Row]]:
    """FRED 파일 1개 → 시리즈. vintage(개정되는 지표)는 첫 발표값을 그 발표일에 공개된 것으로 넣습니다."""
    meta = doc["meta"]
    s = {"series_key": f"fred:{doc['series_id']}", "source": "fred", "name": doc["description_ko"],
         "unit": meta.get("units"), "freq": (meta.get("frequency_short") or "D")[:1]}
    first: dict[date, Row] = {}
    for o in doc["observations"]:
        if o["value"] is None:
            continue
        d = date.fromisoformat(o["date"])
        # latest(시장 가격): 미국 장 마감 값이라 한국에서는 다음 날 앎
        avail = date.fromisoformat(o["realtime_start"]) if doc["mode"] == "vintage" else d + timedelta(days=1)
        if d not in first or avail < first[d][3]:
            first[d] = (s["series_key"], d, float(o["value"]), avail)
    for row in first.values():
        yield s, row


def collect(root: Path) -> tuple[dict[str, dict], dict[tuple[str, date], Row]]:
    """market 17개 + FRED 20개 파일을 읽어 시리즈와 관측값을 모읍니다."""
    series: dict[str, dict] = {}
    obs: dict[tuple[str, date], Row] = {}
    files = [(parse_yf, f) for f in sorted(root.glob("yfinance/**/market/*.json"))]
    files += [(parse_fred, f) for f in sorted(root.glob("fred/**/*.json"))]
    for parse, f in files:
        for s, row in parse(json.loads(f.read_text(encoding="utf-8"))):
            series[s["series_key"]] = s
            obs[(row[0], row[1])] = row
    return series, obs


def main() -> None:
    """폴더를 읽어 DB 에 넣고 개수를 보여 줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    if len(sys.argv) != 2 or not (root := Path(sys.argv[1]).expanduser()).joinpath("fred").is_dir():
        raise SystemExit("사용법: python -m app.ingest.us_market <압축 푼 4팀_미국데이터 또는 추가분 폴더>")
    series, obs = collect(root)
    load(series, obs)
    print(f"완료: 시리즈 {len(series)}개, 값 {len(obs)}개")


if __name__ == "__main__":
    main()
