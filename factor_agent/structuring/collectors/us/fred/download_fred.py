"""FRED / ALFRED 일괄 다운로드.

두 가지 방식으로 받는다.
- latest : 개정이 없는 시장 지표(금리, 환율, 유가, VIX). 현재 값을 그대로 저장.
- vintage: 나중에 수정되는 거시지표(CPI, 고용, GDP 등). ALFRED의 모든 발표 이력을
           (realtime_start, realtime_end, date, value) 행으로 저장한다.
           as_of 시점 값 = realtime_start <= as_of <= realtime_end 인 행.
           종료일(--end)까지의 발표만 받으므로, 마지막 발표값의 realtime_end는 종료일이다.

사용법 (이 폴더의 상위 폴더에서):
    python fred/download_fred.py                 # 전체
    python fred/download_fred.py --only DGS10 CPIAUCSL
    python fred/download_fred.py --force         # 이미 받은 파일도 다시

API 키: 환경변수 FRED_API_KEY 또는 상위 폴더/이 폴더의 .env 파일 (FRED_API_KEY=...).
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

API = "https://api.stlouisfed.org/fred"
HERE = Path(__file__).resolve().parent
PAGE_LIMIT = 100_000          # FRED observations 요청당 최대 행 수
REQUEST_INTERVAL = 0.6        # FRED 한도 분당 120회 → 0.5초 이상 간격
LOOKBACK_DAYS = 400           # 시작일 이전 1년여: 전년 대비 증가율·지연 피처 계산용

# (시리즈 ID, 설명, 방식)
SERIES: list[tuple[str, str, str]] = [
    # 금리
    ("DGS10", "미 국채 10년 수익률", "latest"),
    ("DGS2", "미 국채 2년 수익률", "latest"),
    ("DGS3MO", "미 국채 3개월 수익률", "latest"),
    ("T10Y2Y", "10년-2년 금리차", "latest"),
    ("DFF", "연방기금 실효금리", "latest"),
    ("T10YIE", "10년 기대인플레이션(BEI)", "latest"),
    ("BAA10Y", "Moody's Baa - 10년 국채 스프레드", "latest"),
    # 환율·달러·원자재·변동성
    ("DEXKOUS", "원/달러 환율", "latest"),
    ("DTWEXBGS", "달러지수(Broad)", "latest"),
    ("DCOILWTICO", "WTI 유가", "latest"),
    ("VIXCLS", "VIX", "latest"),
    # 개정되는 거시지표 → 발표 당시 값
    ("CPIAUCSL", "CPI", "vintage"),
    ("CPILFESL", "근원 CPI", "vintage"),
    ("PCEPILFE", "근원 PCE 물가", "vintage"),
    ("UNRATE", "실업률", "vintage"),
    ("PAYEMS", "비농업 고용", "vintage"),
    ("ICSA", "신규 실업수당 청구", "vintage"),
    ("INDPRO", "산업생산", "vintage"),
    ("GDPC1", "실질 GDP", "vintage"),
    ("UMCSENT", "미시간대 소비자심리", "vintage"),
]


def load_api_key() -> str:
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        for env_file in (HERE.parent / ".env", HERE / ".env"):
            if env_file.exists():
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    m = re.match(r"\s*FRED_API_KEY\s*=\s*['\"]?([^'\"\s]+)", line)
                    if m:
                        key = m.group(1)
                        break
            if key:
                break
    if not key:
        sys.exit("FRED_API_KEY가 없습니다. .env.example을 복사해 .env를 만들고 키를 넣으세요.")
    if not re.fullmatch(r"[a-z0-9]{32}", key):
        sys.exit("FRED_API_KEY 형식이 이상합니다 (소문자·숫자 32자여야 함).")
    return key


def http_get_json(url: str) -> dict:
    """GET → JSON. 429·5xx는 최대 5번 재시도."""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 429 or e.code >= 500:
                wait = 2 ** attempt * 5
                print(f"    HTTP {e.code}, {wait}초 후 재시도")
                time.sleep(wait)
                continue
            # 400 등: FRED가 error_message를 JSON으로 줌
            try:
                msg = json.loads(body).get("error_message", body)
            except json.JSONDecodeError:
                msg = body
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except urllib.error.URLError as e:
            wait = 2 ** attempt * 5
            print(f"    연결 오류({e.reason}), {wait}초 후 재시도")
            time.sleep(wait)
    raise RuntimeError("재시도 5번 모두 실패")


def fred(endpoint: str, api_key: str, **params) -> dict:
    query = urllib.parse.urlencode({**params, "api_key": api_key, "file_type": "json"})
    time.sleep(REQUEST_INTERVAL)
    return http_get_json(f"{API}/{endpoint}?{query}")


def to_float(v: str) -> float | None:
    return None if v in (".", "") else float(v)


def fetch_observations(api_key: str, series_id: str, **params) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        page = fred("series/observations", api_key, series_id=series_id,
                    limit=PAGE_LIMIT, offset=offset, sort_order="asc", **params)
        obs = page.get("observations", [])
        rows.extend(obs)
        offset += len(obs)
        if not obs or offset >= int(page.get("count", 0)):
            return rows


def download(api_key: str, series_id: str, desc: str, mode: str,
             start: date, end: date) -> dict:
    obs_start = (start - timedelta(days=LOOKBACK_DAYS)).isoformat()
    meta = fred("series", api_key, series_id=series_id)["seriess"][0]

    if mode == "latest":
        raw = fetch_observations(api_key, series_id,
                                 observation_start=obs_start,
                                 observation_end=end.isoformat())
        observations = [{"date": r["date"], "value": to_float(r["value"])} for r in raw]
        request = {"observation_start": obs_start, "observation_end": end.isoformat()}
    else:
        # realtime_start를 관측 시작일과 같게 잡아야 첫 as_of 시점의 발표일이 잘리지 않는다.
        raw = fetch_observations(api_key, series_id,
                                 observation_start=obs_start,
                                 observation_end=end.isoformat(),
                                 realtime_start=obs_start,
                                 realtime_end=end.isoformat(),   # 종료일 이후의 개정은 받지 않는다
                                 output_type=1)
        observations = [{"date": r["date"], "value": to_float(r["value"]),
                         "realtime_start": r["realtime_start"],
                         "realtime_end": r["realtime_end"]} for r in raw]
        request = {"observation_start": obs_start, "observation_end": end.isoformat(),
                   "realtime_start": obs_start, "realtime_end": end.isoformat(),
                   "output_type": 1}

    return {
        "series_id": series_id,
        "description_ko": desc,
        "mode": mode,
        "source": "FRED" if mode == "latest" else "ALFRED",
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request": request,
        "meta": {k: meta.get(k) for k in (
            "title", "units", "frequency", "seasonal_adjustment",
            "observation_start", "observation_end", "last_updated", "notes")},
        "observations": observations,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="FRED/ALFRED 다운로드")
    p.add_argument("--start", default="2016-07-01", help="기본 2016-07-01 (10년치)")
    p.add_argument("--end", default="2026-06-30", help="기본 2026-06-30 (기획 기준 종료일)")
    p.add_argument("--only", nargs="*", help="받을 시리즈 ID만 지정")
    p.add_argument("--out", default=str(HERE / "data"))
    p.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 받기")
    args = p.parse_args()

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    targets = SERIES
    if args.only:
        wanted = {s.upper() for s in args.only}
        unknown = wanted - {s[0] for s in SERIES}
        if unknown:
            sys.exit(f"목록에 없는 시리즈: {sorted(unknown)} → SERIES에 먼저 추가하세요.")
        targets = [s for s in SERIES if s[0] in wanted]

    api_key = load_api_key()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    failed = []
    for series_id, desc, mode in targets:
        path = out / f"{series_id}.json"
        if path.exists() and not args.force:
            print(f"[건너뜀] {series_id} (이미 있음, --force로 다시 받기)")
            continue
        print(f"[{mode:7}] {series_id} {desc}")
        try:
            data = download(api_key, series_id, desc, mode, start, end)
        except Exception as e:  # 한 시리즈 실패가 전체를 멈추지 않게
            print(f"    실패: {e}")
            failed.append(series_id)
            continue
        obs = data["observations"]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        span = f"{obs[0]['date']} ~ {obs[-1]['date']}" if obs else "데이터 없음"
        print(f"    {len(obs):,}행, {span}")

    if failed:
        print(f"\n실패 {len(failed)}개: {' '.join(failed)}")
        print(f"다시: python fred/download_fred.py --only {' '.join(failed)}")
        sys.exit(1)
    print("\n완료")


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력할 수 없는 문자가 서버 메시지에 섞여도 멈추지 않게
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()
