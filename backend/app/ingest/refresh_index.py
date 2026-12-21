"""'지수 DATA' 중 한국은행(ECOS)·미국 연준(FRED) 값을 공식 API 로, 해외 지수·선물 17개를 Yahoo 로 이어 받아,
코스피·코스닥 투자자별(외국인·기관·개인) 순매수를 한국투자증권 Open API 로 이어 받아,
드라이브에 원본을 남기고 DB 에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.refresh_index
backend/.env 에 ECOS_API_KEY, FRED_API_KEY 가 필요합니다 (둘 다 무료 발급). 없는 쪽은 건너뜁니다.
한투는 KIS_APP_KEY, KIS_APP_SECRET 이 필요합니다 (한투 계좌 + KIS Developers 신청). 없으면 건너뜁니다.
Yahoo 는 키가 필요 없고, DB 에 이미 있는 yf: 시리즈(정헌 님 yfinance 자료)를 yfinance 가 쓰는 주소로 직접 받습니다.
받을 항목과 통계 코드는 드라이브의 기존 원본 파일(meta)을 그대로 따릅니다. 여러 번 실행해도 안전합니다 (같은 날짜는 덮어씀).
"""
import json
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import psycopg

from app.config import DATA_DIR, DATABASE_URL, require
from app.ingest.news import KST
from app.ingest.structured import RAW, load, parse_file
from app.ingest.us_market import parse_yf

OVERLAP = timedelta(days=10)  # 지난번 끝 날짜보다 조금 앞부터 받아 늦게 고쳐진 값도 덮어씀


def _get_json(url: str, params: dict | None = None) -> dict:
    """키가 든 주소가 오류 메시지에 찍히지 않게 감쌉니다."""
    try:
        r = httpx.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        raise SystemExit(f"API 요청 실패 ({type(e).__name__}). 키와 인터넷 연결을 확인해 주세요.") from None


def fetch_ecos(key: str, meta: dict, start: date, end: date) -> list[dict]:
    """ECOS 통계 1개 (항목 여러 개면 모두)."""
    fmt = "%Y%m%d" if meta["cycle"] == "D" else "%Y%m"
    rows = []
    for item in meta["items"]:
        body = _get_json(f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/10000/"
                         f"{meta['stat']}/{meta['cycle']}/{start.strftime(fmt)}/{end.strftime(fmt)}/{item}")
        if "StatisticSearch" in body:
            rows += body["StatisticSearch"]["row"]
        elif body.get("RESULT", {}).get("CODE") != "INFO-200":  # INFO-200 = 그 기간 자료 없음
            raise SystemExit(f"ECOS 오류 ({meta['desc']}): {body.get('RESULT', {}).get('MESSAGE')}")
    return rows


def fetch_fred(key: str, meta: dict, start: date) -> list[dict]:
    """FRED 시리즈 1개 → 기존 원본과 같은 {'date', 'value'} 목록 ('.' = 값 없음)."""
    body = _get_json("https://api.stlouisfed.org/fred/series/observations",
                     {"series_id": meta["id"], "api_key": key, "file_type": "json", "observation_start": start.isoformat()})
    return [{"date": o["date"], "value": None if o["value"] == "." else float(o["value"])} for o in body["observations"]]


def yahoo_rows(chart: dict, now: float) -> tuple[str, list[dict]]:
    """Yahoo 차트 응답 → (거래소 시간대, [{date, close}]). 아직 장중인 마지막 봉은 종가가 아니라서 뺍니다."""
    res = chart["chart"]["result"][0]
    tz, quote = res["meta"]["exchangeTimezoneName"], res["indicators"]["quote"][0]["close"]
    session = res["meta"]["currentTradingPeriod"]["regular"]  # 진행 중이거나 다음에 열릴 장
    return tz, [{"date": datetime.fromtimestamp(t, ZoneInfo(tz)).date().isoformat(), "close": c}
                for t, c in zip(res.get("timestamp") or [], quote)
                if c is not None and not (session["start"] <= t and now < session["end"])]


def refresh_yahoo() -> tuple[dict, dict]:
    """DB 의 yf: 시리즈마다 최근 1개월 종가를 받아 원본 파일로 남기고, 시리즈·관측값을 돌려줍니다."""
    with psycopg.connect(DATABASE_URL) as conn:
        names = dict(conn.execute("select series_key, name from series where source = 'yfinance'").fetchall())
    series, obs, now = {}, {}, datetime.now(KST)
    for key, name in sorted(names.items()):
        ticker = key.split(":")[1]
        try:
            r = httpx.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                          params={"range": "1mo", "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            tz, rows = yahoo_rows(r.json(), now.timestamp())
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as e:
            print(f"yahoo:{ticker} 실패 ({type(e).__name__}), 건너뜀")
            continue
        doc = {"ticker": ticker, "description": name.removesuffix(" 종가"), "exchange_timezone": tz,
               "fetched_at": now.isoformat(timespec="seconds"), "rows": rows}
        folder = DATA_DIR / RAW / "yahoo" / ticker
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{now:%Y%m%d_%H%M%S}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        for s, row in parse_yf(doc):
            series[s["series_key"]] = s
            obs[(row[0], row[1])] = row
        print(f"yahoo:{ticker} {len(rows)}건", flush=True)
    return series, obs


KIS = "https://openapi.koreainvestment.com:9443"
KIS_MARKETS = {"KOSPI": ("0001", "KSP"), "KOSDAQ": ("1001", "KSQ")}  # 업종코드, 시장코드 (공식 예제 기준)
KIS_WHO = {"foreigner": ("frgn", "외국인"), "institution": ("orgn", "기관"), "individual": ("prsn", "개인")}
KIS_UNIT = 1_000_000  # shortcut: 거래대금이 백만원 단위라고 봄, 키가 나오면 토스 값(12/09 이전)과 겹치는 날로 확인
TOKEN_FILE = Path.home() / ".cache" / "rag_stock_kis_token.json"


def kis_rows(output: list[dict], market: str, today: date, after_close: bool) -> tuple[dict, dict]:
    """한투 '시장별 투자자매매동향(일별)' 응답 → 토스와 같은 모양의 순매수 시리즈(원). 오늘 값은 장 끝난 뒤만."""
    series, obs = {}, {}
    for who, (code, label) in KIS_WHO.items():
        s = {"series_key": f"kis:{market}:{who}_net", "source": "kis", "name": f"{market} {label} 순매수",
             "unit": "원", "freq": "D"}
        for r in output:
            v, d = r.get(f"{code}_ntby_tr_pbmn"), r.get("stck_bsop_date")
            if v in (None, "") or not d:
                continue
            day = datetime.strptime(d, "%Y%m%d").date()
            if day < today or after_close:
                series[s["series_key"]] = s
                obs[(s["series_key"], day)] = (s["series_key"], day, float(v) * KIS_UNIT, day)
    return series, obs


def kis_token(app: str, secret: str) -> str:
    """한투 접근 토큰. 하루 유효하고 발급할 때마다 알림톡이 가서, 파일에 두고 다시 씁니다."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if TOKEN_FILE.exists() and (t := json.loads(TOKEN_FILE.read_text()))["expires"] > now:
        return t["token"]
    r = httpx.post(f"{KIS}/oauth2/tokenP", json={"grant_type": "client_credentials", "appkey": app, "appsecret": secret},
                   timeout=30)
    r.raise_for_status()
    j = r.json()
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(json.dumps({"token": j["access_token"], "expires": j["access_token_token_expired"]}))
    TOKEN_FILE.chmod(0o600)
    return j["access_token"]


def refresh_kis(app: str, secret: str, today: date) -> tuple[dict, dict]:
    """최근 2주 평일마다 코스피·코스닥 투자자별 순매수를 받아 원본 파일로 남기고, 시리즈·관측값을 돌려줍니다."""
    try:
        token = kis_token(app, secret)
    except (httpx.HTTPError, KeyError) as e:
        print(f"한투 토큰 발급 실패 ({type(e).__name__}). 앱키·시크릿을 확인해 주세요.")
        return {}, {}
    headers = {"authorization": f"Bearer {token}", "appkey": app, "appsecret": secret,
               "tr_id": "FHPTJ04040000", "custtype": "P", "content-type": "application/json; charset=utf-8"}
    now = datetime.now(KST)
    days = [today - timedelta(n) for n in range(14) if (today - timedelta(n)).weekday() < 5]
    series, obs = {}, {}
    for market, (code, mk) in KIS_MARKETS.items():
        out = []
        for d in days:
            r = httpx.get(f"{KIS}/uapi/domestic-stock/v1/quotations/inquire-investor-daily-by-market", headers=headers,
                          params={"FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_ISCD": code, "FID_INPUT_DATE_1": f"{d:%Y%m%d}",
                                  "FID_INPUT_ISCD_1": mk, "FID_INPUT_DATE_2": f"{d:%Y%m%d}", "FID_INPUT_ISCD_2": code},
                          timeout=30)
            j = r.json() if r.status_code == 200 else {}
            if j.get("rt_cd") != "0":
                print(f"한투 {market} {d} 실패: {j.get('msg1') or r.status_code}")
                continue
            out += j.get("output") or []
            time.sleep(0.1)  # 초당 호출 제한
        folder = DATA_DIR / RAW / "kis" / f"investor_1d_{market}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{now:%Y%m%d_%H%M%S}.json").write_text(
            json.dumps({"source": "kis", "market": market, "fetched_at": now.isoformat(timespec="seconds"), "output": out},
                       ensure_ascii=False), encoding="utf-8")
        s, o = kis_rows(out, market, today, after_close=now.hour >= 16)
        series |= s
        obs |= o
        print(f"한투 {market}: {len({k[1] for k in o})}일", flush=True)
    return series, obs


def refresh(src: str, key: str, today: date) -> tuple[dict, dict]:
    """src 폴더의 항목마다 새 값을 받아 원본 파일로 저장하고, 시리즈·관측값을 돌려줍니다."""
    series, obs = {}, {}
    for folder in sorted((DATA_DIR / RAW / src).iterdir()):
        files = sorted(folder.glob("*.json"))
        if not files:
            continue
        meta = json.loads(files[-1].read_text(encoding="utf-8"))["meta"]
        start = datetime.strptime(meta["end"], "%Y%m%d").date() - OVERLAP
        data = fetch_ecos(key, meta, start, today) if src == "ecos" else fetch_fred(key, meta, start)
        now = datetime.now(KST)
        doc = {"source": src, "dataset": folder.name, "fetched_at": now.isoformat(timespec="seconds"),
               "meta": {**meta, "start": f"{start:%Y%m%d}", "end": f"{today:%Y%m%d}"}, "count": len(data), "data": data}
        (folder / f"{now:%Y%m%d_%H%M%S}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        for s, row in parse_file(src, folder.name, doc):
            series[s["series_key"]] = s
            obs[(row[0], row[1])] = row
        print(f"{src}:{folder.name} {len(data)}건", flush=True)
    return series, obs


def main() -> None:
    require("DATABASE_URL", DATABASE_URL)
    require("DATA_DIR", DATA_DIR)
    today = datetime.now(KST).date()
    for src, env in (("ecos", "ECOS_API_KEY"), ("fred", "FRED_API_KEY")):
        if not (key := os.getenv(env)):
            print(f"{env} 가 backend/.env 에 없어 {src} 는 건너뜁니다.")
            continue
        series, obs = refresh(src, key, today)
        load(series, obs)
        print(f"{src} 완료: 시리즈 {len(series)}개, 값 {len(obs)}개 (마지막 날짜 {max((r[1] for r in obs.values()), default='-')})")
    if (app := os.getenv("KIS_APP_KEY")) and (secret := os.getenv("KIS_APP_SECRET")):
        series, obs = refresh_kis(app, secret, today)
        load(series, obs)
        print(f"한투 완료: 값 {len(obs)}개")
    else:
        print("KIS_APP_KEY / KIS_APP_SECRET 이 backend/.env 에 없어 외국인·기관 매매는 건너뜁니다.")
    series, obs = refresh_yahoo()
    load(series, obs)
    print(f"yahoo 완료: 시리즈 {len(series)}개, 값 {len(obs)}개 (마지막 날짜 {max((r[1] for r in obs.values()), default='-')})")


if __name__ == "__main__":
    main()
