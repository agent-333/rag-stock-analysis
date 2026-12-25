"""물가·고용·전기·가스·원자재·환율 자료를 공개 출처에서 받아 (DATA_DIR)/raw/macro_extra 에 저장합니다.

실행: python backend/macro_collect.py            (이미 받은 파일은 건너뜁니다. 다시 받으려면 --force)

출처 (모두 로그인·인증키가 필요 없습니다)
- yahoo/    : Yahoo Finance 일별 가격 (원자재 선물, 환율, 해외 관련 ETF·종목)
- dbnomics/ : DBnomics 가 다시 제공하는 OECD 자료 (한국 소비자물가 세부 항목, 고용, 생산, 소매판매, 심리, 수출입)
- ecos/     : 한국은행 ECOS 공식 체험용 주소. 한 번에 10행까지만 주므로 최근 10개월 값만 받아 OECD 자료 뒤를 잇습니다.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

from data_paths import DATA_DIR

OUT = DATA_DIR / "raw" / "macro_extra"
START, END = "2015-01-01", "2026-12-11"
YAHOO = {
    "WTI 원유": "CL=F", "브렌트유": "BZ=F", "천연가스(미국)": "NG=F", "천연가스(유럽 TTF)": "TTF=F", "LNG(아시아 JKM)": "JKM=F", "휘발유": "RB=F",
    "경유·난방유": "HO=F", "석탄(유럽 API2)": "MTF=F", "금": "GC=F", "은": "SI=F", "백금": "PL=F", "팔라듐": "PA=F", "구리": "HG=F", "알루미늄": "ALI=F",
    "철광석": "TIO=F", "밀": "ZW=F", "옥수수": "ZC=F", "대두": "ZS=F", "커피": "KC=F", "설탕": "SB=F", "면화": "CT=F",
    "원달러": "KRW=X", "원엔": "JPYKRW=X", "원유로": "EURKRW=X", "달러위안": "CNY=X", "달러엔": "JPY=X",
    "리튬·배터리 ETF": "LIT", "우라늄 ETF": "URA", "희토류 ETF": "REMX", "철강 ETF": "SLX", "에너지 ETF": "XLE", "전력 ETF": "XLU", "반도체 ETF": "SMH",
    "방산 ETF": "ITA", "전력망 ETF": "GRID", "태양광 ETF": "TAN", "건화물 운임 ETF": "BDRY",
    "엔비디아": "NVDA", "마이크론": "MU", "TSMC": "TSM", "ASML": "ASML", "어플라이드": "AMAT", "테슬라": "TSLA", "이튼": "ETN", "S&P 500": "^GSPC",
}
DBN = {  # 이름 -> (OECD 자료 묶음, 고를 조건)
    "cpi": ("DSD_PRICES@DF_PRICES_ALL", {"REF_AREA": ["KOR"], "FREQ": ["M"], "UNIT_MEASURE": ["IX"]}),
    "kei": ("DSD_KEI@DF_KEI", {"REF_AREA": ["KOR"], "FREQ": ["M"]}),
    "labour": ("DSD_LFS@DF_IALFS_INDIC", {"REF_AREA": ["KOR"], "FREQ": ["M"], "ADJUSTMENT": ["Y"]}),
    "labour_raw": ("DSD_LFS@DF_IALFS_INDIC", {"REF_AREA": ["KOR"], "FREQ": ["M"], "ADJUSTMENT": ["N"]}),
    "business": ("DSD_STES@DF_BTS", {"REF_AREA": ["KOR"], "FREQ": ["M"]}),
    "consumer": ("DSD_STES@DF_CS", {"REF_AREA": ["KOR"], "FREQ": ["M"]}),
    "trade": ("DSD_IMTS@DF_IMTS", {"REF_AREA": ["KOR"], "FREQ": ["M"]}),
}
ECOS = {  # 이름 -> (통계표, 항목)
    "cpi_total": ("901Y009", "0"), "cpi_food": ("901Y009", "A"), "cpi_housing_energy": ("901Y009", "D"), "cpi_transport": ("901Y009", "G"),
    "cpi_dining": ("901Y009", "K"), "cpi_d05": ("901Y009", "D05"), "cpi_d04": ("901Y009", "D04"), "cpi_g02": ("901Y009", "G02"),
    "living_total": ("901Y010", "00"), "living_22": ("901Y010", "22"), "living_goods": ("901Y010", "21"),
    "unemp": ("901Y027", "I61BC/I28A"), "unemp_sa": ("901Y027", "I61BC/I28B"), "employed": ("901Y027", "I61BA/I28A"), "employed_sa": ("901Y027", "I61BA/I28B"),
    "export": ("901Y118", "T002"), "import": ("901Y118", "T004"), "ppi": ("404Y014", "*AA"), "csi": ("511Y002", "FME/99988"),
}
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0"


def get(url: str, params: dict | None = None) -> dict:
    """JSON 을 받습니다. 일시적인 실패는 두 번까지 다시 시도합니다."""
    for i in range(3):
        try:
            r = S.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == 2:
                raise
            time.sleep(3 * (i + 1))
    return {}


def save(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")


def yahoo(name: str, symbol: str) -> dict:
    p1, p2 = (int(pd.Timestamp(d, tz="UTC").timestamp()) for d in (START, pd.Timestamp(END) + pd.Timedelta(days=1)))
    j = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", {"period1": p1, "period2": p2, "interval": "1d"})["chart"]["result"][0]
    tz = j["meta"]["exchangeTimezoneName"]
    days = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(tz).strftime("%Y-%m-%d")
    close = j["indicators"]["quote"][0]["close"]
    adj = j["indicators"].get("adjclose", [{}])[0].get("adjclose", close)
    rows = [{"date": d, "close": c, "adj_close": a} for d, c, a in zip(days, close, adj) if c is not None and d <= END]
    return {"name": name, "symbol": symbol, "source": "Yahoo Finance", "exchange_timezone": tz, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="거시·원자재 자료 받기")
    ap.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 받습니다")
    force = ap.parse_args().force
    jobs = [(OUT / "yahoo" / f"{s.replace('=', '_').replace('^', '_')}.json", lambda n=n, s=s: yahoo(n, s)) for n, s in YAHOO.items()]
    jobs += [(OUT / "dbnomics" / f"{n}.json", lambda d=d, q=q: get(f"https://api.db.nomics.world/v22/series/OECD/{d}", {
        "dimensions": json.dumps(q), "observations": 1, "limit": 1000})) for n, (d, q) in DBN.items()]
    jobs += [(OUT / "ecos" / f"{n}.json", lambda t=t, i=i: get(f"https://ecos.bok.or.kr/api/StatisticSearch/sample/json/kr/1/10/{t}/M/202602/202611/{i}"))
             for n, (t, i) in ECOS.items()]
    for path, fn in jobs:
        if path.exists() and not force:
            continue
        try:
            save(path, fn())
        except Exception as e:  # 하나가 실패해도 나머지는 계속 받습니다
            print("실패:", path.name, repr(e)[:120], flush=True)
        time.sleep(.3)
    files = [p for p in OUT.rglob("*.json")]
    print(f"저장: {OUT} (파일 {len(files)}개, {sum(p.stat().st_size for p in files) / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
