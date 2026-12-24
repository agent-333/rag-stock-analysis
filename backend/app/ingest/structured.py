"""공유 드라이브 '지수 DATA/raw', 'KRX Data*' 업종 지수, KRX 시장 통계(PER·외국인 비중·공매도)를
series / observations 테이블에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.structured
여러 번 실행해도 안전합니다 (같은 날짜 값은 덮어씀).
"""
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterator

import psycopg

from app.config import DATA_DIR, DATABASE_URL, require

RAW = "지수 DATA/raw"
Row = tuple[str, date, float, date]  # series_key, date, value, available_at

# fred: 미국 장 마감 값 → 한국에서는 다음 날 알 수 있음
FRED_UNIT = {"VIX": "pt", "DXY_BROAD": "pt", "NASDAQ": "pt", "NASDAQ100": "pt", "SP500": "pt",
             "DJIA": "pt", "WTI": "USD/bbl", "UST10Y": "%"}
INVESTORS = {"individual": "개인", "foreigner": "외국인", "institution": "기관", "otherCorporation": "기타법인"}


def _d(s: str) -> date:
    """'20261208', '2026-12-08', '2026/12/08', '2026-12-08T00:00:00+09:00' 을 날짜로 바꿉니다."""
    s = s[:10].replace("-", "").replace("/", "")
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def parse_file(src: str, dataset: str, doc: dict) -> Iterator[tuple[dict, Row]]:
    """원본 JSON 1개를 (시리즈 정보, 관측값) 로 풀어냅니다."""
    fetched = _d(doc["fetched_at"])
    data = doc["data"]

    if src == "fred":
        s = {"series_key": f"fred:{dataset}", "source": "fred", "name": doc["meta"].get("desc", dataset),
             "unit": FRED_UNIT.get(dataset), "freq": "D"}
        for r in data:
            if r["value"] is not None:
                d = _d(r["date"])
                yield s, (s["series_key"], d, float(r["value"]), d + timedelta(days=1))

    elif src == "ecos":
        cycle = doc["meta"]["cycle"]
        s = {"series_key": f"ecos:{dataset}", "source": "ecos", "name": doc["meta"]["desc"],
             "unit": data[0]["UNIT_NAME"] if data else None, "freq": cycle}
        for r in data:
            if r.get("DATA_VALUE") in (None, ""):
                continue
            if cycle == "M":  # 'YYYYMM' → 그 달 1일. 다음 달 5일쯤 발표된다고 봄
                d = date(int(r["TIME"][:4]), int(r["TIME"][4:6]), 1)
                avail = (d + timedelta(days=32)).replace(day=5)
            else:
                d = avail = _d(r["TIME"])
            yield s, (s["series_key"], d, float(r["DATA_VALUE"]), avail)

    elif src == "fsc":  # 금융위 지수 시세: 종가·거래대금
        name = doc["meta"]["idxNm"]
        for field, label, unit in (("clpr", "종가", "pt"), ("trPrc", "거래대금", "원")):
            s = {"series_key": f"fsc:{name}:{field}", "source": "fsc", "name": f"{name} {label}", "unit": unit, "freq": "D"}
            for r in data:
                if r.get(field) not in (None, ""):
                    d = _d(r["basDt"])
                    yield s, (s["series_key"], d, float(r[field]), d)

    elif src == "toss" and dataset.startswith("candles_1d_"):
        sym = dataset.removeprefix("candles_1d_")
        fields = [("closePrice", "종가")] + ([("volume", "거래량")] if not sym.startswith("KR_BOND") else [])
        for field, label in fields:
            s = {"series_key": f"toss:{sym}:{field}", "source": "toss", "name": f"{sym} {label}",
                 "unit": "%" if sym.startswith("KR_BOND") and field == "closePrice" else None, "freq": "D"}
            for r in data:
                d = _d(r["timestamp"])
                if d < fetched:  # 받은 당일 값은 장중 미완성이라 버림
                    yield s, (s["series_key"], d, float(r[field]), d)

    elif src == "toss" and dataset.startswith("investor_1d_"):
        sym = dataset.removeprefix("investor_1d_")
        for who, label in INVESTORS.items():
            s = {"series_key": f"toss:{sym}:{who}_net", "source": "toss", "name": f"{sym} {label} 순매수",
                 "unit": "원", "freq": "D"}
            for r in data:
                d = _d(r["date"])
                inv = r.get(who) or {}
                net = inv.get("netAmount")
                if net is None and "buyAmount" in inv:
                    net = float(inv["buyAmount"]) - float(inv["sellAmount"])
                if net is not None and d < fetched:
                    yield s, (s["series_key"], d, float(net), d)


KRX_IDX = ("kospi_idx", "kosdaq_idx")  # 업종 지수만. 종목별 데이터는 무료 DB 용량 때문에 넣지 않음
KRX_IDX_SINCE = "20260101"  # 업종 지수는 리포트용이라 올해만 (2016년부터 넣으면 약 55MB)


def parse_krx_idx(rows: list[dict]) -> Iterator[tuple[dict, Row]]:
    """KRX 업종 지수 하루치 파일을 종가 시리즈로 풉니다 (한국 장 마감 값이라 당일 공개)."""
    for r in rows:
        if r.get("CLSPRC_IDX") in (None, ""):  # 아직 집계 안 된 값
            continue
        key = f"krx:{r['IDX_CLSS']}:{r['IDX_NM']}:close"
        s = {"series_key": key, "source": "krx", "name": f"{r['IDX_NM']} 종가", "unit": "pt", "freq": "D"}
        d = _d(r["BAS_DD"])
        yield s, (key, d, float(r["CLSPRC_IDX"].replace(",", "")), d)


def collect_krx(data_dir: Path) -> Iterator[tuple[dict, Row]]:
    """드라이브의 'KRX Data*' 폴더들에서 업종 지수 파일을 모두 읽습니다."""
    for name in KRX_IDX:
        for f in sorted(data_dir.glob(f"KRX*/*/_cache/{name}/*.json")):  # 폴더 이름: krx 또는 KRX_API_INDEX
            if f.stem < KRX_IDX_SINCE:
                continue
            doc = json.loads(f.read_text(encoding="utf-8"))
            yield from parse_krx_idx(doc if isinstance(doc, list) else next(v for v in doc.values() if isinstance(v, list)))


# KRX 정보데이터시스템 시장 전체 일별 통계 (KRX_WEB_STATS 폴더). 장 마감 뒤 집계라 당일 공개.
# 파일 예: index_valuation_daily_kospi_2016.json, foreign_holding_daily_kosdaq_2026h2.json,
#          short_investor_daily_kospi_value.json (연도가 없으면 2026년 상반기)
WEB_MARKET = {"kospi": "KOSPI", "kosdaq": "KOSDAQ", "kospi200": "KOSPI200", "kosdaq150": "KOSDAQ150", "krx300": "KRX300"}
WEB_FIELDS = {  # 파일 종류 → {원본 칸: (키 이름, 한글 이름, 단위)}
    "index_valuation_daily": {"WT_PER": ("per", "PER", "배"),
                              "WT_STKPRC_NETASST_RTO": ("pbr", "PBR", "배"),
                              "DIV_YD": ("div_yield", "배당수익률", "%")},
    "foreign_holding_daily": {"MKTCAP_RTO": ("foreign_hold_pct", "외국인 보유 비중(시가총액)", "%")},
    "short_investor_daily": {"STR_CONST_VAL5": ("short_value", "공매도 거래대금 합계", "원")},
}
WEB_FILE = re.compile(r"^(index_valuation_daily|foreign_holding_daily|short_investor_daily)_([a-z0-9]+?)(?:_value)?(?:_\d{4}(?:h2)?)?$")


def parse_krx_web(stem: str, doc: dict) -> Iterator[tuple[dict, Row]]:
    """KRX 시장 통계 파일 하나를 시리즈로 풉니다. 모르는 파일(종목별, 공매도 수량 등)은 건너뜁니다."""
    m = WEB_FILE.match(stem)
    if not m or m[2] not in WEB_MARKET:
        return
    mkt = WEB_MARKET[m[2]]
    rows = next(v for v in doc.values() if isinstance(v, list))
    for col, (name, label, unit) in WEB_FIELDS[m[1]].items():
        key = f"krx:{mkt}:{name}"
        s = {"series_key": key, "source": "krx", "name": f"{mkt} {label}", "unit": unit, "freq": "D"}
        for r in rows:
            v = (r.get(col) or "").replace(",", "")
            if not v or v == "-":
                continue
            d = _d(r["TRD_DD"])
            yield s, (key, d, float(v), d)


def collect_krx_web(data_dir: Path) -> Iterator[tuple[dict, Row]]:
    """'KRX Data*/KRX_WEB_STATS*' 폴더(하위 폴더 포함)의 시장 통계를 모두 읽습니다."""
    for f in sorted(data_dir.glob("KRX*/KRX_WEB_STATS*/**/*.json")):
        if WEB_FILE.match(f.stem):
            yield from parse_krx_web(f.stem, json.loads(f.read_text(encoding="utf-8")))


def collect(raw_dir: Path) -> tuple[dict[str, dict], dict[tuple[str, date], Row]]:
    """raw 폴더 전체를 읽어 시리즈와 관측값을 모읍니다. 같은 날짜는 나중 파일 값이 이깁니다."""
    series: dict[str, dict] = {}
    obs: dict[tuple[str, date], Row] = {}
    for f in sorted(raw_dir.glob("*/*/*.json")):
        src, dataset = f.parts[-3], f.parts[-2]
        for s, row in parse_file(src, dataset, json.loads(f.read_text(encoding="utf-8"))):
            series[s["series_key"]] = s
            obs[(row[0], row[1])] = row
    return series, obs


def collect_toss_since(data_dir: Path) -> Iterator[tuple[dict, Row]]:
    """'toss_since_*' 폴더 (정헌 님 토스 추가분)를 읽습니다. 받은 시각 칸 이름만 exported_at 으로 다릅니다."""
    for f in sorted(data_dir.glob("toss_since_*/*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        yield from parse_file("toss", f.stem, {**doc, "fetched_at": doc["exported_at"]})


def load(series: dict[str, dict], obs: dict[tuple[str, date], Row]) -> None:
    """시리즈와 관측값을 DB 에 넣습니다 (COPY 로 임시 테이블에 올린 뒤 한 번에 덮어쓰기)."""
    with psycopg.connect(DATABASE_URL) as conn:
        conn.cursor().executemany(
            """insert into series (series_key, source, name, unit, freq)
               values (%(series_key)s, %(source)s, %(name)s, %(unit)s, %(freq)s)
               on conflict (series_key) do update set source = excluded.source, name = excluded.name,
                 unit = excluded.unit, freq = excluded.freq""",
            list(series.values()))
        conn.execute("create temp table tmp_obs (like observations) on commit drop")
        with conn.cursor().copy("copy tmp_obs (series_key, date, value, available_at) from stdin") as cp:
            for row in obs.values():
                cp.write_row(row)
        conn.execute("""insert into observations select * from tmp_obs
                        on conflict (series_key, date) do update
                        set value = excluded.value, available_at = excluded.available_at""")


def main() -> None:
    """지수 DATA 를 읽어 DB 에 넣고 시리즈별 기간을 보여 줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    raw_dir = DATA_DIR / RAW
    if not raw_dir.is_dir():
        raise SystemExit(f"'{RAW}' 폴더가 DATA_DIR 안에 없습니다.")
    series, obs = collect(raw_dir)
    for s, row in (*collect_krx(DATA_DIR), *collect_krx_web(DATA_DIR), *collect_toss_since(DATA_DIR)):
        series[s["series_key"]] = s
        obs[(row[0], row[1])] = row
    load(series, obs)
    span: dict[str, list[date]] = {}
    for key, d, _, _ in obs.values():
        span.setdefault(key, []).append(d)
    for key in sorted(span):
        ds = span[key]
        print(f"{key:40s} {min(ds)} ~ {max(ds)}  {len(ds):5d}개")
    print(f"완료: 시리즈 {len(series)}개, 값 {len(obs)}개 ({datetime.now():%H:%M})")


if __name__ == "__main__":
    main()
