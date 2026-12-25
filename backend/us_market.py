"""미국 시장 자료(4팀 미국데이터)에서 NASDAQ 분석용 하루 단위 표를 만듭니다.

실행: python backend/us_market.py            (종목 자료까지 읽어 시장 폭도 만듭니다. 처음 한 번은 몇 분 걸립니다)
      python backend/us_market.py --no-breadth
입력: (DATA_DIR)/raw/4팀_미국데이터, 4팀_미국데이터_추가분_1209   (원본은 읽기만 합니다)
결과: (DATA_DIR)/processed/nasdaq_daily_2016_2026.csv, nasdaq_breadth.parquet

모든 값은 그날 미국 장이 끝난 뒤에 알 수 있는 값입니다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import DATA_DIR, PROCESSED_DIR

US_MAIN = DATA_DIR / "raw" / "4팀_미국데이터"
US_ADD = DATA_DIR / "raw" / "4팀_미국데이터_추가분_1209"   # 지수·FRED 를 2026-12-09 까지 다시 받은 것 (본 자료를 통째로 대체)
DAILY_CSV = PROCESSED_DIR / "nasdaq_daily_2016_2026.csv"
BREADTH_FILE = PROCESSED_DIR / "nasdaq_breadth.parquet"
START, END = "2016-01-01", "2026-12-09"                     # 미국 자료가 있는 마지막 날 (지수·FRED 추가분)

# 원본 7종: (번호, 이름, 출처, 원본 파일, 대표 열)
SOURCES = [
    ("01", "NASDAQ 종합지수 일별 시세", "Yahoo Finance", "yfinance/market/_IXIC.json", "close"),
    ("02", "다른 미국 지수 (S&P 500, 러셀 2000, 반도체)", "Yahoo Finance", "yfinance/market/_GSPC.json 외", "rut_close"),
    ("03", "Nasdaq 상장 종목 일별 시세", "Yahoo Finance", "yfinance/data/stocks/*.json", "adv_ratio"),
    ("04", "변동성 지수 VIX", "FRED", "fred/VIXCLS.json", "vix"),
    ("05", "미국 국채 금리와 기준금리", "FRED", "fred/DGS10.json 외", "dgs10"),
    ("06", "신용 스프레드와 달러 인덱스", "FRED, Yahoo Finance", "fred/BAA10Y.json, market/DX-Y.NYB.json", "baa10y"),
    ("07", "원자재 (금, 구리, WTI)", "Yahoo Finance, FRED", "market/GC_F.json 외", "gold"),
]
# 이후 수익률과의 관계를 볼 변수: 이름 -> 설명
FEATURES = {
    "ret": "NASDAQ 수익률", "ret5": "NASDAQ 5일 수익률", "vol5": "NASDAQ 5일 변동성", "range": "하루 고가-저가 폭",
    "spx_ret": "S&P 500 수익률", "rut_ret": "러셀 2000 수익률", "sox_ret": "반도체 지수 수익률", "rut_rel": "러셀 2000 − NASDAQ",
    "vix_chg": "VIX 변화율", "vix_dev": "VIX (20일 평균 대비)", "dgs10_chg": "10년 금리 변화", "t10y2y": "10년−2년 금리차",
    "baa_chg": "Baa 스프레드 변화", "dxy_ret": "달러 인덱스 수익률", "gold_ret": "금 수익률",
}


def market_file(name: str) -> Path:
    """지수·선물 파일 위치. 추가분에 있으면 그것을 씁니다."""
    add = US_ADD / "yfinance" / "market" / name
    return add if add.exists() else US_MAIN / "yfinance" / "data" / "market" / name


def read_market(name: str) -> pd.DataFrame:
    rows = json.loads(market_file(name).read_text(encoding="utf-8"))["rows"]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def read_fred(series: str) -> pd.Series:
    """FRED 일별 지표(시장 가격이라 개정이 없는 것)를 읽습니다. 값이 없는 날은 빈 값입니다."""
    add = US_ADD / "fred" / f"{series}.json"
    path = add if add.exists() else US_MAIN / "fred" / "data" / f"{series}.json"
    obs = json.loads(path.read_text(encoding="utf-8"))["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs}, dtype=float)
    return s.sort_index()


def build_daily_table() -> pd.DataFrame:
    """NASDAQ 거래일을 기준으로 지수·금리·원자재를 한 표로 모읍니다."""
    ix = read_market("_IXIC.json")
    out = ix[["open", "high", "low", "close", "volume"]].copy()
    out["ret"] = np.log(out["close"]).diff()
    out["range"] = (out["high"] - out["low"]) / out["close"]
    for key, name in (("spx", "_GSPC.json"), ("rut", "_RUT.json"), ("sox", "_SOX.json"), ("dji", "_DJI.json")):
        close = read_market(name)["close"].reindex(out.index)
        out[f"{key}_close"] = close
        out[f"{key}_ret"] = np.log(close).diff()
    # 시장에서 거래되는 값: 금·구리 선물, 달러 인덱스. 휴일로 빈 날은 직전 값으로 채웁니다(최대 5일).
    for key, name in (("gold", "GC_F.json"), ("copper", "HG_F.json"), ("dxy", "DX-Y.NYB.json")):
        close = read_market(name)["close"].reindex(out.index).ffill(limit=5)
        out[key] = close
        out[f"{key}_ret"] = np.log(close).diff()
    for key, series in (("vix", "VIXCLS"), ("dgs10", "DGS10"), ("dgs2", "DGS2"), ("dgs3mo", "DGS3MO"), ("t10y2y", "T10Y2Y"),
                        ("dff", "DFF"), ("t10yie", "T10YIE"), ("baa10y", "BAA10Y"), ("wti", "DCOILWTICO")):
        out[key] = read_fred(series).reindex(out.index).ffill(limit=5)
    return out.loc[START:END]


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """그날까지의 값만으로 만든 변수를 붙입니다."""
    d = d.copy()
    d["ret5"] = d["ret"].rolling(5).sum()
    d["vol5"] = d["ret"].rolling(5).std()
    d["rut_rel"] = d["rut_ret"] - d["ret"]
    d["sox_rel"] = d["sox_ret"] - d["ret"]
    d["vix_chg"] = np.log(d["vix"]).diff()
    d["vix_dev"] = d["vix"] / d["vix"].rolling(20).mean() - 1
    d["dgs10_chg"] = d["dgs10"].diff()
    d["dgs2_chg"] = d["dgs2"].diff()
    d["baa_chg"] = d["baa10y"].diff()
    d["wti_ret"] = np.log(d["wti"].where(d["wti"] > 0)).diff()   # 2020-04-20 은 유가가 음수였습니다
    return d


def nasdaq_tickers() -> list[str]:
    """SEC 등록 티커 중 Nasdaq 상장 종목."""
    u = json.loads((US_MAIN / "universe" / "us_tickers.json").read_text(encoding="utf-8"))
    return sorted({t["ticker"] for t in u["tickers"] if t.get("exchange") == "Nasdaq"})


def build_breadth(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Nasdaq 상장 종목의 하루 수익률로 '오른 종목 비율'을 만듭니다.

    주의: 종목 목록이 2026-12 기준 상장 회사라서 그 전에 상장폐지된 회사는 빠져 있습니다(생존 편향).
    종목 자료는 2026-06-30 까지만 있습니다.
    """
    folder = US_MAIN / "yfinance" / "data" / "stocks"
    n = len(dates)
    up, count, total, total_sq = (np.zeros(n) for _ in range(4))
    used = 0
    for ticker in nasdaq_tickers():
        path = folder / f"{ticker}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        if len(rows) < 2:
            continue
        df = pd.DataFrame(rows, columns=["date", "adj_close", "volume"])
        price = pd.Series(df["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]))
        ret = price.pct_change()
        ok = ret.notna() & np.isfinite(ret) & (df["volume"].to_numpy(dtype=float) > 0) & (ret.abs() < 5)
        ret = ret[ok.to_numpy()]
        pos = dates.get_indexer(ret.index)
        keep = pos >= 0
        pos, r = pos[keep], ret.to_numpy()[keep]
        np.add.at(up, pos, r > 0)
        np.add.at(count, pos, 1)
        np.add.at(total, pos, r)
        np.add.at(total_sq, pos, r * r)
        used += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        out = pd.DataFrame({"n_stocks": count, "adv_ratio": up / count, "mean_ret": mean,
                            "dispersion": np.sqrt(np.maximum(total_sq / count - mean ** 2, 0))}, index=dates)
    out = out[out.n_stocks > 0]
    out.attrs["n_files"] = used
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="NASDAQ 분석용 하루 단위 표 만들기")
    parser.add_argument("--no-breadth", action="store_true", help="종목 자료(시장 폭)는 건너뜁니다")
    args = parser.parse_args()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily = add_features(build_daily_table())
    if not args.no_breadth:
        breadth = build_breadth(daily.index)
        breadth.to_parquet(BREADTH_FILE)
        print(f"저장: {BREADTH_FILE} ({len(breadth):,}일, 종목 파일 {breadth.attrs['n_files']:,}개, {breadth.index[0]:%Y-%m-%d} ~ {breadth.index[-1]:%Y-%m-%d})")
    if BREADTH_FILE.exists():
        daily["adv_ratio"] = pd.read_parquet(BREADTH_FILE)["adv_ratio"].reindex(daily.index)
        daily["n_stocks"] = pd.read_parquet(BREADTH_FILE)["n_stocks"].reindex(daily.index)
    daily.index.name = "date"
    daily.to_csv(DAILY_CSV, encoding="utf-8-sig")
    print(f"저장: {DAILY_CSV} ({len(daily):,}일, {daily.index[0]:%Y-%m-%d} ~ {daily.index[-1]:%Y-%m-%d}, 열 {daily.shape[1]}개)")
    print("빈 값이 있는 열:", {c: int(v) for c, v in daily.isna().sum().items() if v})


if __name__ == "__main__":
    main()
