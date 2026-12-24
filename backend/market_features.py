"""KRX 원본 데이터(Open API CSV + 정보데이터시스템 JSON)를 하루 단위 표로 합칩니다.

모든 값은 '그날 장 마감 뒤에 알 수 있는 값'입니다. 예측에 쓸 때는 다음 거래일 이후의
수익률과 짝지어야 미래 정보가 섞이지 않습니다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import DATA_DIR, KRX_DIR

KRX_WEB_DIR = DATA_DIR / "raw" / "krx_web"

# 투자자별 거래실적 열 순서 (정보데이터시스템 화면의 머리글 순서)
INVESTOR_COLS = {
    "TRDVAL1": "금융투자", "TRDVAL2": "보험", "TRDVAL3": "투신", "TRDVAL4": "사모", "TRDVAL5": "은행",
    "TRDVAL6": "기타금융", "TRDVAL7": "연기금 등", "TRDVAL8": "기타법인", "TRDVAL9": "개인",
    "TRDVAL10": "외국인", "TRDVAL11": "기타외국인",
}
INSTITUTION_COLS = ["TRDVAL1", "TRDVAL2", "TRDVAL3", "TRDVAL4", "TRDVAL5", "TRDVAL6", "TRDVAL7"]


def to_num(values: pd.Series) -> pd.Series:
    """쉼표가 든 문자열 숫자를 숫자로 바꿉니다. 빈 값과 '-' 는 NaN 이 됩니다."""
    cleaned = values.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned.replace({"": np.nan, "-": np.nan, "nan": np.nan}), errors="coerce")


def read_krx_csv(name: str, start: str, end: str, usecols: list[str] | None = None) -> pd.DataFrame:
    """raw/krx 의 {name}_{시작}_{끝}.csv 가운데 기간이 겹치는 파일만 읽어 합칩니다."""
    frames = []
    for path in sorted(KRX_DIR.glob(f"{name}_*.csv")):
        m = re.search(r"_(\d{8})_(\d{8})\.csv$", path.name)
        if not m or m.group(2) < start or m.group(1) > end:
            continue
        frames.append(pd.read_csv(path, dtype=str, encoding="utf-8-sig", usecols=usecols))
    if not frames:
        raise FileNotFoundError(f"{KRX_DIR} 에 {name} CSV 가 없습니다 ({start}~{end}).")
    df = pd.concat(frames, ignore_index=True)
    df["BAS_DD"] = df["BAS_DD"].str.strip()
    return df[(df["BAS_DD"] >= start) & (df["BAS_DD"] <= end)].reset_index(drop=True)


def read_web_json(prefix: str) -> pd.DataFrame:
    """raw/krx_web 아래(하위 폴더 포함)에서 이름이 prefix 로 시작하는 JSON 을 모두 읽어 합칩니다."""
    rows: list[dict] = []
    for path in sorted(KRX_WEB_DIR.rglob(f"{prefix}*.json")):
        # 'kospi' 로 찾을 때 'kospi200' 파일이 섞이지 않게 합니다.
        rest = path.stem[len(prefix):]
        if rest and not rest.startswith("_"):
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        for value in body.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                rows.extend(value)
                break
    return pd.DataFrame(rows)


def read_web_daily(prefix: str, start: str, end: str) -> pd.DataFrame:
    """일별 시계열 JSON 을 날짜(YYYYMMDD) 색인의 숫자 표로 돌려줍니다. 파일이 없으면 빈 표."""
    df = read_web_json(prefix)
    if df.empty:
        return df
    df["date"] = df["TRD_DD"].str.replace("/", "", regex=False)
    df = df.drop_duplicates("date").set_index("date").drop(columns=["TRD_DD"]).sort_index()
    df = df.loc[(df.index >= start) & (df.index <= end)]
    return df.apply(to_num)


def index_series(name: str, index_name: str, start: str, end: str) -> pd.DataFrame:
    """지수 CSV 에서 한 지수의 시가·고가·저가·종가·거래량·거래대금·시가총액을 꺼냅니다."""
    df = read_krx_csv(name, start, end)
    df = df[df["IDX_NM"].str.strip() == index_name].drop_duplicates("BAS_DD").set_index("BAS_DD").sort_index()
    out = pd.DataFrame({
        "close": to_num(df["CLSPRC_IDX"]), "open": to_num(df["OPNPRC_IDX"]), "high": to_num(df["HGPRC_IDX"]),
        "low": to_num(df["LWPRC_IDX"]), "volume": to_num(df["ACC_TRDVOL"]), "value": to_num(df["ACC_TRDVAL"]),
        "mktcap": to_num(df["MKTCAP"]),
    })
    out.index.name = "date"
    return out


def stock_breadth(name: str, start: str, end: str) -> pd.DataFrame:
    """종목 일별 시세에서 시장 폭(오른 종목 비율), 종목 간 수익률 흩어짐, 상위 10종목 쏠림을 계산합니다."""
    df = read_krx_csv(name, start, end, usecols=["BAS_DD", "ISU_CD", "FLUC_RT", "MKTCAP", "ACC_TRDVAL"])
    df["ret"] = to_num(df["FLUC_RT"])
    df["cap"] = to_num(df["MKTCAP"])
    g = df.groupby("BAS_DD")
    out = pd.DataFrame({
        "adv_ratio": g["ret"].apply(lambda s: (s > 0).mean()),
        "dispersion": g["ret"].std(),
        "top10_share": g["cap"].apply(lambda s: s.nlargest(10).sum() / s.sum()),
        "n_stocks": g["ret"].size(),
    })
    out.index.name = "date"
    return out


def build_daily_table(start: str, end: str) -> pd.DataFrame:
    """KOSPI 일별 표를 만듭니다. 통계 JSON 이 없는 기간의 통계 열은 NaN 으로 남습니다."""
    px = index_series("kospi_idx", "코스피", start, end)
    out = px.copy()
    out["ret"] = np.log(out["close"]).diff()
    out["range"] = np.log(out["high"] / out["low"])
    out["kosdaq_close"] = index_series("kosdaq_idx", "코스닥", start, end)["close"]
    out["kosdaq_ret"] = np.log(out["kosdaq_close"]).diff()
    out = out.join(stock_breadth("kospi_stk", start, end))

    inv = read_web_daily("investor_daily_kospi_net_value", start, end)
    if not inv.empty:
        out["foreign_net"] = inv["TRDVAL10"] + inv["TRDVAL11"]
        out["inst_net"] = inv[INSTITUTION_COLS].sum(axis=1)
        out["indiv_net"] = inv["TRDVAL9"]
        out["pension_net"] = inv["TRDVAL7"]
        for col in ("foreign_net", "inst_net", "indiv_net", "pension_net"):
            out[col + "_r"] = out[col] / out["value"]  # 거래대금 대비 비율
    val = read_web_daily("index_valuation_daily_kospi", start, end)
    if not val.empty:
        out["per"], out["pbr"], out["div_yield"] = val["WT_PER"], val["WT_STKPRC_NETASST_RTO"], val["DIV_YD"]
    frn = read_web_daily("foreign_holding_daily_kospi", start, end)
    if not frn.empty:
        out["foreign_hold"] = frn["MKTCAP_RTO"]
    sht = read_web_daily("short_investor_daily_kospi_value", start, end)
    if not sht.empty:
        out["short_value"] = sht["STR_CONST_VAL5"]
        out["short_r"] = out["short_value"] / out["value"]
    out.index = pd.to_datetime(out.index, format="%Y%m%d")
    return out


FEATURES = {
    "ret": "당일 수익률", "ret5": "최근 5일 수익률", "vol5": "최근 5일 변동성", "range": "당일 고가-저가 폭",
    "value_chg": "거래대금 변화", "kosdaq_ret": "KOSDAQ 수익률", "adv_ratio": "오른 종목 비율",
    "dispersion": "종목 간 흩어짐", "top10_chg": "상위 10종목 비중 변화", "foreign_net_r": "외국인 순매수 비율",
    "inst_net_r": "기관 순매수 비율", "indiv_net_r": "개인 순매수 비율", "short_r": "공매도 비중",
    "foreign_hold_chg": "외국인 보유 비중 변화", "per_dev": "PER (20일 평균 대비)",
}


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """예측에 쓸 변수를 만듭니다. 모두 그날까지의 값만 사용합니다."""
    d = d.copy()
    d["ret5"] = d["ret"].rolling(5).sum()
    d["vol5"] = d["ret"].rolling(5).std()
    d["value_chg"] = np.log(d["value"] / d["value"].rolling(5).mean().shift(1))
    d["top10_chg"] = d["top10_share"].diff()
    if "foreign_hold" in d:
        d["foreign_hold_chg"] = d["foreign_hold"].diff()
    if "per" in d:
        d["per_dev"] = d["per"] / d["per"].rolling(20, min_periods=5).mean() - 1
    return d
