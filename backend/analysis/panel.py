"""단계 2: 원본 CSV 를 정제 패널(parquet)로 만듭니다. 원본은 읽기만 합니다."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config as cfg

IDX_RENAME = {"BAS_DD": "date", "IDX_NM": "name", "OPNPRC_IDX": "open", "HGPRC_IDX": "high", "LWPRC_IDX": "low",
              "CLSPRC_IDX": "close", "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "MKTCAP": "mktcap"}
STK_RENAME = {"BAS_DD": "date", "MKT_NM": "market", "ISU_CD": "code", "ISU_NM": "name", "TDD_OPNPRC": "open",
              "TDD_HGPRC": "high", "TDD_LWPRC": "low", "TDD_CLSPRC": "close", "FLUC_RT": "chg_rate",
              "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "MKTCAP": "mktcap", "LIST_SHRS": "shares"}
NUM_COLS = ["open", "high", "low", "close", "volume", "value", "mktcap"]


def to_num(values: pd.Series) -> pd.Series:
    """문자열 숫자를 숫자로 바꿉니다. 규칙: 쉼표 제거, 빈 값과 '-' 는 결측."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    cleaned = values.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned.replace({"": np.nan, "-": np.nan, "nan": np.nan, "<NA>": np.nan}), errors="coerce")


def raw_files(dataset: str) -> list:
    """기간이 겹치는 원본 파일 목록."""
    out = []
    for path in sorted(cfg.RAW_DIR.glob(f"{dataset}_*.csv")):
        m = re.search(r"_(\d{8})_(\d{8})\.csv$", path.name)
        if m and m.group(2) >= cfg.START and m.group(1) <= cfg.END:
            out.append(path)
    if not out:
        raise FileNotFoundError(f"{cfg.RAW_DIR} 에 {dataset} CSV 가 없습니다.")
    return out


def build_index_daily() -> pd.DataFrame:
    """지수 3계열(krx, kospi, kosdaq)을 긴 형식 한 표로 합칩니다."""
    frames = []
    for family in ("krx", "kospi", "kosdaq"):
        raw = pd.concat([pd.read_csv(p, dtype=str, encoding="utf-8-sig") for p in raw_files(f"{family}_idx")],
                        ignore_index=True)
        df = raw.rename(columns=IDX_RENAME)[list(IDX_RENAME.values())].copy()
        df["name"] = df["name"].str.strip()
        df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d")
        for col in NUM_COLS:
            df[col] = to_num(df[col])
        df.insert(1, "family", family)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["date"] >= cfg.START) & (out["date"] <= cfg.END)]
    out = out.dropna(subset=["close"])  # 종가가 전 기간 비어 있는 '(외국주포함)' 지수 제거
    out = out.sort_values(["family", "name", "date"]).reset_index(drop=True)
    assert not out.duplicated(["date", "family", "name"]).any(), "지수 날짜 중복"
    return out


def build_stock_daily() -> pd.DataFrame:
    """종목 일별 시세(KOSPI, KOSDAQ)를 긴 형식으로 합치고 거래정지·상장 첫날 표시를 붙입니다."""
    text_cols = {"BAS_DD": str, "ISU_CD": str, "ISU_NM": str, "MKT_NM": str, "SECT_TP_NM": str}
    frames = []
    for dataset in ("kospi_stk", "kosdaq_stk"):
        for path in raw_files(dataset):
            raw = pd.read_csv(path, dtype=text_cols, encoding="utf-8-sig", usecols=list(STK_RENAME))
            frames.append(raw.rename(columns=STK_RENAME))
    df = pd.concat(frames, ignore_index=True)[list(STK_RENAME.values())]
    df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d")
    for col in NUM_COLS + ["chg_rate", "shares"]:
        df[col] = to_num(df[col])
    df = df[(df["date"] >= cfg.START) & (df["date"] <= cfg.END)]
    df = df.sort_values(["market", "code", "date"]).reset_index(drop=True)
    assert not df.duplicated(["date", "code"]).any(), "종목 날짜 중복"
    df["halted"] = df["volume"] == 0  # 거래량 0 = 거래정지(또는 거래 없음)
    df.loc[df["halted"], ["open", "high", "low"]] = np.nan  # 원본에 0 으로 들어 있는 값
    first = df.groupby("code")["date"].transform("min")
    df["first_day"] = (df["date"] == first) & (first > df["date"].min())  # 자료 시작일 이후에 처음 나온 날
    df["market"] = df["market"].astype("category")
    return df


def build_wide(index_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """선정한 지수의 종가 표와 로그수익률 표(행=날짜, 열=지수)를 만듭니다."""
    cols = {}
    for col, (family, name) in cfg.SELECTED.items():
        s = index_daily[(index_daily["family"] == family) & (index_daily["name"] == name)].set_index("date")["close"]
        if s.empty:
            raise KeyError(f"지수를 찾지 못했습니다: {family}/{name}")
        cols[col] = s
    close = pd.DataFrame(cols).sort_index()
    ret = np.log(close).diff()
    return close, ret


def build_macro(dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """채권지수와 VKOSPI 를 주식 거래일에 맞춘 표(수준)와 하루 변화 표를 만듭니다.

    채권지수는 총수익지수·평균 수익률·평균 듀레이션, VKOSPI 는 종가를 씁니다.
    """
    bond = pd.concat([pd.read_csv(p, dtype=str, encoding="utf-8-sig") for p in raw_files("bond_idx")], ignore_index=True)
    bond["date"] = pd.to_datetime(bond["BAS_DD"].str.strip(), format="%Y%m%d")
    bond["grp"] = bond["BND_IDX_GRP_NM"].str.strip()
    assert not bond.duplicated(["date", "grp"]).any(), "채권지수 날짜 중복"
    cols = {}
    for key, grp in cfg.BONDS.items():
        g = bond[bond["grp"] == grp].set_index("date").sort_index()
        if g.empty:
            raise KeyError(f"채권지수를 찾지 못했습니다: {grp}")
        cols[key] = to_num(g["TOT_EARNG_IDX"])
        cols[f"{key} 수익률"] = to_num(g["BND_IDX_AVG_YD"])
        cols[f"{key} 듀레이션"] = to_num(g["AVG_DURATION"])
    use = ["BAS_DD", "IDX_NM", "CLSPRC_IDX"]
    drv = pd.concat([pd.read_csv(p, dtype=str, encoding="utf-8-sig", usecols=use) for p in raw_files("drv_idx")], ignore_index=True)
    n_drv_names = int(drv["IDX_NM"].str.strip().nunique())
    vk = drv[drv["IDX_NM"].str.strip() == cfg.VKOSPI_NAME].copy()
    if vk.empty:
        raise KeyError(f"VKOSPI 를 찾지 못했습니다: {cfg.VKOSPI_NAME}")
    vk["date"] = pd.to_datetime(vk["BAS_DD"].str.strip(), format="%Y%m%d")
    assert not vk.duplicated("date").any(), "VKOSPI 날짜 중복"
    cols["VKOSPI"] = to_num(vk.set_index("date").sort_index()["CLSPRC_IDX"])
    raw = pd.DataFrame(cols).sort_index()
    raw = raw[(raw.index >= cfg.START) & (raw.index <= cfg.END)]
    level = raw.reindex(dates)  # 주식 거래일 기준
    # 하루만 튀었다가 다음 날 제자리로 돌아온 VKOSPI 값은 이상값으로 보고 전날 값으로 바꿉니다(원본 파일은 그대로 둡니다).
    lv = np.log(level["VKOSPI"])
    spike = ((lv - lv.shift(1)).abs() > cfg.VKOSPI_SPIKE_JUMP) & ((lv.shift(-1) - lv.shift(1)).abs() < cfg.VKOSPI_SPIKE_BACK)
    fixed = [{"date": f"{d:%Y-%m-%d}", "before": float(level["VKOSPI"].shift(1)[d]), "value": float(level["VKOSPI"][d]),
              "after": float(level["VKOSPI"].shift(-1)[d])} for d in level.index[spike]]
    level["VKOSPI"] = level["VKOSPI"].mask(spike).ffill()
    change = pd.DataFrame({cfg.VKOSPI_CHG: np.log(level["VKOSPI"]).diff(),
                           **{key: np.log(level[key]).diff() for key in cfg.BONDS}})
    info = {"bond_groups": sorted(bond["grp"].unique()), "bond_rows": int(len(bond)), "drv_rows": int(len(drv)),
            "drv_names": n_drv_names, "raw_days": int(len(raw)), "days_not_in_stock": int((~raw.index.isin(dates)).sum()),
            "vkospi_fixed": fixed,
            "missing": {c: int(level[c].isna().sum()) for c in ["VKOSPI", *cfg.BONDS]},
            "first": {c: f"{level[c].first_valid_index():%Y-%m-%d}" for c in ["VKOSPI", *cfg.BONDS]}}
    return level, change, info


def run() -> dict:
    """단계 2 전체를 실행하고 요약 숫자를 돌려줍니다."""
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx = build_index_daily()
    idx.to_parquet(cfg.OUT_DIR / "index_daily.parquet", index=False)
    stk = build_stock_daily()
    stk.to_parquet(cfg.OUT_DIR / "stock_daily.parquet", index=False)
    close, ret = build_wide(idx)
    close.to_parquet(cfg.OUT_DIR / "index_close_wide.parquet")
    ret.to_parquet(cfg.OUT_DIR / "index_ret_wide.parquet")
    level, change, macro = build_macro(close.index)
    level.to_parquet(cfg.OUT_DIR / "macro_daily.parquet")
    change.to_parquet(cfg.OUT_DIR / "macro_ret_wide.parquet")
    return {
        "macro": macro,
        "n_days": int(close.shape[0]), "first": f"{close.index[0]:%Y-%m-%d}", "last": f"{close.index[-1]:%Y-%m-%d}",
        "index_rows": int(len(idx)), "index_names": int(idx.groupby(["family", "name"]).ngroups),
        "stock_rows": int(len(stk)), "stock_codes": int(stk["code"].nunique()),
        "halted_rows": int(stk["halted"].sum()), "first_day_rows": int(stk["first_day"].sum()),
        "wide_cols": int(close.shape[1]), "wide_missing": int(close.isna().sum().sum()),
    }


if __name__ == "__main__":
    print(run())
