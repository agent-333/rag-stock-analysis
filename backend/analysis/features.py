"""단계 3: 모델 입력용 2차 가공 변수와 예측 레이블을 만듭니다.

모든 변수는 날짜 t 의 장 마감 뒤에 알 수 있는 값만 씁니다(rolling 은 과거 창만 사용).
레이블(미래 수익률)은 labels.parquet 에 따로 저장하고 변수 파일에는 넣지 않습니다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

import config as cfg

ANNUAL = np.sqrt(cfg.TRADING_DAYS)


def load_wide() -> tuple[pd.DataFrame, pd.DataFrame]:
    """선정 지수의 종가 표와 로그수익률 표를 읽습니다."""
    return (pd.read_parquet(cfg.OUT_DIR / "index_close_wide.parquet"),
            pd.read_parquet(cfg.OUT_DIR / "index_ret_wide.parquet"))


def selected_ohlc() -> dict[str, pd.DataFrame]:
    """선정 지수별 시가·고가·저가·종가·거래대금·시가총액 표를 돌려줍니다."""
    idx = pd.read_parquet(cfg.OUT_DIR / "index_daily.parquet")
    out = {}
    for col, (family, name) in cfg.SELECTED.items():
        out[col] = idx[(idx["family"] == family) & (idx["name"] == name)].set_index("date").sort_index()
    return out


def to_long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{변수 이름: 날짜×지수 표} 를 긴 형식(date, name, 변수들)으로 바꿉니다."""
    parts = [df.stack(future_stack=True).rename(key) for key, df in frames.items()]
    out = pd.concat(parts, axis=1).reset_index()
    return out.rename(columns={out.columns[0]: "date", out.columns[1]: "name"})


# ---------- 4-1. 수익률·추세 ----------
def features_index(close: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """지수별 수익률, 이동평균 괴리율, 낙폭, 코스피 대비 상대강도."""
    f = {"ret1": ret}
    for w in (5, 20, 60):
        f[f"ret{w}"] = ret.rolling(w).sum()
    f["mom120"] = ret.rolling(120).sum()
    for w in (20, 60):
        f[f"ma{w}_gap"] = close / close.rolling(w).mean() - 1
    f["drawdown"] = close / close.cummax() - 1  # 그날까지의 최고가 대비
    f["mdd_to_date"] = f["drawdown"].cummin()  # 그날까지의 최대 낙폭
    f["mdd60"] = (close / close.rolling(60).max() - 1).rolling(60).min()  # 최근 60일 안의 최대 낙폭
    for w in (5, 20):
        f[f"rs{w}"] = f[f"ret{w}"].sub(f[f"ret{w}"][cfg.MARKET], axis=0)  # 지수 − 코스피
    return to_long(f)


# ---------- 4-2. 변동성·위험 ----------
def garch_forecast(ret: pd.Series) -> pd.Series:
    """GARCH(1,1) 다음 날 변동성 예측(연율). 모수는 과거 자료만으로 약 3개월마다 다시 추정합니다."""
    r = ret.dropna() * 100
    out = pd.Series(np.nan, index=r.index)
    if len(r) < cfg.GARCH_MIN_OBS:
        return out.reindex(ret.index)
    x = r.to_numpy()
    for k in range(cfg.GARCH_MIN_OBS, len(r), cfg.GARCH_REFIT_EVERY):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(x[:k], mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        mu, omega, alpha, beta = res.params[:4]
        s2 = float(res.conditional_volatility[-1]) ** 2  # k-1 일의 조건부 분산
        for t in range(k - 1, min(k - 1 + cfg.GARCH_REFIT_EVERY, len(r))):
            e = x[t] - mu
            s2 = omega + alpha * e * e + beta * s2  # t 일 종가까지 보고 예측한 t+1 일 분산
            out.iloc[t] = np.sqrt(s2) * ANNUAL / 100
    return out.reindex(ret.index)


def features_risk(ret: pd.DataFrame, ohlc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """실현변동성, OHLC 변동성(Parkinson, Garman-Klass), GARCH 예측 변동성, 코스피 대비 베타."""
    f = {"rv20": ret.rolling(20).std() * ANNUAL, "rv60": ret.rolling(60).std() * ANNUAL}
    hl = pd.DataFrame({k: np.log(v["high"] / v["low"]) for k, v in ohlc.items()})
    co = pd.DataFrame({k: np.log(v["close"] / v["open"]) for k, v in ohlc.items()})
    f["parkinson20"] = np.sqrt((hl ** 2).rolling(20).mean() / (4 * np.log(2))) * ANNUAL
    gk = 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    f["gk20"] = np.sqrt(gk.rolling(20).mean().clip(lower=0)) * ANNUAL
    f["garch_vol"] = pd.DataFrame({k: garch_forecast(ret[k]) for k in ret.columns})
    mkt = ret[cfg.MARKET]
    w = cfg.BETA_WINDOW
    f["beta60"] = ret.rolling(w).cov(mkt).div(mkt.rolling(w).var(), axis=0)
    return to_long(f)


# ---------- 4-3. 시장 폭·유동성 ----------
def features_breadth() -> pd.DataFrame:
    """종목 데이터로 시장별(KOSPI, KOSDAQ) 하루 1행의 시장 폭·유동성·집중도 변수를 만듭니다."""
    cols = ["date", "market", "code", "chg_rate", "value", "mktcap", "halted"]
    stk = pd.read_parquet(cfg.OUT_DIR / "stock_daily.parquet", columns=cols)
    out = []
    for market, df in stk.groupby("market", observed=True):
        chg = df.pivot(index="date", columns="code", values="chg_rate")
        value = df.pivot(index="date", columns="code", values="value")
        cap = df.pivot(index="date", columns="code", values="mktcap")
        listed = chg.notna()
        adv, dec = (chg > 0).sum(axis=1), (chg < 0).sum(axis=1)
        b = pd.DataFrame({"n_stocks": listed.sum(axis=1), "adv": adv, "dec": dec})
        b["adv_ratio"] = adv / b["n_stocks"]
        b["adl"] = (adv - dec).cumsum()
        # 등락률을 이어 붙인 가격(액면분할 등의 영향을 없앤 값)으로 20일 이동평균을 계산
        price = (1 + chg.fillna(0) / 100).cumprod().where(listed)
        above = (price > price.rolling(20, min_periods=20).mean()) & price.rolling(20, min_periods=20).mean().notna()
        b["above_ma20_ratio"] = above.sum(axis=1) / price.rolling(20, min_periods=20).mean().notna().sum(axis=1)
        b["turnover_mkt"] = value.sum(axis=1) / cap.sum(axis=1)
        b["turnover_median"] = (value / cap).median(axis=1)
        traded = value.where(value > 0)
        b["amihud_median"] = (chg.abs() / 100 / traded * 1e9).median(axis=1)  # 거래대금 10억 원당 수익률 크기
        share = cap.div(cap.sum(axis=1), axis=0)
        b["top10_share"] = share.apply(lambda row: row.nlargest(10).sum(), axis=1)
        b["hhi"] = (share ** 2).sum(axis=1)
        past_mean = value.rolling(20, min_periods=20).mean().shift(1)  # 전날까지의 20일 평균
        b["n_value_surge"] = (value >= 3 * past_mean).sum(axis=1)
        b.insert(0, "market", market)
        out.append(b.reset_index())
    return pd.concat(out, ignore_index=True)


# ---------- 4-4. 자금 흐름 대리 변수 ----------
def features_flow(ohlc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """업종별 거래대금 비중과 시가총액 비중, 그리고 그 변화."""
    mkt = ohlc[cfg.MARKET]
    value_share = pd.DataFrame({s: ohlc[s]["value"] / mkt["value"] for s in cfg.SECTOR_NAMES})
    cap_share = pd.DataFrame({s: ohlc[s]["mktcap"] / mkt["mktcap"] for s in cfg.SECTOR_NAMES})
    f = {
        "value_share": value_share,
        "value_share_vs20": value_share / value_share.rolling(20).mean().shift(1) - 1,  # 전날까지 20일 평균 대비
        "cap_share": cap_share,
        "cap_share_chg20": cap_share.diff(20),
    }
    return to_long(f).rename(columns={"name": "sector"})


def rolling_z(s: pd.Series) -> pd.Series:
    """과거 창(250일)만으로 표준화합니다."""
    w = cfg.ZSCORE_WINDOW
    return (s - s.rolling(w, min_periods=120).mean()) / s.rolling(w, min_periods=120).std()


def features_market(ret: pd.DataFrame, macro: pd.DataFrame, macro_ret: pd.DataFrame) -> pd.DataFrame:
    """시장 단위 상대강도, VKOSPI·채권 변수, 위험선호 합성지표(간단 버전)."""
    m = pd.DataFrame(index=ret.index)
    v = macro["VKOSPI"]
    m["vkospi"] = v
    m["vkospi_chg"] = macro_ret[cfg.VKOSPI_CHG]  # 하루 로그 변화
    m["vkospi_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    for key, slug in cfg.BOND_SLUG.items():
        m[f"bond_ret_{slug}"] = macro_ret[key]
        m[f"bond_yield_{slug}"] = macro[f"{key} 수익률"]
        for w in cfg.ROLL_CORR_WINDOWS:  # 주식-채권 이동 상관: 코스피 vs 채권 총수익지수
            m[f"sb_corr{w}_{slug}"] = ret[cfg.MARKET].rolling(w).corr(macro_ret[key])
    main = cfg.BOND_SLUG[cfg.BOND_MAIN]
    for w in (5, 20):
        r = ret.rolling(w).sum()
        m[f"kosdaq_minus_kospi_{w}"] = r["코스닥"] - r["코스피"]
        m[f"small_minus_large_{w}"] = r["코스피 소형주"] - r["코스피 대형주"]
    m["kospi_ret20"] = ret["코스피"].rolling(20).sum()
    parts = ["kospi_ret20", "kosdaq_minus_kospi_20", "small_minus_large_20"]
    for p in parts:
        m[f"z_{p}"] = rolling_z(m[p])
    m["z_vkospi"] = rolling_z(v)
    m["z_sb_corr60"] = rolling_z(m[f"sb_corr60_{main}"])
    # 채권·VKOSPI 를 받기 전에 쓰던 세 항목 평균 (비교용으로 남깁니다)
    m["risk_appetite_3"] = m[[f"z_{p}" for p in parts]].mean(axis=1, skipna=False)
    # 다섯 항목을 같은 가중치(각 1/5)로 평균합니다. VKOSPI 와 주식-채권 상관은 높을수록 위험회피라 부호를 뒤집습니다.
    m["risk_appetite"] = (m[[f"z_{p}" for p in parts]].sum(axis=1, skipna=False) - m["z_vkospi"] - m["z_sb_corr60"]) / 5
    return m.reset_index()


# ---------- 4-5. 예측 레이블 ----------
def labels(ret: pd.DataFrame) -> pd.DataFrame:
    """코스피·코스닥의 미래 로그수익률과 방향. 끝부분은 미래가 없어 결측으로 남습니다."""
    out = pd.DataFrame(index=ret.index)
    for key, col in (("kospi", "코스피"), ("kosdaq", "코스닥")):
        for h in cfg.LABEL_HORIZONS:
            fwd = ret[col].rolling(h).sum().shift(-h)
            out[f"{key}_fwd{h}"] = fwd
            out[f"{key}_up{h}"] = (fwd > 0).astype("float").where(fwd.notna())
    return out.reset_index()


def run() -> dict:
    """단계 3 전체를 실행하고 요약 숫자를 돌려줍니다."""
    close, ret = load_wide()
    ohlc = selected_ohlc()
    fi = features_index(close, ret)
    fi.to_parquet(cfg.OUT_DIR / "features_index.parquet", index=False)
    fr = features_risk(ret, ohlc)
    fr.to_parquet(cfg.OUT_DIR / "features_risk.parquet", index=False)
    fb = features_breadth()
    fb.to_parquet(cfg.OUT_DIR / "features_breadth.parquet", index=False)
    ff = features_flow(ohlc)
    ff.to_parquet(cfg.OUT_DIR / "features_flow.parquet", index=False)
    macro = pd.read_parquet(cfg.OUT_DIR / "macro_daily.parquet")
    macro_ret = pd.read_parquet(cfg.OUT_DIR / "macro_ret_wide.parquet")
    fm = features_market(ret, macro, macro_ret)
    fm.to_parquet(cfg.OUT_DIR / "features_market.parquet", index=False)
    lab = labels(ret)
    lab.to_parquet(cfg.OUT_DIR / "labels.parquet", index=False)
    return {
        "features_index": list(fi.shape), "features_risk": list(fr.shape), "features_breadth": list(fb.shape),
        "features_flow": list(ff.shape), "features_market": list(fm.shape), "labels": list(lab.shape),
        "label_missing": {c: int(lab[c].isna().sum()) for c in lab.columns if "fwd" in c},
        "garch_first": f"{fr.dropna(subset=['garch_vol'])['date'].min():%Y-%m-%d}",
        "skipped": [],
    }


if __name__ == "__main__":
    print(run())
