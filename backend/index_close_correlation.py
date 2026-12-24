"""장 전에 아는 값과 1~10일째 코스피 '종가'의 상관을 구하고, 0.8 이상인 변수가 실제 예측에 도움이 되는지 봅니다.

실행: python backend/index_close_correlation.py   (먼저 index_prediction_inputs.py, index_long_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 close_inputs.csv, close_corr.csv, close_error.csv, close_pred.csv

- 1일째 = 변수를 아는 그날의 종가, 10일째 = 그날을 포함해 열 번째 거래일의 종가
- 한국 자료는 전 거래일까지, 미국 자료는 전날 밤까지의 값만 씁니다.
- 종가는 며칠 사이 크게 바뀌지 않아 상관이 쉽게 높아집니다. 그래서 '전일 종가를 그대로 예측값으로 쓰기'보다 오차가 작은지 함께 봅니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_paths import PROCESSED_DIR
from index_correlation import ASIA_PRICES, END, OUT, START, asof_level, fix_vkospi, named_close, r_of, split
from index_horizon_correlation import H, period, targets
from index_long_inputs import stock_table, walk
from index_prediction_inputs import DIRECTION
from market_features import index_series
from us_market import read_fred, read_market

PERIODS = ("train", "valid", "test")
US = {"S&P 500": "_GSPC.json", "나스닥": "_IXIC.json", "미국 반도체지수": "_SOX.json", "EWY (달러)": "EWY.json", "금": "GC_F.json",
      "구리": "HG_F.json", "달러 인덱스": "DX-Y.NYB.json"}
FRED = {"VIX": "VIXCLS", "미국 10년 금리": "DGS10", "미국 2년 금리": "DGS2", "유가(WTI)": "DCOILWTICO"}
ASIA = {"닛케이": "nikkei", "대만 가권": "taiwan", "항셍": "hangseng", "상하이": "shanghai"}
SECTORS = ("전기전자", "금융", "유통", "화학", "기계·장비", "운송장비·부품", "제약", "통신")


def make_levels() -> tuple[pd.DataFrame, pd.Series]:
    """(장 전에 아는 수준값, 코스피 종가)."""
    k = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    days = k.index
    kr = pd.DataFrame({"코스피 전일 종가": k.close, "코스닥": k.kosdaq_close, "PBR": k.pbr, "PER": k.per, "외국인 보유 비중": k.foreign_hold,
                       "거래대금(20일 평균)": k.value.rolling(20).mean(), "공매도 비중(20일)": k.short_r.rolling(20, min_periods=15).mean()})
    for who, n in (("foreign", "외국인"), ("inst", "기관"), ("indiv", "개인")):
        kr[f"{n} 누적 순매수"] = k[f"{who}_net"].cumsum()
    for s in SECTORS:
        v = index_series("kospi_idx", s, START, END)["close"]
        v.index = pd.to_datetime(v.index)
        kr[f"업종: {s}"] = v.reindex(days)
    cap = stock_table("mktcap")[["005930", "000660"]].reindex(days)
    kr["삼성전자+SK하이닉스 시가총액"] = cap.sum(axis=1, min_count=2)
    usd = named_close("drv_idx", "IDX_NM", "미국달러선물지수", "CLSPRC_IDX").reindex(days)
    kr["원/달러(선물지수)"] = usd
    kr["국고채 금리"] = named_close("bond_idx", "BND_IDX_GRP_NM", "KTB 지수", "BND_IDX_AVG_YD").reindex(days)
    kr["VKOSPI"] = fix_vkospi(named_close("drv_idx", "IDX_NM", "코스피 200 변동성지수", "CLSPRC_IDX"))[0].reindex(days)
    out = kr.shift(1)
    for n, f in US.items():
        out[n] = asof_level(read_market(f)["adj_close"].dropna(), days, strict=True)
    for n, key in ASIA.items():
        out[n] = asof_level(read_market(ASIA_PRICES[key])["close"].dropna(), days, strict=True)
    for n, f in FRED.items():
        out[n] = asof_level(read_fred(f).dropna(), days, strict=True)
    out["신용 스프레드"] = asof_level(read_fred("BAA10Y").dropna().shift(1).dropna(), days, strict=True)
    # 새로 만든 변수: EWY 의 원화 가격. 배당·환산 차이는 직전 20일의 코스피 대비 비율로 맞춥니다.
    won = out["EWY (달러)"] * usd.shift(1)
    ratio = (k.close.shift(1) / won).shift(1).rolling(20).mean()
    out["EWY 환산 코스피"] = won * ratio
    return out.replace([np.inf, -np.inf], np.nan), k.close


def main() -> None:
    x, close = make_levels()
    x.to_csv(OUT / "close_inputs.csv", encoding="utf-8-sig", index_label="date")
    fut = {h: close.shift(1 - h) for h in H}

    rows = []
    for c in x:
        for h in H:
            d = pd.concat([x[c], fut[h]], axis=1, keys=["x", "y"]).dropna()
            te = split(d, "test")
            rows.append({"variable": c, "h": h, "all": r_of(d.x, d.y), **{q: r_of(period(d, q, h).x, d.y) for q in PERIODS},
                         "t2025": r_of(te.x.loc["2025"], te.y), "t2026": r_of(te.x.loc["2026"], te.y)})
    pd.DataFrame(rows).to_csv(OUT / "close_corr.csv", index=False, encoding="utf-8-sig")

    # 예측 종가 = 전일 종가 × exp(h일 누적 수익률 예측). 변수의 '수준'만으로 만든 회귀 예측과도 비교합니다.
    lret = np.log(close).diff()
    tg, prev = targets(lret), close.shift(1)
    p = pd.read_csv(OUT / "predict_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)[DIRECTION[:5]]
    err, preds = [], []
    lx = np.log(x[["나스닥", "미국 반도체지수", "대만 가권", "업종: 전기전자", "삼성전자+SK하이닉스 시가총액"]])
    for h in H:
        w = walk(p, tg["cum", h], h)
        s = {"전일 종가 그대로": prev, "EWY 환산 코스피": x["EWY 환산 코스피"], "P1~P5 예측 종가": prev * np.exp(w["pred"])}
        for c in lx:
            s[f"{c.replace('업종: ', '')} 수준으로 회귀"] = np.exp(walk(lx[[c]], np.log(fut[h]), h)["pred"])
        j = pd.concat([fut[h].rename("_y"), prev.rename("_prev"), pd.DataFrame(s)], axis=1).dropna()
        for q in ("valid", "test"):
            g = period(j, q, h)
            for n in s:
                e = (g[n] / g["_y"] - 1).abs()
                base = (g["전일 종가 그대로"] / g["_y"] - 1).abs()
                rows_y = {f"corr{y}": r_of(g[n].loc[y], g["_y"]) for y in ("2025", "2026")} if q == "test" else {}
                err.append({"h": h, "period": q, "name": n, "n": len(g), "corr": g[n].corr(g["_y"]), "mape": e.mean(), "median": e.median(),
                            "better": (e < base).mean(), "chg_corr": np.log(g[n] / g["_prev"]).corr(np.log(g["_y"] / g["_prev"])), **rows_y})
        preds.append(j.drop(columns="_prev").add_prefix(f"{h}|"))
    pd.DataFrame(err).to_csv(OUT / "close_error.csv", index=False, encoding="utf-8-sig")
    pd.concat(preds, axis=1).to_csv(OUT / "close_pred.csv", encoding="utf-8-sig", index_label="date")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
