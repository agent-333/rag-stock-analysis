"""코스피 업종 지수와 코스피의 상관을 분석합니다.

실행: python backend/index_sector_correlation.py   (먼저 index_prediction_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 sector_same_day.csv, sector_yearly.csv, sector_lead.csv

- 같은 날: 업종 수익률과 코스피 수익률. 업종도 코스피의 일부라 상관이 저절로 높아지므로,
  전일 시가총액 비중으로 그 업종을 뺀 '나머지 코스피'와의 상관도 함께 구합니다.
- 전날 -> 앞으로: 전날 업종 수익률로 그날, 5일, 10일 누적 코스피를 예측할 수 있는지 봅니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from index_correlation import END, OUT, START, block_ci, r_of, split
from index_horizon_correlation import period
from market_features import read_krx_csv

# 제조는 여러 업종을 합친 지수라 뺍니다. IT 서비스·부동산·오락·문화는 2024년 7월부터라 학습 기간이 없어 뺍니다.
SECTORS = ["전기전자", "운송장비·부품", "금융", "보험", "증권", "화학", "제약", "기계·장비", "금속", "유통", "음식료·담배", "건설",
           "운송·창고", "전기·가스", "통신", "일반서비스", "의료·정밀기기", "비금속", "섬유·의류", "종이·목재"]
PERIODS = ("train", "valid", "test")


def load_sectors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """원본 KRX 파일에서 업종 지수의 종가와 시가총액을 읽습니다 (2026-12-11까지)."""
    d = read_krx_csv("kospi_idx", START, END)
    d = d[d["IDX_NM"].isin(["코스피", *SECTORS])].copy()
    d["date"] = pd.to_datetime(d["BAS_DD"].astype(str))
    for c in ("CLSPRC_IDX", "MKTCAP"):
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    d = d.drop_duplicates(["date", "IDX_NM"], keep="last")
    close, cap = (d.pivot(index="date", columns="IDX_NM", values=c).sort_index() for c in ("CLSPRC_IDX", "MKTCAP"))
    return close, cap


def main() -> None:
    close, cap = load_sectors()
    ret = close.pct_change(fill_method=None)
    k, s = ret["코스피"], ret[SECTORS]
    w = cap[SECTORS].div(cap["코스피"], axis=0).shift(1)
    rest = (-(w * s)).add(k, axis=0) / (1 - w)      # 그 업종을 뺀 나머지 코스피의 수익률
    print(f"{close.index.min():%Y-%m-%d} ~ {close.index.max():%Y-%m-%d}, {len(close)}일, 빈 값 {int(s.iloc[1:].isna().sum().sum())}")

    rows, yearly = [], []
    for c in SECTORS:
        te = split(s[c], "test")
        rows.append({"sector": c, "weight_last": w[c].iloc[-1], **{f"raw_{q}": r_of(split(s[c], q), k) for q in PERIODS},
                     **{f"rest_{q}": r_of(split(s[c], q), rest[c]) for q in PERIODS},
                     **dict(zip(("rest_lo", "rest_hi"), block_ci(te, rest[c]))),
                     "share_test": split(w[c] * s[c], "test").cov(split(k, "test")) / split(k, "test").var()})
        yearly += [{"sector": c, "year": yr, "rest": r_of(g, rest[c])} for yr, g in s[c].groupby(s.index.year)]
    same = pd.DataFrame(rows).sort_values("rest_test", ascending=False)
    same.to_csv(OUT / "sector_same_day.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yearly).to_csv(OUT / "sector_yearly.csv", index=False, encoding="utf-8-sig")

    # 전날 업종 -> 그날부터 h일 누적 코스피. rel 은 업종이 코스피보다 얼마나 더 올랐는지입니다.
    pred = pd.read_csv(OUT / "predict_daily.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    resid = pred["actual_kospi_ret"] - pred["kospi_ret|입력변수 7개 · 릿지"]
    lead = []
    for h in (1, 5, 10):
        t = k.rolling(h).sum().shift(1 - h)
        for kind, x in (("ret", s.shift(1)), ("rel", s.sub(k, axis=0).shift(1))):
            for c in SECTORS:
                d = pd.concat([x[c], t], axis=1, keys=["x", "y"]).dropna()
                tr = period(d, "train", h)
                # 겹치는 날을 피해 h일마다 하나씩만 골라 p값을 구합니다.
                p = stats.spearmanr(tr["x"].iloc[::h], tr["y"].iloc[::h])[1]
                lead.append({"h": h, "kind": kind, "sector": c, **{q: period(d, q, h).corr(method="spearman").iloc[0, 1] for q in PERIODS},
                             "p": p, "resid_test": split(x[c], "test").corr(resid, method="spearman") if h == 1 else np.nan})
    lead = pd.DataFrame(lead)
    lead["p_fdr"] = multipletests(lead["p"], method="fdr_bh")[1]
    lead["holds"] = (lead.p_fdr < .05) & (np.sign(lead.train) == np.sign(lead.valid)) & (np.sign(lead.train) == np.sign(lead.test)) & (lead.valid.abs() >= .05) & (lead.test.abs() >= .05)
    lead.to_csv(OUT / "sector_lead.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
