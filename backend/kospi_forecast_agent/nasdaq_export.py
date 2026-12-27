"""NASDAQ 예측 결과를 KOSPI 와 똑같은 양식의 CSV 로 내보냅니다.

  python nasdaq_run.py score     # 먼저: 채점과 선정 (outputs_nasdaq_h25/full/predictions.parquet, selected.json)
  python nasdaq_export.py        # -> DATA_DIR/예측/nasdaq_forecast.csv
  python nasdaq_export.py --model lgbm_reg --lookback 120 --feature-set stable   # 설정을 직접 정할 때

양식은 export_forecast.py (KOSPI) 와 같습니다.
- 열: base_date, h, target_date, q05, q10, q50, q90, q95, model, garch_vol, p_high
- 기준일마다 h = 1~10. base_date 는 미국 거래일이고, 그날 미국 장 마감까지의 자료로 낸 예측입니다. q 는 NASDAQ 지수 포인트입니다.
- 기준일은 평가 구간의 첫날부터 자료의 마지막 날까지입니다 (검증·준비 구간은 내보내지 않음).
- garch_vol, p_high 는 NASDAQ 수익률로 같은 계산을 합니다 (backend/analysis 의 GARCH(1,1), 2국면 전환 모형).
- target_date 가 자료 뒤라 비어 있으면 미국 거래일 달력(NASDAQ 일별 자료 + 아래 휴장일)으로 채웁니다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import export_forecast as ef  # noqa: E402  (KOSPI 내보내기: 열 순서, 날짜 채우기, 변동성·국면 계산을 그대로 씀)

OUT_DIR = ROOT / "outputs_nasdaq_h25" / "full"
# NASDAQ 일별 자료가 끝난 뒤의 미국 휴장일 (주말 제외). 자료를 늘리면 이 목록도 함께 늘려 주세요.
US_HOLIDAYS = ["2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"]


def nasdaq_close() -> pd.Series:
    """NASDAQ 종합지수 종가 (미국 날짜 -> 종가)."""
    d = pd.read_csv(ef.PROCESSED_DIR / "nasdaq_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"])
    return d.set_index("date")["close"].sort_index()


def us_trading_days(close: pd.Series, extra: int = 40) -> pd.DatetimeIndex:
    """지난 거래일과, 자료가 끝난 뒤 휴장일을 뺀 평일을 이어 붙인 미국 거래일 달력."""
    future = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=extra + len(US_HOLIDAYS))
    future = future[~future.isin(pd.to_datetime(US_HOLIDAYS))][:extra]
    return close.index.append(future)


def build(family: str, lookback: int, feature_set: str, first_base: str) -> pd.DataFrame:
    """예측 결과에서 한 설정을 골라 약속한 양식의 표로 바꿉니다."""
    p = pd.read_parquet(OUT_DIR / "predictions.parquet")
    p = p[(p["family"] == family) & (p["lookback"] == lookback) & (p["feature_set"] == feature_set) & (p["h"] <= ef.MAX_H)
          & (p["origin"] >= pd.Timestamp(first_base))].copy()
    if p.empty:
        raise SystemExit(f"예측 결과에 {family} / 입력 {lookback}일 / {feature_set} 행이 없습니다.")
    if p.duplicated(["origin", "h"]).any():
        raise SystemExit("같은 기준일·h 의 행이 두 개 이상입니다.")
    df = pd.DataFrame({"base_date": pd.to_datetime(p["origin"]), "h": p["h"].astype(int), "target_date": pd.to_datetime(p["target_date"]),
                       **{q: p[q] for q in ef.QS}})
    close = nasdaq_close()
    df["target_date"] = ef.fill_targets(df, us_trading_days(close))
    df["model"] = p["model"].iloc[0]
    df = df.join(ef.risk_columns(close), on="base_date").sort_values(["base_date", "h"]).reset_index(drop=True)
    df[ef.QS] = df[ef.QS].round(2)
    df["garch_vol"], df["p_high"] = df["garch_vol"].round(2), df["p_high"].round(4)
    for c in ("base_date", "target_date"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    return df[ef.COLUMNS]


def accuracy(df: pd.DataFrame, close: pd.Series, eval_last: str) -> pd.DataFrame:
    """가운데 선(q50)을 실제 종가와 견준 오차. 평가 구간과 그 뒤(고르는 데 쓰지 않은 날)를 나눠 봅니다."""
    d = df.copy()
    d["actual"] = pd.to_datetime(d["target_date"]).map(close)
    d = d[d["actual"].notna()]
    d["base"] = pd.to_datetime(d["base_date"]).map(close)
    d["ape"] = (d["q50"] - d["actual"]).abs() / d["actual"] * 100
    d["ape_rw"] = (d["base"] - d["actual"]).abs() / d["actual"] * 100         # 랜덤워크: 기준일 종가 그대로
    d["in90"] = (d["actual"] >= d["q05"]) & (d["actual"] <= d["q95"])
    d["part"] = np.where(d["base_date"] <= eval_last, "평가 구간", "평가 뒤")
    rows = []
    for part, g in d.groupby("part", sort=False):
        for label, sub in [("h 1~10", g)] + [(f"h {h}", g[g["h"] == h]) for h in (1, 5, 10)]:
            rows.append({"구간": part, "예측 기간": label, "기준일 수": sub["base_date"].nunique(), "MAPE": sub["ape"].mean(),
                         "랜덤워크 MAPE": sub["ape_rw"].mean(), "90% 구간 적중률": sub["in90"].mean() * 100})
    return pd.DataFrame(rows)


def check(df: pd.DataFrame) -> bool:
    """KOSPI 예측 파일과 같은 양식인지 대조합니다 (열 이름·순서·자료형, 기준일마다 h 1~10, 분위수 순서, 빈칸)."""
    tests = {
        "열 이름과 순서": list(df.columns) == ef.COLUMNS,
        "기준일마다 h = 1~10": bool((df.groupby("base_date")["h"].apply(list).map(lambda v: v == list(range(1, ef.MAX_H + 1)))).all()),
        "target_date 가 base_date 보다 뒤": bool((df["target_date"] > df["base_date"]).all()),
        "분위수 순서 (q05 <= q10 <= q50 <= q90 <= q95)": bool((np.diff(df[ef.QS].to_numpy(), axis=1) >= 0).all()),
        "빈칸 없음": not df.isna().any().any(),
    }
    kospi = ef.DATA_DIR / "예측" / "kospi_forecast.csv"
    if kospi.exists():
        old = pd.read_csv(kospi, encoding="utf-8-sig", nrows=50)
        new = pd.read_csv(pd.io.common.StringIO(df.head(50).to_csv(index=False)))   # 파일로 썼다 읽었을 때의 자료형으로 견줌
        tests["KOSPI 파일과 열 이름이 같음"] = list(old.columns) == list(new.columns)
        tests["KOSPI 파일과 자료형이 같음"] = [str(t) for t in old.dtypes] == [str(t) for t in new.dtypes]
    for name, passed in tests.items():
        print(f"  [{'통과' if passed else '실패'}] {name}")
    return all(tests.values())


def main() -> int:
    sel = json.loads((OUT_DIR / "selected.json").read_text(encoding="utf-8"))
    e = sel["export"]
    ap = argparse.ArgumentParser(description="NASDAQ 예측 결과를 KOSPI 와 같은 양식의 CSV 로 내보냅니다")
    ap.add_argument("--model", default=e["family"], help="모델군 (기본: nasdaq_run.py score 가 고른 것)")
    ap.add_argument("--lookback", type=int, default=e["lookback"])
    ap.add_argument("--feature-set", default=e["feature_set"])
    ap.add_argument("--out", default=str(ef.DATA_DIR / "예측" / "nasdaq_forecast.csv"))
    a = ap.parse_args()
    df = build(a.model, a.lookback, a.feature_set, sel["first_export_base_date"])
    print(f"설정: {df['model'].iloc[0]} · 입력 {a.lookback}일 · {a.feature_set}")
    ok = check(df)
    pd.set_option("display.width", 200)
    print(accuracy(df, nasdaq_close(), sel["folds"]["test"][1]).round(2).to_string(index=False))
    if not ok:
        raise SystemExit("양식 점검에 실패해 저장하지 않았습니다.")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    days = df["base_date"].unique()
    print(f"저장: {out}\n  기준일 {len(days)}개 ({days[0]} ~ {days[-1]}), {len(df)}행")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
