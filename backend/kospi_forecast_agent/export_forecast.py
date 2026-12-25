"""예측 결과를 리포트팀과 약속한 양식의 CSV 로 내보냅니다.

  python export_forecast.py                      # 기본: outputs_h25_test/full 의 LightGBM (규제 강화)
  python export_forecast.py --run outputs_h25_test/full --model "LightGBM (규제 강화)" --features stable

약속 (feat/morning-report 브랜치의 docs/report-format.md, backend/app/report/predict.py)
- 위치: DATA_DIR/예측/kospi_forecast.csv
- 열: base_date, h, target_date, q05, q10, q50, q90, q95, model, garch_vol, p_high
- 한 행 = 기준일 하나 × 예측 기간 하나. 기준일마다 h = 1~10 이고, 파일 하나에 모델은 하나만 넣습니다.
- base_date: 이 날 장 마감까지의 자료로 낸 예측. q 는 지수 포인트 분위수입니다.
- garch_vol: 다음 날 예상 변동성(연율 %). backend/analysis/features.py 의 GARCH(1,1) 계산을 그대로 씁니다.
- p_high: 고변동성 국면 확률(0~1). backend/analysis/relations.py 의 2국면 마르코프 전환 모형에서
  그날까지의 정보만 쓴 필터 확률입니다 (미래 자료를 쓰는 smoothed 확률은 쓰지 않습니다).
  모형의 모수는 마지막 날까지의 자료로 한 번 추정하므로, 모수에는 뒤 시기의 정보가 조금 들어 있습니다.

target_date 가 정답이 나오기 전이라 비어 있으면, 한국 거래일 달력(코스피 일별 자료 + 아래 휴장일)으로 채웁니다.
워밍업 구간(구간 보정이 아직 자리 잡지 않은 처음 기준일들)의 행은 내보내지 않습니다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT.parent
sys.path[:0] = [str(BACKEND), str(BACKEND / "analysis")]

from data_paths import DATA_DIR, PROCESSED_DIR  # noqa: E402

import features as af  # noqa: E402  (backend/analysis/features.py)
import relations as ar  # noqa: E402  (backend/analysis/relations.py)

COLUMNS = ["base_date", "h", "target_date", "q05", "q10", "q50", "q90", "q95", "model", "garch_vol", "p_high"]
QS = ["q05", "q10", "q50", "q90", "q95"]
MAX_H = 10
# 코스피 일별 자료가 끝난 뒤의 휴장일 (주말 제외). 자료를 늘리면 이 목록도 함께 늘려 주세요.
KRX_HOLIDAYS = ["2026-12-25", "2026-12-31", "2027-01-01"]


def kospi_close() -> pd.Series:
    """코스피 종가 (날짜 → 종가). backend/analysis 의 지수 패널과 같은 값입니다."""
    k = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"])
    return k.set_index("date")["close"].sort_index()


def trading_days(close: pd.Series, extra: int = 40) -> pd.DatetimeIndex:
    """지난 거래일과, 자료가 끝난 뒤 휴장일을 뺀 평일을 이어 붙인 한국 거래일 달력."""
    future = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=extra + len(KRX_HOLIDAYS))
    future = future[~future.isin(pd.to_datetime(KRX_HOLIDAYS))][:extra]
    return close.index.append(future)


def fill_targets(df: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """기준일에서 h 거래일 뒤의 날짜. 이미 있는 값과 어긋나면 멈춥니다."""
    pos = days.get_indexer(df["base_date"])
    if (pos < 0).any():
        raise ValueError("거래일 달력에 없는 기준일이 있습니다.")
    target = pd.Series(days[pos + df["h"].to_numpy()], index=df.index)
    known = df["target_date"].notna()
    if not (target[known] == df.loc[known, "target_date"]).all():
        raise ValueError("계산한 target_date 가 예측 결과의 target_date 와 다릅니다.")
    return target


def risk_columns(close: pd.Series) -> pd.DataFrame:
    """기준일별 garch_vol(연율 %)과 p_high(0~1)."""
    ret = np.log(close).diff()
    garch = af.garch_forecast(ret) * 100
    regime, _ = ar.regime(ret)
    p_high = regime.set_index("date")["p_high_filtered"]
    return pd.DataFrame({"garch_vol": garch, "p_high": p_high})


def build(run: Path, model: str, feature_set: str) -> pd.DataFrame:
    """예측 결과(predictions.parquet)를 약속한 양식의 표로 바꿉니다."""
    p = pd.read_parquet(run / "predictions.parquet")
    p = p[(p["model"] == model) & (p["feature_set"] == feature_set) & (p["h"] <= MAX_H) & ~p["warmup"]].copy()
    if p.empty:
        raise ValueError(f"예측 결과에 {model} / {feature_set} 행이 없습니다.")
    if p.duplicated(["origin", "h"]).any():
        raise ValueError("같은 기준일·h 의 행이 두 개 이상입니다. 모델과 입력 조합을 하나로 정해 주세요.")
    df = pd.DataFrame({"base_date": pd.to_datetime(p["origin"]), "h": p["h"].astype(int),
                       "target_date": pd.to_datetime(p["target_date"]), **{q: p[q] for q in QS}})
    close = kospi_close()
    df["target_date"] = fill_targets(df, trading_days(close))
    df["model"] = model
    risk = risk_columns(close)
    df = df.join(risk, on="base_date")
    df = df.sort_values(["base_date", "h"]).reset_index(drop=True)
    df[QS] = df[QS].round(2)
    df["garch_vol"], df["p_high"] = df["garch_vol"].round(2), df["p_high"].round(4)
    for c in ("base_date", "target_date"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    return df[COLUMNS]


def main() -> None:
    """명령줄 옵션을 읽어 CSV 를 저장합니다."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="outputs_h25_test/full", help="predictions.parquet 가 있는 폴더 (이 파일 기준 상대 경로)")
    ap.add_argument("--model", default="LightGBM (규제 강화)")
    ap.add_argument("--features", default="stable", help="입력 변수 조합 이름")
    ap.add_argument("--out", default=str(DATA_DIR / "예측" / "kospi_forecast.csv"))
    a = ap.parse_args()
    df = build(ROOT / a.run, a.model, a.features)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    days = df["base_date"].unique()
    print(f"저장: {out}\n  기준일 {len(days)}개 ({days[0]} ~ {days[-1]}), {len(df)}행, 모델 {a.model} / {a.features}")


if __name__ == "__main__":
    main()
