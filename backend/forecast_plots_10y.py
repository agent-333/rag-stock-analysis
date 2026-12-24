"""학습 기간을 10년(2016~2026년 6월)으로 늘린 결과를 상반기만 학습한 결과와 비교하는 그림을 만듭니다.

먼저 실행: python forecast_model.py validate/test (기본) 와 --train-start 20160101 --tag 10y 두 벌
실행: python forecast_plots_10y.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_2026h1 import AXIS, C, INK, INK2, RES_DIR, save
from forecast_model import LABELS, MEAN_MODELS, TRAIN_END, results_dir
from market_features import index_series

RES_10Y = results_dir("10y")
NAMES = {**LABELS, "drift": "평균 추세"}


def fig_compare(test_h1: pd.DataFrame, test_10y: pd.DataFrame, by_year: pd.DataFrame) -> None:
    """왼쪽: 7~11월 20일 예측력을 학습 기간별로 비교. 오른쪽: 10년 검증에서 평균 추세 모델의 연도별 예측력."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    models = MEAN_MODELS[1:]
    pick = lambda perf: perf[(perf["dist"] == "const") & (perf["h"] == 20)].set_index("mean")["skill"].reindex(models)  # noqa: E731
    x = np.arange(len(models))
    for j, (vals, label) in enumerate(((pick(test_h1), "상반기 120일만 학습"), (pick(test_10y), "10년 학습"))):
        bars = ax[0].bar(x + (j - 0.5) * 0.38, vals, width=0.34, color=C[j], label=label)
        for bar, v in zip(bars, vals):
            ax[0].annotate(f"{v:+.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax[0].set_xticks(x, [NAMES[m] for m in models], fontsize=9)
    ax[0].axhline(0, color=AXIS, linewidth=0.8)
    ax[0].grid(axis="x", visible=False)
    ax[0].set_title("시험(7~11월) 20일 뒤 예측력: 0 미만 = 랜덤워크보다 나쁨")
    ax[0].legend(loc="lower left", fontsize=8)
    yearly = by_year[(by_year["dist"] == "const") & (by_year["h"] == 20)].pivot(index="year", columns="mean", values="skill")
    up = by_year[(by_year["dist"] == "const") & (by_year["h"] == 20) & (by_year["mean"] == "zero")].set_index("year")["up_ratio"]
    colors = [C[1] if u > 0.55 else C[0] for u in up.reindex(yearly.index)]
    ax[1].bar(yearly.index.astype(str), yearly["drift"], color=colors, width=0.6)
    for xi, v in enumerate(yearly["drift"]):
        ax[1].annotate(f"{v:+.2f}", (xi, v), xytext=(0, 4 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax[1].axhline(0, color=AXIS, linewidth=0.8)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_title("10년 검증: 평균 추세 모델의 연도별 20일 예측력")
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C[1]), plt.Rectangle((0, 0), 1, 1, color=C[0])],
                 labels=["20일 뒤 오른 날이 55% 넘는 해", "그 밖의 해"], loc="lower right", fontsize=8)
    fig.text(0.01, -0.02, "예측력 = 1 - (모델 제곱오차 ÷ 랜덤워크 제곱오차). 2026년은 1~6월만 포함.", fontsize=8, color=INK2)
    save(fig, "15_train_length_comparison")


def fig_fixed_10y(fixed: pd.DataFrame, summary: dict) -> None:
    """10년 학습으로 확정한 모델의 6월 30일 고정 예측과 실제."""
    key = summary["fixed"]["model"]
    hist = index_series("kospi_idx", "코스피", "20250101", TRAIN_END)["close"]
    hist.index = pd.to_datetime(hist.index, format="%Y%m%d")
    origin = hist.index[-1]
    dates = pd.concat([pd.Series([origin]), fixed["date"]]).to_numpy()
    with_origin = lambda col: np.concatenate([[hist.iloc[-1]], fixed[col].to_numpy()])  # noqa: E731
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(hist.index, hist, color=INK, linewidth=1.6, label="실제 (2025년 1월 ~ 2026년 6월)")
    ax.fill_between(dates, with_origin(f"{key}_lo"), with_origin(f"{key}_hi"), color=C[0], alpha=0.18, linewidth=0, label="확정 모델의 80% 범위")
    ax.plot(dates, with_origin(f"{key}_mid"), color=C[0], label="확정 모델: 10년 평균 추세 + EWMA 변동성")
    ax.plot(dates, with_origin("zero_const_lo"), color=C[3], linestyle="--", linewidth=1.2, label="비교: 10년 고정 변동성의 80% 범위")
    ax.plot(dates, with_origin("zero_const_hi"), color=C[3], linestyle="--", linewidth=1.2)
    ax.plot(dates, with_origin("actual"), color=C[7], linewidth=2, label="실제 (7~11월)")
    for m in summary["fixed"]["months"]:
        when = pd.Timestamp(m["date"])
        ax.scatter([when], [m["actual"]], color=C[7], s=28, zorder=5, edgecolor="white", linewidth=1.2)
        ax.annotate(f"{m['actual']:,.0f}", (when, m["actual"]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axvline(origin, color=AXIS, linewidth=1)
    ax.set_title("10년 학습 모델의 6월 30일 고정 예측과 실제 KOSPI")
    ax.legend(loc="upper left", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    save(fig, "16_fixed_forecast_10y")


def main() -> int:
    """결과 파일을 읽어 그림 2장을 만듭니다."""
    test_h1 = pd.read_csv(RES_DIR / "test_rolling_performance.csv")
    test_10y = pd.read_csv(RES_10Y / "test_rolling_performance.csv")
    by_year = pd.read_csv(RES_10Y / "validation_performance_by_year.csv")
    fixed = pd.read_csv(RES_10Y / "fixed_origin_forecast.csv", parse_dates=["date"])
    summary = json.loads((RES_10Y / "test_summary.json").read_text(encoding="utf-8"))
    fig_compare(test_h1, test_10y, by_year)
    fig_fixed_10y(fixed, summary)
    print("그림 저장 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
