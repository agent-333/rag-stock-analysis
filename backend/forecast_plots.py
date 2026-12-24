"""예측 모델의 검증·시험 결과를 그림으로 만듭니다. (forecast_model.py 의 validate, test 를 먼저 실행)

실행: python forecast_plots.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_2026h1 import AXIS, C, FIG_DIR, INK, INK2, RES_DIR, save
from forecast_model import DIST_MODELS, LABELS, MEAN_MODELS, TRAIN_END, TRAIN_START
from market_features import index_series


def grouped_bars(ax: plt.Axes, table: pd.DataFrame, fmt: str = "{:+.2f}") -> None:
    """행=모델, 열=예측 기간인 표를 묶음 막대로 그립니다."""
    n_rows, n_cols = table.shape
    width = 0.8 / n_cols
    for j, col in enumerate(table.columns):
        x = np.arange(n_rows) + (j - (n_cols - 1) / 2) * width
        ax.bar(x, table[col], width=width * 0.9, color=C[j], label=f"{col}일 뒤")
    ax.set_xticks(np.arange(n_rows), [LABELS[m].replace("(", "\n(") for m in table.index], fontsize=8)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.grid(axis="x", visible=False)


def fig_validation_vs_test(val: pd.DataFrame, test: pd.DataFrame) -> None:
    """평균 모델의 예측력(skill)과 분포 모델의 80% 범위 적중률을 검증·시험 구간으로 나란히 비교."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    for col, (perf, title) in enumerate(((val, "상반기 안 검증 (4~6월)"), (test, "시험 (7~11월)"))):
        skill = perf[perf["dist"] == "const"].pivot(index="mean", columns="h", values="skill").reindex(MEAN_MODELS)
        grouped_bars(ax[0, col], skill.clip(lower=-1.5))
        ax[0, col].set_title(f"{title}: 랜덤워크 대비 예측력 (0 초과 = 개선)")
        ax[0, col].set_ylim(-1.6, 0.7)
        cover = perf[(perf["mean"] == "zero") & perf["dist"].isin(DIST_MODELS)].pivot(index="dist", columns="h", values="coverage").reindex(DIST_MODELS)
        grouped_bars(ax[1, col], cover * 100)
        ax[1, col].axhline(80, color=INK, linestyle="--", linewidth=1)
        ax[1, col].text(len(cover) - 0.5, 81, "목표 80%", ha="right", fontsize=8, color=INK)
        ax[1, col].set_title(f"{title}: 80% 범위 적중률 (%)")
        ax[1, col].set_ylim(0, 100)
    ax[0, 0].legend(loc="lower left", ncol=3, fontsize=8)
    fig.text(0.01, -0.01, "예측력 = 1 - (모델 제곱오차 ÷ 랜덤워크 제곱오차). -1.5 미만은 -1.5로 잘라 표시. 적중률은 평균 모델을 추세 없음으로 둔 경우.", fontsize=8, color=INK2)
    save(fig, "11_validation_vs_test")


def fig_fixed(fixed: pd.DataFrame, summary: dict, with_actual: bool) -> None:
    """6월 30일 고정 예측의 부채꼴(80% 범위)과 추세 모델 비교."""
    key = summary["fixed"]["model"]
    hist = index_series("kospi_idx", "코스피", TRAIN_START, TRAIN_END)["close"]
    hist.index = pd.to_datetime(hist.index, format="%Y%m%d")
    origin = hist.index[-1]
    dates = pd.concat([pd.Series([origin]), fixed["date"]]).to_numpy()
    with_origin = lambda col: np.concatenate([[hist.iloc[-1]], fixed[col].to_numpy()])  # noqa: E731
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(hist.index, hist, color=INK, linewidth=1.6, label="실제 (1~6월)")
    ax.fill_between(dates, with_origin(f"{key}_lo"), with_origin(f"{key}_hi"), color=C[0], alpha=0.18, linewidth=0, label="확정 모델의 80% 범위")
    ax.plot(dates, with_origin(f"{key}_mid"), color=C[0], label="확정 모델: 추세 없음 + EWMA 변동성")
    ax.plot(dates, with_origin("drift_const_mid"), color=C[1], linestyle="--", label="비교: 상반기 평균 추세 연장")
    ax.plot(dates, with_origin("shrunk_const_mid"), color=C[3], linestyle="--", label="비교: 축소한 추세")
    if with_actual:
        ax.plot(dates, with_origin("actual"), color=C[7], linewidth=2, label="실제 (7~11월)")
        for m in summary["fixed"]["months"]:
            when = pd.Timestamp(m["date"])
            ax.scatter([when], [m["actual"]], color=C[7], s=28, zorder=5, edgecolor="white", linewidth=1.2)
            ax.annotate(f"{m['actual']:,.0f}", (when, m["actual"]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axvline(origin, color=AXIS, linewidth=1)
    ax.text(origin, ax.get_ylim()[1], " 예측 시점 6/30", va="top", fontsize=8, color=INK2)
    ax.set_title("6월 30일 고정 예측" + (" 과 실제 KOSPI" if with_actual else " (실제값을 보기 전)"))
    ax.legend(loc="upper left", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    save(fig, "13_fixed_forecast_vs_actual" if with_actual else "12_fixed_forecast")


def fig_rolling(rec: pd.DataFrame, summary: dict) -> None:
    """매일 갱신 예측: 1일 뒤 수익률 범위와 20일 뒤 지수 범위를 실제와 비교."""
    dist = summary["spec"]["dist"]
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 7.5))
    one = rec[rec["h"] == 1]
    ax[0].fill_between(one["target_date"], one[f"lo_{dist}"] * 100, one[f"hi_{dist}"] * 100, color=C[0], alpha=0.18, linewidth=0, label="전날 예측한 80% 범위")
    inside = (one["actual"] >= one[f"lo_{dist}"]) & (one["actual"] <= one[f"hi_{dist}"])
    ax[0].scatter(one["target_date"][inside], one["actual"][inside] * 100, color=C[0], s=14, label="실제 수익률 (범위 안)")
    ax[0].scatter(one["target_date"][~inside], one["actual"][~inside] * 100, color=C[7], s=22, label="실제 수익률 (범위 밖)")
    ax[0].axhline(0, color=AXIS, linewidth=0.8)
    ax[0].set_title(f"1일 뒤 예측: 하루 수익률 (%) - 적중률 {inside.mean() * 100:.0f}%")
    ax[0].legend(loc="upper right", ncol=3, fontsize=8)
    twenty = rec[rec["h"] == 20]
    lo, hi = twenty["close"] * np.exp(twenty[f"lo_{dist}"]), twenty["close"] * np.exp(twenty[f"hi_{dist}"])
    actual = twenty["close"] * np.exp(twenty["actual"])
    inside20 = (actual >= lo) & (actual <= hi)
    ax[1].fill_between(twenty["target_date"], lo, hi, color=C[0], alpha=0.18, linewidth=0, label="20거래일 전에 예측한 80% 범위")
    ax[1].plot(twenty["target_date"], twenty["close"], color=C[0], label="예측값 (= 예측 시점의 지수)")
    ax[1].plot(twenty["target_date"], actual, color=C[7], linewidth=2, label="실제 지수")
    ax[1].set_title(f"20일 뒤 예측: KOSPI 지수 - 적중률 {inside20.mean() * 100:.0f}%")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout()
    save(fig, "14_rolling_forecast")


def main() -> int:
    """결과 파일을 읽어 그림 4장을 만듭니다."""
    val = pd.read_csv(RES_DIR / "validation_performance.csv")
    test = pd.read_csv(RES_DIR / "test_rolling_performance.csv")
    fixed = pd.read_csv(RES_DIR / "fixed_origin_forecast.csv", parse_dates=["date"])
    rec = pd.read_csv(RES_DIR / "test_rolling_records.csv", parse_dates=["date", "target_date"])
    summary = json.loads((RES_DIR / "test_summary.json").read_text(encoding="utf-8"))
    fig_validation_vs_test(val, test)
    fig_fixed(fixed, summary, with_actual=False)
    fig_fixed(fixed, summary, with_actual=True)
    fig_rolling(rec, summary)
    print("그림 저장:", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
