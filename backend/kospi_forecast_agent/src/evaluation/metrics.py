"""평가 지표: 점 예측(MASE, RMSE, MAE, MAPE), 구간(Pinball, PICP, Winkler), 방향(DA)."""
from __future__ import annotations

import numpy as np
import pandas as pd

Q_COLS = ["q05", "q10", "q50", "q90", "q95"]
QUANTILES = [0.05, 0.10, 0.50, 0.90, 0.95]
KEYS = ["model", "family", "lookback", "feature_set"]


def test_only(pred: pd.DataFrame) -> pd.DataFrame:
    """평가 구간의 예측만 남깁니다 (준비 구간과 평가 이후 구간 제외)."""
    keep = ~pred["warmup"]
    if "holdout" in pred:
        keep &= ~pred["holdout"]
    return pred[keep]


def winkler(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Winkler 점수: 구간 폭 + 빗나간 만큼의 벌점(2/alpha 배). 작을수록 좋습니다."""
    return (hi - lo) + 2 / alpha * np.clip(lo - y, 0, None) + 2 / alpha * np.clip(y - hi, 0, None)


def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    """예측 한 줄마다 오차 값을 붙입니다 (원지수 기준)."""
    y, base, mid = df["actual"].to_numpy(), df["base"].to_numpy(), df["q50"].to_numpy()
    out = df[KEYS + ["origin", "h"]].copy()
    out["abs_err"] = np.abs(mid - y)
    out["sq_err"] = (mid - y) ** 2
    out["ape"] = np.abs(mid - y) / y * 100
    out["pinball"] = np.mean([np.maximum(q * (y - df[c].to_numpy()), (q - 1) * (y - df[c].to_numpy()))
                              for q, c in zip(QUANTILES, Q_COLS)], axis=0)
    out["in80"] = (y >= df["q10"].to_numpy()) & (y <= df["q90"].to_numpy())
    out["in90"] = (y >= df["q05"].to_numpy()) & (y <= df["q95"].to_numpy())
    out["winkler80"] = winkler(df["q10"].to_numpy(), df["q90"].to_numpy(), y, 0.20)
    out["winkler90"] = winkler(df["q05"].to_numpy(), df["q95"].to_numpy(), y, 0.10)
    pred_dir, act_dir = np.sign(mid - base), np.sign(y - base)
    out["dir_hit"] = np.where(pred_dir == 0, np.nan, (pred_dir == act_dir).astype(float))  # 예측이 '변화 없음'이면 제외
    out["width90"] = (df["q95"].to_numpy() - df["q05"].to_numpy()) / base * 100
    return out


def aggregate(scored: pd.DataFrame, naive_mae: pd.Series, by: list[str]) -> pd.DataFrame:
    """그룹별 지표. naive_mae: 예측 기간 h 별 랜덤워크 MAE (같은 평가 구간)."""
    g = scored.groupby(by, sort=False)
    out = g.agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), RMSE=("sq_err", lambda s: float(np.sqrt(s.mean()))),
                MAPE=("ape", "mean"), Pinball=("pinball", "mean"), PICP80=("in80", "mean"), PICP90=("in90", "mean"),
                Winkler80=("winkler80", "mean"), Winkler90=("winkler90", "mean"), DA=("dir_hit", "mean"),
                Width90=("width90", "mean")).reset_index()
    if "h" in by:
        scale = out["h"].map(naive_mae)
    else:  # 전체 평균: 같은 h 구성의 랜덤워크 MAE 평균으로 나눕니다.
        scale = scored.assign(s=scored["h"].map(naive_mae)).groupby(by, sort=False)["s"].mean().to_numpy()
    out.insert(len(by) + 1, "MASE", out["MAE"] / scale)
    return out


def evaluate(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(전체 리더보드, 예측 기간별 표) 를 돌려줍니다. MASE 는 같은 구간의 랜덤워크 MAE 대비 비율입니다."""
    scored = score_rows(pred)
    naive = scored[scored.family == "naive"]
    naive_mae = naive.groupby("h")["abs_err"].mean()
    board = aggregate(scored, naive_mae, KEYS).sort_values("Pinball").reset_index(drop=True)
    by_h = aggregate(scored, naive_mae, KEYS + ["h"])
    return board, by_h
