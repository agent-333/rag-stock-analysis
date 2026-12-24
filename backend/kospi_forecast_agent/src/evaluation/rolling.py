"""1일 단위 Rolling Window 실행기: 주기적 재학습 + 매일 추론, ACI 보정, 원지수 복원."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splitter import RollingPlan, history, last_window
from src.data.transforms import restore_index
from src.evaluation.metrics import Q_COLS
from src.models.aci import aci_adjust
from src.models.base import BaseForecaster

log = logging.getLogger("kospi_agent")
RAW_COLS = [c + "_raw" for c in Q_COLS]


def run_raw(cls: type[BaseForecaster], key: str, lookback: int, fs_name: str, columns: list[int], names: list[str],
            matrix: np.ndarray, plan: RollingPlan, cfg: dict, mode: str, cache_dir: Path) -> pd.DataFrame:
    """한 실험(모델 × 입력 기간 × 변수 조합)을 굴려 누적 로그수익률 분위수를 얻습니다. 결과는 파일로 남겨 재사용합니다."""
    path = cache_dir / f"{key}_L{lookback}_{fs_name}.parquet"
    horizon = cfg["horizon"]
    done, kept = 0, None  # 이미 계산해 둔 시점 수와 그 예측
    if path.exists():
        cached = pd.read_parquet(path)
        if len(cached) == len(plan.origins) * horizon and cached["origin_idx"].iloc[0] == plan.origins[0]:
            return cached
        # 자료가 뒤로 늘어난 경우: 저장된 시점이 새 계획의 앞부분과 똑같으면 그 뒤만 이어서 계산합니다.
        # (앞부분을 다시 계산하지 않으므로 평가 구간의 예측은 바뀌지 않습니다.)
        old = cached["origin_idx"].to_numpy()[::horizon]
        if 0 < len(old) < len(plan.origins) and len(cached) == len(old) * horizon and np.array_equal(old, plan.origins[: len(old)]):
            done, kept = len(old), cached
    data = matrix[:, columns]
    model = cls(lookback, horizon, cfg["quantiles"], names, max_samples=cfg["train"]["max_samples"],
                seed=cfg["train"]["seed"], epochs=cfg["train"]["deep_epochs"][mode], batch_size=cfg["train"]["batch_size"],
                **cfg.get("model_kwargs", {}).get(key, {}))
    every = cfg["retrain_every"][key]
    t0 = time.time()
    rows = []
    if getattr(model, "zero_shot", False):
        # 재학습이 없는 사전학습 모델: 시점마다 입력 창만 다르므로 여러 시점을 묶어 한 번에 예측합니다 (결과는 하나씩 한 것과 같음).
        todo = [int(t) for t in plan.origins[done:]]
        model.fit(history(data, todo[0]))
        size = int(cfg.get("zero_shot_batch", 16))
        for a in range(0, len(todo), size):
            part = todo[a:a + size]
            q = model.predict_quantiles(np.concatenate([last_window(history(data, t), lookback) for t in part]))  # (n, H, Q)
            for t, qt in zip(part, q):
                for h in range(horizon):
                    rows.append((t, h + 1, *qt[h]))
        out = pd.DataFrame(rows, columns=["origin_idx", "h", *RAW_COLS])
        if kept is not None:
            out = pd.concat([kept, out], ignore_index=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
        log.info("  %-8s L=%d %-13s %5.1f초 (묶음 예측)", key, lookback, fs_name, time.time() - t0)
        return out
    first_fit = (done // every) * every  # 이어 계산할 때는 직전 재학습 시점에서 모델을 다시 맞춰 같은 상태를 만든 뒤 시작합니다
    for i, t in enumerate(plan.origins):
        if i < first_fit:
            continue
        hist = history(data, int(t))  # 0..t 행만
        if i % every == 0:
            model.fit(hist)
        if i < done:
            continue
        q = model.predict_quantiles(last_window(hist, lookback))[0]  # (H, Q)
        for h in range(horizon):
            rows.append((int(t), h + 1, *q[h]))
    out = pd.DataFrame(rows, columns=["origin_idx", "h", *RAW_COLS])
    if kept is not None:
        out = pd.concat([kept, out], ignore_index=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info("  %-8s L=%d %-13s %5.1f초%s", key, lookback, fs_name, time.time() - t0,
             f" (앞 {done}개 시점은 저장된 예측을 쓰고 {len(plan.origins) - done}개만 이어 계산)" if kept is not None else "")
    return out


def finalize(raw: pd.DataFrame, meta: dict, use_aci: bool, close: np.ndarray, dates: pd.DatetimeIndex,
             target_ret: np.ndarray, plan: RollingPlan, cfg: dict) -> pd.DataFrame:
    """ACI 보정(선택) 뒤 기준일 종가로 원지수를 복원합니다."""
    df = raw.sort_values(["h", "origin_idx"]).reset_index(drop=True)
    csum = np.concatenate([[0.0], np.cumsum(target_ret)])
    t = df["origin_idx"].to_numpy()
    h = df["h"].to_numpy()
    known = (t + h) < len(close)  # 정답이 자료 안에 있는 예측만 실제값을 붙입니다
    tk = np.where(known, t + h, t)
    df["r_actual"] = np.where(known, csum[tk + 1] - csum[t + 1], np.nan)
    q = df[RAW_COLS].to_numpy().copy()
    # 안전장치(설정에 max_abs_log_return 이 있을 때만): 누적 로그수익률 예측이 이 값을 넘는 것은 모델이 발산한 경우이므로 그 값에서 자릅니다.
    # 예: 1.0 이면 약 -63% ~ +172%. 설정에 없으면 예측을 그대로 둡니다 (이미 낸 결과를 바꾸지 않기 위해).
    limit = cfg.get("max_abs_log_return")
    if limit:
        q = np.clip(np.nan_to_num(q, nan=0.0, posinf=float(limit), neginf=-float(limit)), -float(limit), float(limit))
    if use_aci:
        a = cfg["aci"]
        for hh in range(1, cfg["horizon"] + 1):
            m = (h == hh)
            act = df.loc[m, "r_actual"].to_numpy()
            lo90, hi90 = aci_adjust(q[m, 0], q[m, 4], act, hh, 0.90, a["gamma"], a["window"], a["min_scores"])
            lo80, hi80 = aci_adjust(q[m, 1], q[m, 3], act, hh, 0.80, a["gamma"], a["window"], a["min_scores"])
            mid = q[m, 2]
            lo80, hi80 = np.minimum(lo80, mid), np.maximum(hi80, mid)
            q[m, 0], q[m, 1], q[m, 3], q[m, 4] = np.minimum(lo90, lo80), lo80, hi80, np.maximum(hi90, hi80)
    base = close[t]
    level = restore_index(base, q)
    for i, c in enumerate(Q_COLS):
        df[c] = level[:, i]
    df["base"], df["actual"] = base, np.where(known, close[tk], np.nan)
    df["origin"] = dates[t]
    df["target_date"] = pd.Series(dates[tk]).where(known).to_numpy()  # 아직 오지 않은 날은 비워 둡니다
    df["warmup"] = t < plan.test_origins[0]
    df["holdout"] = t > plan.test_origins[-1]
    df["aci"] = use_aci
    for k, v in meta.items():
        df[k] = v
    df["origin_idx"] = t
    return df.drop(columns=RAW_COLS)
