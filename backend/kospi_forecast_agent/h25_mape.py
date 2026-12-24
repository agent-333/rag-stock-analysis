"""25거래일 예측을 MAPE 로 다시 채점합니다. 기준선은 이동평균(MA) 30·60·90일입니다.

  python h25_mape.py

하는 일
- 이동평균 기준선 3종을 평가 구간과 여러 검증 구간(2020~2025)에서 실행합니다 (입력 변수가 없어 금방 끝납니다).
- 2번 메뉴(h25_run.py test)와 3번 메뉴(h25_cv.py test)가 저장해 둔 예측을 그대로 읽어 MAPE 로 채점합니다.
  모델을 다시 돌리거나 다시 고르지 않습니다. 고르는 기준은 그대로 Pinball 이었습니다.
- 이동평균 기준선은 앙상블에 넣지 않습니다 (이미 낸 앙상블 결과가 바뀌지 않게).

MAPE = |중앙값 예측 - 실제 지수| / 실제 지수 의 평균(%). 가운데 선만 보고, 예측 구간(분위수)은 보지 않습니다.
만드는 것: outputs_h25_mape/{board.csv, by_h.csv, folds.csv, info.json, raw_test/, raw_cv/}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from h25_config import CV_FOLDS  # noqa: E402
from h25_run import config_path  # noqa: E402
from src.evaluation.metrics import test_only  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.baselines import MAForecaster  # noqa: E402

OUT = ROOT / "outputs_h25_mape"
MA_WINDOWS = (30, 60, 90)
KEYS = ["family", "lookback", "feature_set"]
ENS_SINGLE, ENS_CV, ENS_MAPE = "구간 하나로 고른 설정의 결합", "여러 구간으로 고른 설정의 결합", "MAPE로 고른 설정의 결합"
TEST_RUNS = (("outputs_h25_test", ENS_SINGLE), ("outputs_h25_testcv", ENS_CV), ("outputs_h25_testcvm", ENS_MAPE))   # 평가 구간이 같은 실행들
BLOCK = 25        # 블록 부트스트랩의 블록 길이(거래일). 25일 예측은 이웃한 예측끼리 정답이 겹치므로 하루씩 뽑으면 안 됩니다
N_BOOT = 2000


def ma_frames(c: dict, cache: Path, use_aci: bool) -> list[pd.DataFrame]:
    """이동평균 기준선 3종을 c 의 예측 시점에서 실행해 원지수 예측 표로 돌려줍니다."""
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    cfg = {**cfg, "retrain_every": {**cfg["retrain_every"], "ma": 1}}
    names, values = list(mat.columns), mat.to_numpy()
    col = [names.index(c["target"])]
    out = []
    for n in MA_WINDOWS:
        raw = run_raw(MAForecaster, "ma", n, "target_only", col, [c["target"]], values, plan, cfg, "full", cache)
        meta = {"model": f"이동평균 {n}일", "family": "ma", "lookback": n, "feature_set": "target_only"}
        out.append(finalize(raw, meta, use_aci, c["close"], mat.index, values[:, 0], plan, cfg))
    return out


def add_errors(pred: pd.DataFrame) -> pd.DataFrame:
    """예측 한 줄마다 가운데 선의 백분율 오차를 붙입니다."""
    out = pred[["model"] + KEYS + ["origin_idx", "origin", "h"]].copy()
    y, mid = pred["actual"].to_numpy(), pred["q50"].to_numpy()
    out["ape"] = np.abs(mid - y) / y * 100
    out["pe"] = (mid - y) / y * 100                  # 부호가 있는 오차: 음수면 실제보다 낮게 예측
    out["in90"] = (y >= pred["q05"].to_numpy()) & (y <= pred["q95"].to_numpy())
    return out


def block_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """날짜 순서의 차이값 평균에 대한 90% 구간 (연속한 BLOCK 일을 통째로 다시 뽑는 부트스트랩)."""
    n = len(diff)
    k = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, size=(N_BOOT, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(N_BOOT, -1)[:, :n]
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def roles() -> pd.DataFrame:
    """평가에 올린 설정마다 어느 방법으로 뽑혔는지 (구간 하나 / 여러 구간 Pinball / 여러 구간 MAPE)."""
    rows = [{"family": "-", "lookback": 0, "feature_set": "-", "role_single": None, "role_cv": None, "role_mape": None}]   # 열이 늘 있게
    for name, col in (("selected.json", "role_single"), ("cv_selected.json", "role_cv"), ("cvm_selected.json", "role_mape")):
        path = ROOT / "outputs_h25" / name
        if path.exists():
            for e in json.loads(path.read_text(encoding="utf-8"))["experiments"]:
                rows.append({"family": e["model"], "lookback": int(e["lookback"]), "feature_set": e["feature_set"], col: e["role"]})
    r = pd.DataFrame(rows)
    return r.groupby(KEYS, as_index=False).first().query("family != '-'")


def score_test() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """평가 구간: 저장된 예측 + 이동평균 3종을 MAPE 로 채점합니다."""
    c = nodes.context(config_path("test"), "full")
    plan, dates = c["plan"], c["mat"].index
    frames = ma_frames(c, OUT / "raw_test", use_aci=True)
    parts, seen = [], set()
    for folder, label in TEST_RUNS:
        path = ROOT / folder / "full" / "predictions.parquet"
        if not path.exists():
            continue
        p = pd.read_parquet(path)
        p.loc[p.family == "ensemble", "feature_set"] = label
        keys = set(map(tuple, p[KEYS].drop_duplicates().to_numpy()))
        new = keys - seen                                                     # 여러 실행에 다 있는 설정은 같은 예측이므로 한 번만
        parts.append(p[[tuple(k) in new for k in p[KEYS].to_numpy()]])
        seen |= keys
    pred = test_only(pd.concat(parts + frames, ignore_index=True))
    sc = add_errors(pred)
    g = sc.groupby(KEYS, sort=False)
    board = g.agg(model=("model", "first"), n=("ape", "size"), MAPE=("ape", "mean"), bias=("pe", "mean"), PICP90=("in90", "mean")).reset_index()
    by_h = sc.groupby(KEYS + ["h"], sort=False).agg(MAPE=("ape", "mean"), bias=("pe", "mean")).reset_index()
    # 기준선 대비: 예측 시점마다 D+1~D+H 의 오차를 평균한 뒤, 그 차이의 평균이 우연의 범위 안인지 봅니다
    daily = sc.groupby(KEYS + ["origin_idx"], sort=False).ape.mean().unstack("origin_idx").sort_index(axis=1)
    refs = {f"ma{n}": ("ma", n, "target_only") for n in MA_WINDOWS}
    refs["naive"] = tuple(board[board.family == "naive"][KEYS].iloc[0])
    rng = np.random.default_rng(7)
    for name, key in refs.items():
        ref = daily.loc[key].to_numpy()
        base = float(ref.mean())
        board[f"vs_{name}"] = (1 - board.MAPE / base) * 100          # 기준선 대비 MAPE 개선율(%). +면 기준선보다 정확
        ci = {k: block_ci(row.to_numpy() - ref, rng) for k, row in daily.iterrows()}
        board[f"d_{name}_lo"] = [ci[tuple(k)][0] for k in board[KEYS].to_numpy()]   # (모델 MAPE - 기준선 MAPE) 의 90% 구간 (%p)
        board[f"d_{name}_hi"] = [ci[tuple(k)][1] for k in board[KEYS].to_numpy()]
    board = board.merge(roles(), on=KEYS, how="left").sort_values("MAPE").reset_index(drop=True)
    info = {"test_first": f"{dates[plan.test_origins[0]]:%Y-%m-%d}", "test_last": f"{dates[plan.test_origins[-1]]:%Y-%m-%d}",
            "test_last_target": f"{dates[plan.test_origins[-1] + c['cfg']['horizon']]:%Y-%m-%d}", "n_test": int(len(plan.test_origins))}
    return board, by_h, info


def score_folds() -> pd.DataFrame:
    """여러 검증 구간(2020~2025): 이동평균 3종과, 그 구간들로 고른 설정(Pinball 기준·MAPE 기준)을 구간마다 MAPE 로 채점합니다."""
    from h25_cv import fold_map

    c = nodes.context(config_path("cv"), "full")
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    fold_of = fold_map(plan, len(mat))
    frames = ma_frames(c, OUT / "raw_cv", use_aci=False)
    sel, seen = [], set()
    for name in ("cv_selected.json", "cvm_selected.json"):
        path = ROOT / "outputs_h25" / name
        for e in (json.loads(path.read_text(encoding="utf-8"))["experiments"] if path.exists() else []):
            if (e["model"], e["lookback"], e["feature_set"]) not in seen:
                seen.add((e["model"], e["lookback"], e["feature_set"]))
                sel.append(e)
    for e in sel:
        raw = pd.read_parquet(c["out"] / "raw" / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet")
        meta = {"model": e["model"], "family": e["model"], "lookback": e["lookback"], "feature_set": e["feature_set"]}
        frames.append(finalize(raw, meta, False, c["close"], mat.index, mat.to_numpy()[:, 0], plan, cfg))   # 가운데 선은 구간 보정과 무관
    pred = test_only(pd.concat(frames, ignore_index=True))
    sc = add_errors(pred)
    sc["fold"] = fold_of[sc["origin_idx"].to_numpy()]
    return sc.groupby(KEYS + ["fold"], sort=False).agg(n=("ape", "size"), MAPE=("ape", "mean"), bias=("pe", "mean")).reset_index()


def main() -> int:
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    board, by_h, info = score_test()
    board.to_csv(OUT / "board.csv", index=False, encoding="utf-8-sig")
    by_h.to_csv(OUT / "by_h.csv", index=False, encoding="utf-8-sig")
    has_cv = (ROOT / "outputs_h25" / "cv_selected.json").exists() and (ROOT / "outputs_h25_cv" / "full" / "raw").exists()
    if has_cv:
        score_folds().to_csv(OUT / "folds.csv", index=False, encoding="utf-8-sig")
    info.update({"windows": list(MA_WINDOWS), "block": BLOCK, "n_boot": N_BOOT, "folds": CV_FOLDS if has_cv else 0, "seconds": round(time.time() - t0)})
    (OUT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"평가 {info['test_first']} ~ {info['test_last']} ({info['n_test']}개 시점), {time.time() - t0:.0f}초")
    print(board[["model", "family", "lookback", "feature_set", "MAPE", "bias", "vs_ma30", "vs_ma60", "vs_ma90", "vs_naive", "d_naive_lo", "d_naive_hi",
                 "role_single", "role_cv", "role_mape"]].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
