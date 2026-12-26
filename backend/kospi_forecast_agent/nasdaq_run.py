"""NASDAQ 25거래일 예측 실험: 예측 -> 검증 구간에서 고르기 -> 평가 구간에서 채점.

  python nasdaq_config.py                               # 먼저: 설정과 입력 조합
  python nasdaq_run.py run [--jobs 6] [--only chronos3]  # 예측 (이미 계산한 실험은 다시 하지 않음)
  python nasdaq_run.py score                             # 채점·선정 -> outputs_nasdaq_h25/full/{board.csv, selected.json}

- 고르는 일은 검증 구간의 MAPE 로만 합니다. 평가 구간의 성적은 고르는 데 쓰지 않습니다.
- 내보낼 설정은 KOSPI 와 같은 모델(LightGBM 규제 강화) 안에서 검증 MAPE 가 가장 낮은 것입니다 (selected.json 의 export).
- 예측 실행기(run_raw)·구간 보정(ACI)·채점 식은 KOSPI 25일 예측과 같은 코드입니다.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from nasdaq_config import CONFIG, SETS_FILE, folds  # noqa: E402
from src.evaluation.metrics import aggregate, score_rows  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.baselines import MAForecaster  # noqa: E402
from src.models.registry import available_models, model_classes  # noqa: E402

FAST = ("var", "ridge", "lgbm", "lgbm_reg")                       # 입력 기간 3가지 × 입력 조합 전부
SLOW = {"deep": ((30, 120), ("t0", "stable")), "gnn": ((60, 120), ("stable",)),      # 학습이 오래 걸리는 모델은 조합을 줄임
        "chronos3": ((120,), ("t0", "stable")), "timesfm": ((120,), ("t0", "stable"))}
ZERO_SHOT = ("chronos3", "timesfm")
EXPORT_FAMILY = "lgbm_reg"                                       # KOSPI 예측 파일과 같은 모델
MA_WINDOWS = (30, 60, 90)
KEYS = ["family", "lookback", "feature_set"]
BLOCK, N_BOOT = 25, 2000


def experiments(cfg: dict, sets: dict[str, list[str]], models: dict) -> list[dict]:
    lbs = cfg["lookbacks"]
    out = [{"model": "naive", "lookback": lbs[0], "feature_set": "t0"}]
    out += [{"model": "ma", "lookback": n, "feature_set": "t0"} for n in MA_WINDOWS]
    out += [{"model": m, "lookback": lbs[-1], "feature_set": "t0"} for m in ("vol", "garch") if m in models]
    for fam in FAST:
        out += [{"model": fam, "lookback": lb, "feature_set": s} for lb in lbs for s in sets]
    for fam, (lookbacks, names) in SLOW.items():
        if fam in models:
            out += [{"model": fam, "lookback": lb, "feature_set": s} for lb in lookbacks for s in names]
    return out


def _one(exp: dict, values: np.ndarray, names: list[str], cols: list[str], plan, cfg: dict, cache: str) -> tuple[dict, float]:
    """실험 하나를 돌립니다 (다른 프로세스에서 실행)."""
    import torch

    torch.set_num_threads(2)
    cls = MAForecaster if exp["model"] == "ma" else model_classes(extra=True)[exp["model"]]
    t0 = time.time()
    run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], [names.index(n) for n in cols], cols, values, plan, cfg, "full", Path(cache))
    return exp, time.time() - t0


def setup() -> dict:
    c = nodes.context(str(CONFIG), "full")
    c["cfg"] = {**c["cfg"], "retrain_every": {**c["cfg"]["retrain_every"], "ma": 1}}
    c["sets"] = json.loads(SETS_FILE.read_text(encoding="utf-8"))["sets"]
    c["models"], c["skipped"] = available_models(c["cfg"])
    c["exps"] = experiments(c["cfg"], c["sets"], c["models"])
    return c


def model_name(c: dict, exp: dict) -> str:
    return f"이동평균 {exp['lookback']}일" if exp["model"] == "ma" else c["models"][exp["model"]].name


def run(jobs: int, only: list[str] | None) -> int:
    from joblib import Parallel, delayed

    c = setup()
    cfg, mat, plan, sets = c["cfg"], c["mat"], c["plan"], c["sets"]
    exps = [e for e in c["exps"] if not only or e["model"] in only]
    names, values = list(mat.columns), mat.to_numpy()
    cache = c["out"] / "raw"
    fast = [e for e in exps if e["model"] not in ZERO_SHOT]
    slow = [e for e in exps if e["model"] in ZERO_SHOT]
    print(f"실험 {len(exps)}개 (학습형·기준선 {len(fast)}, 사전학습 {len(slow)}), 예측 시점 {len(plan.origins)}개", flush=True)
    t0 = time.time()
    fast.sort(key=lambda e: e["model"] in ("deep", "gnn"))
    Parallel(n_jobs=jobs, backend="loky", verbose=0)(delayed(_one)(e, values, names, sets[e["feature_set"]], plan, cfg, str(cache)) for e in fast)
    print(f"  학습형 완료 {time.time() - t0:.0f}초", flush=True)
    for i, e in enumerate(slow, 1):
        cols = sets[e["feature_set"]]
        run_raw(c["models"][e["model"]], e["model"], e["lookback"], e["feature_set"], [names.index(n) for n in cols], cols, values, plan, cfg, "full", cache)
        print(f"  사전학습 {i}/{len(slow)} {e['model']} L{e['lookback']} {e['feature_set']} ({time.time() - t0:.0f}초)", flush=True)
    return 0


def block_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """날짜 순서의 차이값 평균의 90% 구간 (연속한 25일을 통째로 다시 뽑음: 25일 예측은 이웃한 날끼리 정답이 겹침)."""
    n = len(diff)
    k = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, size=(N_BOOT, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(N_BOOT, -1)[:, :n]
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def score() -> int:
    c = setup()
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    values, dates, H = mat.to_numpy(), mat.index, cfg["horizon"]
    cache, out = c["out"] / "raw", c["out"]
    f = folds(plan)
    fold_of = np.full(len(mat), "", dtype=object)
    for k, v in f.items():
        fold_of[v] = k
    frames, missing = [], 0
    for e in c["exps"]:
        path = cache / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet"
        if not path.exists():
            missing += 1
            continue
        meta = {"model": model_name(c, e), "family": e["model"], "lookback": e["lookback"], "feature_set": e["feature_set"]}
        p = finalize(pd.read_parquet(path), meta, e["model"] != "naive", c["close"], dates, values[:, 0], plan, cfg)   # 랜덤워크만 구간 보정 없음
        p["fold"] = fold_of[p["origin_idx"].to_numpy()]
        frames.append(p)
    pred = pd.concat(frames, ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)        # 평가 뒤 시점까지 모두 (내보내기가 읽음)
    boards, daily = [], {}
    for k in ("valid", "test"):
        part = pred[pred.fold == k]
        sc = score_rows(part)
        sc["pe"] = (part["q50"].to_numpy() - part["actual"].to_numpy()) / part["actual"].to_numpy() * 100
        sc["origin_idx"] = part["origin_idx"].to_numpy()
        naive_mae = sc[sc.family == "naive"].groupby("h")["abs_err"].mean()
        b = aggregate(sc, naive_mae, ["model"] + KEYS)
        b["bias"] = sc.groupby(["model"] + KEYS, sort=False)["pe"].mean().to_numpy()
        b.insert(0, "fold", k)
        boards.append(b)
        daily[k] = sc.groupby(KEYS + ["origin_idx"], sort=False).ape.mean().unstack("origin_idx").sort_index(axis=1)
    wide = pd.concat(boards, ignore_index=True).pivot_table(index=["model"] + KEYS, columns="fold", values=["MAPE", "Pinball", "PICP90", "DA", "MASE", "bias", "Width90"]).reset_index()
    wide.columns = [a if not b else f"{a}_{b}" for a, b in wide.columns]
    rng = np.random.default_rng(7)
    naive_key = ("naive", cfg["lookbacks"][0], "t0")
    rows = []
    for key in daily["test"].index:
        d = daily["test"].loc[key].to_numpy() - daily["test"].loc[naive_key].to_numpy()
        lo, hi = (0.0, 0.0) if key == naive_key else block_ci(d, rng)
        rows.append({"family": key[0], "lookback": key[1], "feature_set": key[2], "d_naive": float(d.mean()), "d_naive_lo": lo, "d_naive_hi": hi})
    wide = wide.merge(pd.DataFrame(rows), on=KEYS, how="left")
    cand = wide[~wide.family.isin(["naive", "ma", "vol", "garch"])]            # 가운데 선을 스스로 내는 모델만 고름
    picked = cand.loc[cand.groupby("family").MAPE_valid.idxmin()].sort_values("MAPE_valid")
    wide["picked"] = wide.index.isin(picked.index)
    exp_row = picked[picked.family == EXPORT_FAMILY].iloc[0]
    wide["export"] = wide.index == exp_row.name
    wide = wide.sort_values("MAPE_test").reset_index(drop=True)
    wide.to_csv(out / "board.csv", index=False, encoding="utf-8-sig")
    naive = wide[wide.family == "naive"].iloc[0]
    sel = {"rule": f"{exp_row.model} 안에서 검증 MAPE 가 가장 낮은 설정", "export": {"model": exp_row.model, "family": exp_row.family, "lookback": int(exp_row.lookback),
           "feature_set": exp_row.feature_set, "MAPE_valid": float(exp_row.MAPE_valid), "MAPE_test": float(exp_row.MAPE_test)},
           "naive": {"MAPE_valid": float(naive.MAPE_valid), "MAPE_test": float(naive.MAPE_test)},
           "folds": {k: [f"{dates[v[0]]:%Y-%m-%d}", f"{dates[v[-1]]:%Y-%m-%d}", int(len(v)), f"{dates[v[-1] + H]:%Y-%m-%d}"] for k, v in f.items()},
           "first_export_base_date": f"{dates[f['test'][0]]:%Y-%m-%d}", "data": [f"{dates[0]:%Y-%m-%d}", f"{dates[-1]:%Y-%m-%d}", int(len(dates))],
           "n_experiments": int(len(c["exps"])), "n_missing": int(missing)}
    (out / "selected.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["model", "lookback", "feature_set", "MAPE_valid", "MAPE_test", "d_naive", "d_naive_lo", "d_naive_hi", "bias_test", "PICP90_test", "DA_test"]
    print(f"실험 {len(c['exps'])}개 중 결과 없음 {missing}개")
    print("\n[모델군별 선정 (검증 MAPE 순)]")
    print(wide[wide.picked].sort_values("MAPE_valid")[cols].round(3).to_string(index=False))
    print("\n[기준선]")
    print(wide[wide.family.isin(["naive", "ma", "vol", "garch"])][cols].round(3).to_string(index=False))
    print(f"\n[{exp_row.model}: 모든 설정]")
    print(wide[wide.family == EXPORT_FAMILY].sort_values("MAPE_valid")[cols].round(3).to_string(index=False))
    print("\n[평가 MAPE 상위 10 (참고)]")
    print(wide.head(10)[cols].round(3).to_string(index=False))
    print(f"\n내보낼 설정: {exp_row.model} · 입력 {int(exp_row.lookback)}일 · {exp_row.feature_set}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NASDAQ 25거래일 예측 실험")
    parser.add_argument("stage", choices=["run", "score"])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="이 모델군만 돌립니다 (예: --only chronos3)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    return run(args.jobs, args.only) if args.stage == "run" else score()


if __name__ == "__main__":
    raise SystemExit(main())
