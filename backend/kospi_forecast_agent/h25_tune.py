"""25거래일 예측 2차 최적화: 검증 구간의 성적(Pinball)만 보고 모델별로 입력 변수와 설정값을 더 찾습니다.

  python h25_tune.py --families lgbm,ridge [--jobs 6]     (먼저 h25_run.py valid 를 실행해 둡니다)

모델마다 차례로
 1) 변수 더해 가기: 지수 수익률만으로 시작해, 후보 37개 가운데 검증 Pinball 을 가장 많이 줄이는 변수를 하나씩 더합니다.
    더해도 0.2% 넘게 좋아지지 않으면 멈춥니다 (최대 8개).
 2) 입력 기간: 20·30·60·120·250일
 3) 학습 표본 수: 500·1000·2000
 4) 모델 설정값 (LightGBM 계열만): 잎 수 × 학습률·반복 수 × 잎의 최소 표본 수
각 단계는 앞 단계에서 가장 좋았던 설정에서 출발합니다. 찾은 설정은 outputs_h25/tune.json 에 적고,
h25_run.py valid / select / test 가 이 설정을 후보에 넣어 다시 고르고 평가합니다.

주의: 검증 구간에서 수백 번 견주어 고른 것이므로 검증 성적은 실제보다 좋게 보입니다. 성적은 평가 구간에서만 매깁니다.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from h25_run import OUT, TUNE, config_path, exp_cfg  # noqa: E402
from src.evaluation.metrics import score_rows, test_only  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.registry import model_classes  # noqa: E402

MIN_GAIN = 0.002      # 변수를 하나 더했을 때 Pinball 이 이 비율보다 덜 줄면 멈춤
MAX_FEATURES = 8
LOOKBACKS = [20, 30, 60, 120, 250]
SAMPLES = [500, 1000, 2000]
LGBM_GRID = [{"params": {"num_leaves": nl, "learning_rate": lr, "min_data_in_leaf": md}, "rounds": rd}
             for nl, (lr, rd), md in itertools.product([4, 8, 16], [(0.08, 60), (0.03, 150), (0.03, 300)], [20, 60])]


def _score(exp: dict, values: np.ndarray, names: list[str], plan, cfg: dict, cache: str, close: np.ndarray, dates: pd.DatetimeIndex) -> tuple[dict, float, float]:
    """실험 하나를 돌리고 검증 구간의 (Pinball, 중앙값 절대오차)를 돌려줍니다. 구간 보정(ACI)까지 본 실험과 같은 방식으로 합니다."""
    import torch

    torch.set_num_threads(2)
    cls = model_classes(extra=True)[exp["model"]]
    cols = exp["cols"]
    raw = run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], [names.index(n) for n in cols], cols, values, plan, exp_cfg(cfg, exp), "full", Path(cache))
    meta = {"model": cls.name, "family": exp["model"], "lookback": exp["lookback"], "feature_set": exp["feature_set"]}
    sc = score_rows(test_only(finalize(raw, meta, True, close, dates, values[:, 0], plan, cfg)))
    return exp, float(sc.pinball.mean()), float(sc.abs_err.mean())


class Tuner:
    def __init__(self, jobs: int) -> None:
        from joblib import Parallel

        self.c = nodes.context(config_path("valid"), "full")
        self.cfg, self.mat, self.plan = self.c["cfg"], self.c["mat"], self.c["plan"]
        self.names, self.values = list(self.mat.columns), self.mat.to_numpy()
        self.cache = str(self.c["out"] / "tune_raw")
        self.pool = Parallel(n_jobs=jobs, backend="loky")
        self.labels = {k: s["label"] for k, s in self.cfg["data"]["features"].items()}
        self.board = pd.read_csv(self.c["out"] / "leaderboard.csv")
        self.naive = float(self.board[self.board.family == "naive"].Pinball.iloc[0])
        self.n_runs = 0

    def run(self, exps: list[dict]) -> list[tuple[dict, float, float]]:
        from joblib import delayed

        self.n_runs += len(exps)
        return self.pool(delayed(_score)(e, self.values, self.names, self.plan, self.cfg, self.cache, self.c["close"], self.mat.index) for e in exps)

    def tune(self, fam: str) -> dict:
        target = self.c["target"]
        mine = self.board[self.board.family == fam].sort_values("Pinball")
        first = mine.iloc[0]                                   # 1차에서 이 모델의 최고 설정
        lookback = int(first.lookback)
        t0 = time.time()
        base = {"model": fam, "lookback": lookback}
        # ---- 1) 변수 더해 가기
        chosen = [target]
        _, best, _ = self.run([{**base, "feature_set": f"g_{fam}_L{lookback}_none", "cols": chosen}])[0]
        path = [{"step": 0, "added": "(변수 없음)", "pinball": best, "ratio": best / self.naive, "n_tried": 1}]
        while len(chosen) - 1 < MAX_FEATURES:
            rest = [f for f in self.names if f not in chosen]
            exps = [{**base, "feature_set": f"g_{fam}_L{lookback}_" + "-".join(sorted(chosen[1:] + [f])), "cols": chosen + [f]} for f in rest]
            res = sorted(self.run(exps), key=lambda x: x[1])
            e, p, _ = res[0]
            if (best - p) / best < MIN_GAIN:
                path.append({"step": len(chosen), "added": f"(멈춤: 가장 좋은 후보 {self.labels[e['cols'][-1]]}도 {100 * (best - p) / best:+.2f}%)",
                             "pinball": p, "ratio": p / self.naive, "n_tried": len(exps)})
                break
            chosen, best = e["cols"], p
            path.append({"step": len(chosen) - 1, "added": self.labels[chosen[-1]], "pinball": p, "ratio": p / self.naive, "n_tried": len(exps)})
            print(f"  [{fam}] 변수 {len(chosen) - 1}개: + {self.labels[chosen[-1]]} -> 기준선 대비 {p / self.naive:.4f}", flush=True)
        tag = "-".join(sorted(chosen[1:])) or "none"
        # ---- 2) 입력 기간
        res = self.run([{"model": fam, "lookback": lb, "feature_set": f"g_{fam}_L{lb}_{tag}", "cols": chosen} for lb in LOOKBACKS])
        lb_table = [{"lookback": e["lookback"], "ratio": p / self.naive} for e, p, _ in res]
        e, p, _ = min(res, key=lambda x: x[1])
        if p < best:
            lookback, best = e["lookback"], p
        cur = {"model": fam, "lookback": lookback, "cols": chosen}
        # ---- 3) 학습 표본 수
        res = self.run([{**cur, "feature_set": f"g_{fam}_L{lookback}_{tag}_n{n}", "max_samples": n} for n in SAMPLES])
        n_table = [{"max_samples": e["max_samples"], "ratio": p / self.naive} for e, p, _ in res]
        e, p, _ = min(res, key=lambda x: x[1])
        samples = int(self.cfg["train"]["max_samples"])
        if p < best:
            samples, best = int(e["max_samples"]), p
        cur["max_samples"] = samples
        # ---- 4) 모델 설정값 (LightGBM 계열)
        kwargs, hp_table = {}, []
        if fam in ("lgbm", "lgbm_reg"):
            res = self.run([{**cur, "feature_set": f"g_{fam}_L{lookback}_{tag}_n{samples}_hp{i}", "kwargs": g} for i, g in enumerate(LGBM_GRID)])
            hp_table = [{**e["kwargs"]["params"], "rounds": e["kwargs"]["rounds"], "ratio": p / self.naive} for e, p, _ in res]
            e, p, _ = min(res, key=lambda x: x[1])
            if p < best:
                kwargs, best = e["kwargs"], p
        final = {"model": fam, "lookback": lookback, "feature_set": f"tuned_{fam}", "cols": chosen, "max_samples": samples}
        if kwargs:
            final["kwargs"] = kwargs
        print(f"[{fam}] 1차 최고 {first.Pinball / self.naive:.4f} ({first.feature_set}, {int(first.lookback)}일) -> 2차 {best / self.naive:.4f} "
              f"(변수 {len(chosen) - 1}개, {lookback}일, 표본 {samples}{', 설정 ' + json.dumps(kwargs, ensure_ascii=False) if kwargs else ''}) {time.time() - t0:.0f}초", flush=True)
        return {"experiment": final, "family": fam, "first_ratio": float(first.Pinball / self.naive), "first_set": first.feature_set,
                "first_lookback": int(first.lookback), "tuned_ratio": best / self.naive, "path": path, "lookbacks": lb_table, "samples": n_table,
                "grid": hp_table, "features": [self.labels[f] for f in chosen[1:]], "seconds": round(time.time() - t0)}


def main() -> int:
    parser = argparse.ArgumentParser(description="25거래일 예측 2차 최적화 (검증 구간)")
    parser.add_argument("--families", required=True, help="쉼표로 구분한 모델 (예: lgbm,ridge)")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    tuner = Tuner(args.jobs)
    old = json.loads(TUNE.read_text(encoding="utf-8")) if TUNE.exists() else {"results": []}
    results = {r["family"]: r for r in old["results"]}
    for fam in [f.strip() for f in args.families.split(",")]:
        results[fam] = tuner.tune(fam)
        TUNE.write_text(json.dumps({"experiments": [r["experiment"] for r in results.values()], "results": list(results.values()),
                                    "min_gain": MIN_GAIN, "max_features": MAX_FEATURES, "lookbacks": LOOKBACKS, "samples": SAMPLES,
                                    "grid_size": len(LGBM_GRID)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"모두 {tuner.n_runs}번 실행. 저장: {TUNE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
