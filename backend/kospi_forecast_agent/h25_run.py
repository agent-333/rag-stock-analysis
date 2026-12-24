"""25거래일 예측 실험 실행: 검증(고르기) -> 선정 -> 평가(성적 매기기).

  python h25_run.py valid [--mode smoke] [--jobs 5]   # 모든 후보(모델 × 입력 기간 × 입력 조합)를 검증 구간에서 실행
  python h25_run.py select                             # 검증 성적으로 모델군별 최고 설정을 고름 -> outputs_h25/selected.json
  python h25_run.py test  [--jobs 5]                   # 고른 설정만 평가 구간에서 실행 (기존 입력 조합·변수 없음 조합도 견주려고 함께 실행)
  python h25_run.py stress [--jobs 5]                  # 같은 설정을 과거 급변기(2020년)에서 실행. 예측 구간 기법 비교(uncertainty_lab.py)에 씁니다

원칙
- 고르는 일은 검증 구간(평가 구간보다 앞)에서만 합니다. 평가 구간의 성적은 고르는 데 쓰지 않습니다.
- 입력 조합은 h25_config.py 가 검증 구간보다 앞선 자료로 정해 둔 것을 두 실행이 똑같이 씁니다.
- 예측은 기존 실행기(run_raw)를 그대로 씁니다. 실험끼리는 서로 영향이 없으므로 여러 개를 동시에 돌립니다.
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

from src.evaluation.metrics import evaluate, test_only  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.registry import available_models, model_classes  # noqa: E402

OUT = ROOT / "outputs_h25"
SETS_FILE = ROOT / "configs" / "h25_feature_sets.json"
SELECTED = OUT / "selected.json"
TUNE = OUT / "tune.json"
CV_TUNE = OUT / "cv_tune.json"               # 여러 검증 구간으로 찾은 2차 최적화 설정 (h25_cv.py tune)
CVM_TUNE = OUT / "cvm_tune.json"             # 같은 일을 MAPE 점수로 다시 한 것 (h25_cvm.py tune)
ZERO_SHOT = ("chronos3", "timesfm")
FIXED = ("naive", "vol", "garch")           # 입력 변수를 쓰지 않는 모델 (조합·입력 기간을 바꿔도 의미가 없음)
MAX_COVARIATES = 12                          # 사전학습 모델에 넣는 변수 수의 상한 (많으면 구간이 비정상적으로 넓어졌음)
log = logging.getLogger("kospi_agent")


def config_path(stage: str) -> str:
    return str(ROOT / "configs" / f"experiment_h25_{stage}.yaml")


def candidates(cfg: dict, sets: dict[str, list[str]], families: list[str]) -> list[dict]:
    """검증에서 돌릴 모든 후보."""
    lbs = cfg["lookbacks"]
    out = []
    for fam in families:
        if fam == "naive":
            out.append({"model": fam, "lookback": lbs[0], "feature_set": "target_only"})
        elif fam in FIXED:
            out.append({"model": fam, "lookback": lbs[-1], "feature_set": "target_only"})
        else:
            for lb in lbs:
                for name, cols in sets.items():
                    if fam == "gnn" and len(cols) < 2:
                        continue  # 변수 사이의 그래프를 배우는 모델이라 변수가 하나면 쓸 수 없음
                    if fam in ZERO_SHOT and len(cols) - 1 > MAX_COVARIATES:
                        continue
                    out.append({"model": fam, "lookback": lb, "feature_set": name})
    return out


def exp_cfg(cfg: dict, exp: dict) -> dict:
    """실험에 따로 적힌 설정값(kwargs)과 학습 표본 수(max_samples)를 반영한 설정."""
    if not exp.get("kwargs") and not exp.get("max_samples"):
        return cfg
    out = dict(cfg)
    if exp.get("kwargs"):
        mk = dict(cfg.get("model_kwargs", {}))
        mk[exp["model"]] = {**mk.get(exp["model"], {}), **exp["kwargs"]}
        out["model_kwargs"] = mk
    if exp.get("max_samples"):
        out["train"] = {**cfg["train"], "max_samples": int(exp["max_samples"])}
    return out


def exp_cols(exp: dict, sets: dict[str, list[str]]) -> list[str]:
    return exp.get("cols") or sets[exp["feature_set"]]


def tuned_experiments(include_cv: bool = False, include_cvm: bool = False) -> list[dict]:
    """2차 최적화(h25_tune.py)가 찾은 설정. include_cv 이면 여러 검증 구간으로 찾은 것(h25_cv.py tune)도,
    include_cvm 이면 MAPE 점수로 찾은 것(h25_cvm.py tune)도 더합니다. 없으면 빈 목록."""
    out = json.loads(TUNE.read_text(encoding="utf-8"))["experiments"] if TUNE.exists() else []
    if include_cv and CV_TUNE.exists():
        out = out + json.loads(CV_TUNE.read_text(encoding="utf-8"))["experiments"]
    if include_cvm and CVM_TUNE.exists():
        out = out + json.loads(CVM_TUNE.read_text(encoding="utf-8"))["experiments"]
    return out


def _one(exp: dict, values: np.ndarray, names: list[str], cols: list[str], plan, cfg: dict, mode: str, cache: str) -> tuple[dict, float]:
    """실험 하나를 돌립니다 (다른 프로세스에서 실행)."""
    import torch

    torch.set_num_threads(2)
    cls = model_classes(extra=True)[exp["model"]]
    t0 = time.time()
    run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], [names.index(n) for n in cols], cols, values, plan, exp_cfg(cfg, exp), mode, Path(cache))
    return exp, time.time() - t0


def run(stage: str, mode: str, jobs: int, selected: Path = SELECTED) -> int:
    """stage 의 설정으로 실험을 돌려 채점합니다. valid 가 아니면 selected 파일에 적힌 설정만 돌립니다."""
    from joblib import Parallel, delayed

    c = nodes.context(config_path(stage), mode)
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    out = c["out"]
    sets = json.loads(SETS_FILE.read_text(encoding="utf-8"))["sets"]
    models, skipped = available_models(cfg)
    tuned = {(e["model"], e["lookback"], e["feature_set"]): e for e in tuned_experiments(include_cv=stage in ("testcv", "testcvm"), include_cvm=stage == "testcvm")}
    if stage == "valid":
        exps = candidates(cfg, sets, list(models)) + (list(tuned.values()) if mode == "full" else [])
    else:
        exps = [tuned.get((e["model"], e["lookback"], e["feature_set"]), {k: e[k] for k in ("model", "lookback", "feature_set")})
                for e in json.loads(selected.read_text(encoding="utf-8"))["experiments"]]
        exps = [e for e in exps if e["model"] in models]
    names, values = list(mat.columns), mat.to_numpy()
    cache = out / "raw"
    dates = mat.index
    print(f"[{stage}/{mode}] 실험 {len(exps)}개, 시점 {len(plan.origins)}개 (준비 {plan.n_warmup}, 평가 {len(plan.test_origins)}, 이후 {plan.n_holdout}), "
          f"평가 {dates[plan.test_origins[0]]:%Y-%m-%d} ~ {dates[plan.test_origins[-1]]:%Y-%m-%d}, 건너뛴 모델 {list(skipped) or '없음'}", flush=True)
    t0 = time.time()
    slow = [e for e in exps if e["model"] in ZERO_SHOT]
    fast = [e for e in exps if e["model"] not in ZERO_SHOT]
    done = Parallel(n_jobs=jobs, backend="loky", verbose=0)(
        delayed(_one)(e, values, names, exp_cols(e, sets), plan, cfg, mode, str(cache)) for e in fast)
    print(f"  학습형 모델 {len(done)}개 완료 ({time.time() - t0:.0f}초). 가장 오래 걸린 것: "
          + ", ".join(f"{e['model']} L{e['lookback']} {e['feature_set']} {s:.0f}초" for e, s in sorted(done, key=lambda x: -x[1])[:3]), flush=True)
    for i, e in enumerate(slow, 1):   # 사전학습 모델은 모델을 한 번만 읽어 두고 차례로 (메모리를 많이 씀)
        t1 = time.time()
        cols = exp_cols(e, sets)
        run_raw(models[e["model"]], e["model"], e["lookback"], e["feature_set"], [names.index(n) for n in cols], cols, values, plan, exp_cfg(cfg, e), mode, cache)
        print(f"  사전학습 {i}/{len(slow)}: {e['model']} L{e['lookback']} {e['feature_set']} {time.time() - t1:.0f}초", flush=True)

    # ---- 구간 보정(ACI), 원지수 복원, 앙상블, 평가
    frames = []
    for e in exps:
        cls = models[e["model"]]
        raw = pd.read_parquet(cache / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet")
        meta = {"model": cls.name, "family": e["model"], "lookback": e["lookback"], "feature_set": e["feature_set"]}
        frames.append(finalize(raw, meta, e["model"] != "naive", c["close"], mat.index, values[:, 0], plan, cfg))  # 기준선만 보정하지 않음
    ens, ens_info = nodes.build_ensemble(frames, c)
    # 두 번째 기준선: 랜덤워크에 다른 모델과 같은 구간 보정(ACI)을 적용한 것. '모델이 좋은 것'과 '구간 보정이 좋은 것'을 가르려고 둡니다.
    # (앙상블에는 넣지 않습니다. MASE·Pinball 의 기준은 보정하지 않은 랜덤워크 그대로입니다.)
    nv = next(e for e in exps if e["model"] == "naive")
    nv_raw = pd.read_parquet(cache / f"naive_L{nv['lookback']}_{nv['feature_set']}.parquet")
    nv_aci = finalize(nv_raw, {"model": "랜덤워크 + ACI", "family": "naive_aci", "lookback": nv["lookback"], "feature_set": "target_only"},
                      True, c["close"], mat.index, values[:, 0], plan, cfg)
    pred = pd.concat(frames + [nv_aci, ens], ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    board, by_h = evaluate(test_only(pred))
    board.to_csv(out / "leaderboard.csv", index=False, encoding="utf-8-sig")
    by_h.to_csv(out / "leaderboard_by_horizon.csv", index=False, encoding="utf-8-sig")
    (out / "run.json").write_text(json.dumps({
        "stage": stage, "mode": mode, "experiments": exps, "skipped": skipped, "ensemble": ens_info, "seconds": round(time.time() - t0),
        "test_first": f"{dates[plan.test_origins[0]]:%Y-%m-%d}", "test_last": f"{dates[plan.test_origins[-1]]:%Y-%m-%d}",
        "test_last_target": f"{dates[plan.test_origins[-1] + cfg['horizon']]:%Y-%m-%d}", "n_test": int(len(plan.test_origins)),
        "n_warmup": int(plan.n_warmup), "n_holdout": int(plan.n_holdout), "data_first": f"{dates[0]:%Y-%m-%d}", "data_last": f"{dates[-1]:%Y-%m-%d}",
        "difference": c["audit"]["difference"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    # 실사례 페이지(make_page.build_case)가 읽는 요약. 실사례(평가 구간 이후)의 모델은 평가 구간의 성적으로 고릅니다.
    chosen_until = f"{dates[plan.test_origins[-1] + cfg['horizon']]:%Y-%m-%d}"   # 실사례의 모델은 이 날짜까지의 성적으로 고릅니다
    (out / "summary.json").write_text(json.dumps({"audit": {"test_last": f"{dates[plan.test_origins[-1]]:%Y-%m-%d}", "test_last_target": chosen_until}},
                                                 ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(f"\n[{stage}] 전체 {time.time() - t0:.0f}초. Pinball 상위 12개")
    print(board.head(12)[["model", "family", "lookback", "feature_set", "MASE", "Pinball", "PICP90", "DA", "Width90"]].round(3).to_string(index=False))
    if stage == "test":
        importance(c, exps, sets, models)
    return 0


def select() -> int:
    """검증 성적(Pinball: 분위수 예측 전체의 오차)으로 모델군별 최고 설정을 고릅니다."""
    board = pd.read_csv(ROOT / "outputs_h25_valid" / "full" / "leaderboard.csv")
    sets = json.loads(SETS_FILE.read_text(encoding="utf-8"))["sets"]
    real = board[~board.family.isin(["naive", "naive_aci", "ensemble"])]
    picked: dict[tuple, dict] = {("naive", int(board[board.family == "naive"].lookback.iloc[0]), "target_only"): {"role": "기준선"}}

    def add(row, role: str) -> None:
        key = (row.family, int(row.lookback), row.feature_set)
        picked.setdefault(key, {"role": role})

    for fam, g in real.groupby("family", sort=False):
        best = g.sort_values("Pinball").iloc[0]
        add(best, "모델군 최고")
        refs = [("base_11", "견줌: 기존 11개"), ("target_only", "견줌: 변수 없음")]
        if str(best.feature_set).startswith("tuned_"):   # 2차 최적화 설정이 뽑혔으면, 1차에서 가장 좋았던 설정도 함께 평가해 견줍니다
            first = g[~g.feature_set.astype(str).str.startswith("tuned_")].sort_values("Pinball")
            if len(first):
                add(first.iloc[0], "견줌: 1차 최고")
        for ref, role in refs:   # 같은 모델에서 입력 조합만 바꾼 것 (입력 기간은 고른 설정과 같게, 없으면 그 조합에서 가장 좋은 것)
            other = g[(g.lookback == best.lookback) & (g.feature_set == ref)]
            if not len(other):
                other = g[g.feature_set == ref].sort_values("Pinball")
            if len(other):
                add(other.iloc[0], role)
    for _, row in real.sort_values("Pinball").head(5).iterrows():
        add(row, "검증 상위 5")
    for _, row in real.sort_values("MASE").head(3).iterrows():
        add(row, "검증 MASE 상위 3")
    exps = []
    for (fam, lb, fs), info in picked.items():
        v = board[(board.family == fam) & (board.lookback == lb) & (board.feature_set == fs)].iloc[0]
        exps.append({"model": fam, "lookback": lb, "feature_set": fs, "role": info["role"], "valid_MASE": float(v.MASE),
                     "valid_Pinball": float(v.Pinball), "valid_PICP90": float(v.PICP90), "valid_rank": int(board.index[(board.family == fam) & (board.lookback == lb) & (board.feature_set == fs)][0]) + 1})
    OUT.mkdir(exist_ok=True)
    SELECTED.write_text(json.dumps({"rule": "검증 구간 Pinball 이 가장 낮은 설정을 모델군마다 하나씩", "n_candidates": int(len(board)),
                                    "experiments": exps}, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(exps).round(3).to_string(index=False))
    return 0


def importance(c: dict, exps: list[dict], sets: dict, models: dict) -> None:
    """고른 설정마다 평가 구간의 마지막 시점에서 다시 학습해 변수 영향력(D+1, D+H)을 뽑습니다."""
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    roles = {(e["model"], e["lookback"], e["feature_set"]): e.get("role", "") for e in json.loads(SELECTED.read_text(encoding="utf-8"))["experiments"]}
    names = list(mat.columns)
    rows = []
    for e in exps:
        if roles.get((e["model"], e["lookback"], e["feature_set"])) != "모델군 최고" or e["model"] in FIXED:
            continue
        cols = exp_cols(e, sets)
        if len(cols) < 2:
            continue
        hist = mat.to_numpy()[: int(plan.test_origins[-1]) + 1][:, [names.index(n) for n in cols]]
        cls = models[e["model"]]
        model = cls(e["lookback"], cfg["horizon"], cfg["quantiles"], cols, max_samples=exp_cfg(cfg, e)["train"]["max_samples"], seed=cfg["train"]["seed"],
                    epochs=cfg["train"]["deep_epochs"]["full"], batch_size=cfg["train"]["batch_size"],
                    **exp_cfg(cfg, e).get("model_kwargs", {}).get(e["model"], {})).fit(hist)
        for hz, imp in model.get_feature_importance().items():
            rows += [{"family": e["model"], "model": cls.name, "lookback": e["lookback"], "feature_set": e["feature_set"], "horizon": hz,
                      "feature": f, "importance": v} for f, v in imp.items()]
    pd.DataFrame(rows).to_csv(c["out"] / "xai_importance.csv", index=False, encoding="utf-8-sig")
    print(f"변수 영향력 저장: {len(rows)}행")


def main() -> int:
    parser = argparse.ArgumentParser(description="25거래일 예측 실험")
    parser.add_argument("stage", choices=["valid", "select", "test", "stress"])
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--jobs", type=int, default=5, help="동시에 돌리는 실험 수 (학습형 모델)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    return select() if args.stage == "select" else run(args.stage, args.mode, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
