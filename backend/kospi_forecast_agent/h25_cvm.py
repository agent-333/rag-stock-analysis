"""25거래일 예측 4차: 고르는 기준을 MAPE 로 바꿔 5개 검증 구간에서 설정을 다시 고릅니다.

  python h25_cvm.py score                            # 이미 저장된 1차 후보의 예측을 구간별 MAPE 로 채점 (모델을 다시 돌리지 않음)
  python h25_cvm.py tune --families ridge,var,lgbm   # 변수 더해 가기·설정값 찾기를 MAPE 점수로 다시
  python h25_cvm.py select                           # 점수로 모델군별 설정과 최종 설정을 고름 -> outputs_h25/cvm_selected.json
  python h25_cvm.py test [--jobs 5]                  # 고른 설정을 평가 구간에서 채점 -> outputs_h25_testcvm

왜 다시 하는가
- 3번 메뉴(h25_cv.py)는 Pinball(예측 범위 전체의 오차)로 골랐습니다. 평가 잣대를 MAPE(가운데 선의 오차)로 바꿨으므로 고르는 기준도 맞춥니다.

고르는 규칙 (평가 구간을 다시 보기 전에 정해 둠)
- 구간마다 상대 MAPE = 그 설정의 MAPE / 같은 구간 이동평균 30일의 MAPE. 설정의 점수는 5개 구간의 평균입니다.
  (나누는 값은 한 구간 안에서 모든 설정에 똑같습니다. 크게 출렁인 구간 하나가 점수를 좌우하지 않도록 구간의 무게를 맞추는 역할만 합니다.)
- 모델군마다 점수가 가장 낮은 설정 하나, 그리고 전체에서 점수가 가장 낮은 설정('최종 선택')을 고릅니다.
- 이동평균(기준선)과 앙상블은 고르는 대상이 아닙니다. 랜덤워크는 이제 기준선이 아니므로 고를 수 있는 후보입니다.
  EWMA·GARCH 변동성 모델은 가운데 선이 랜덤워크와 같아 MAPE 도 같으므로, 최종 선택에서는 랜덤워크 하나로 칩니다.
- 2차 최적화에서 변수나 설정값을 바꾸는 것은 점수가 0.3% 넘게 좋아지고, 5개 구간 가운데 4개 이상에서 좋아질 때만 받아들입니다 (3번 메뉴와 같은 문턱).

미래 정보: 모든 예측은 그 시점까지의 자료로만 학습합니다. 평가 구간(2025-09 이후)의 성적은 고르는 데 쓰지 않습니다.
주의: 평가 구간의 MAPE 는 이미 한 번 보았습니다(5번 메뉴). 그래서 규칙을 3번 메뉴와 똑같이 두고 점수만 바꿨습니다.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from h25_config import CV_FOLDS  # noqa: E402
from h25_cv import KEEP_AFTER_FIRST, LGBM_GRID, LOOKBACKS, MAX_FEATURES, MIN_FOLDS, MIN_GAIN, SAMPLES, Lab, Tuner, show  # noqa: E402
from h25_mape import OUT as MAPE_OUT  # noqa: E402
from h25_mape import add_errors, ma_frames  # noqa: E402
from h25_run import CVM_TUNE, OUT, candidates, exp_cfg, exp_cols, tuned_experiments  # noqa: E402
from h25_run import run as run_stage  # noqa: E402
from src.evaluation.metrics import test_only  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.models.registry import available_models, model_classes  # noqa: E402

CVM_SELECTED = OUT / "cvm_selected.json"
KEYS = ["model", "family", "lookback", "feature_set"]
SCALE = ("ma", 30)                    # 구간의 무게를 맞추는 데 쓰는 기준선 (이동평균 30일)
SAME_MID = ("naive", "vol", "garch")  # 가운데 선이 '오늘 종가 그대로'인 것들 (MAPE 가 서로 같음)


def fold_mape(fin: pd.DataFrame, fold_of: np.ndarray) -> pd.DataFrame:
    """예측 표(finalize 결과)를 구간별 MAPE 로 줄입니다. 가운데 선만 보므로 구간 보정(ACI)과는 무관합니다."""
    t = test_only(fin)
    sc = add_errors(t)
    sc["fold"] = fold_of[t["origin_idx"].to_numpy()]
    return sc.groupby("fold").agg(n=("ape", "size"), MAPE=("ape", "mean"), bias=("pe", "mean")).reset_index()


def _cvm_one(exp: dict, values: np.ndarray, names: list[str], cols: list[str], plan, cfg: dict, mode: str, cache: str,
             close: np.ndarray, dates: pd.DatetimeIndex, fold_of: np.ndarray) -> tuple[dict, float, pd.DataFrame]:
    """실험 하나를 전체 구간에서 돌리고(저장된 예측이 있으면 그대로 읽고) 구간별 MAPE 를 돌려줍니다 (다른 프로세스에서 실행)."""
    import torch

    torch.set_num_threads(2)
    cls = model_classes(extra=True)[exp["model"]]
    t0 = time.time()
    raw = run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], [names.index(n) for n in cols], cols, values, plan,
                  exp_cfg(cfg, exp), mode, Path(cache))
    meta = {"model": cls.name, "family": exp["model"], "lookback": exp["lookback"], "feature_set": exp["feature_set"]}
    fs = fold_mape(finalize(raw, meta, False, close, dates, values[:, 0], plan, cfg), fold_of)
    for k, v in meta.items():
        fs[k] = v
    return exp, time.time() - t0, fs


class LabM(Lab):
    """h25_cv.Lab 과 같은 자료·계획. 채점만 MAPE 로 하고, 결과 파일 이름이 다릅니다."""

    def __init__(self, mode: str) -> None:
        super().__init__(mode)
        self.tune_file = CVM_TUNE if mode == "full" else self.out / "cvm_tune.json"
        self.selected_file = CVM_SELECTED if mode == "full" else self.out / "cvm_selected.json"

    def job(self, exp: dict, cache: str):
        from joblib import delayed

        cols = exp_cols(exp, self.sets)
        return delayed(_cvm_one)(exp, self.values, self.names, cols, self.plan, self.cfg, self.mode, str(self.out / cache), self.c["close"],
                                 self.dates, self.fold_of)


def source_of(feature_set: str, family: str) -> str:
    fs = str(feature_set)
    if family == "ma":
        return "기준선"
    return "MAPE 2차" if fs.startswith("cvm_") else "Pinball 2차" if fs.startswith("cv_") else "구간 하나 2차" if fs.startswith("tuned_") else "1차"


def score(mode: str) -> int:
    """1차 후보(미리 정한 조합 × 입력 기간 × 모델)와 견줄 설정의 저장된 예측을 구간별 MAPE 로 채점합니다."""
    lab = LabM(mode)
    models, _ = available_models(lab.cfg)
    exps = candidates(lab.cfg, lab.sets, list(models)) + (tuned_experiments(include_cv=True) if mode == "full" else [])
    t0 = time.time()
    tables, missing = [], []
    for e in exps:
        path = lab.out / "raw" / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet"
        if not path.exists():
            missing.append(path.name)
            continue
        meta = {"model": models[e["model"]].name, "family": e["model"], "lookback": e["lookback"], "feature_set": e["feature_set"]}
        fin = finalize(pd.read_parquet(path), meta, False, lab.c["close"], lab.dates, lab.values[:, 0], lab.plan, lab.cfg)
        tables.append(fold_mape(fin, lab.fold_of).assign(**meta))
    for fin in ma_frames(lab.c, MAPE_OUT / ("raw_cv" if mode == "full" else "raw_cv_smoke"), use_aci=False):
        m = fin.iloc[0]
        tables.append(fold_mape(fin, lab.fold_of).assign(model=m["model"], family="ma", lookback=int(m["lookback"]), feature_set="target_only"))
    table = pd.concat(tables, ignore_index=True)
    table["source"] = [source_of(fs, fam) for fs, fam in zip(table.feature_set, table.family)]
    table.to_csv(lab.out / "fold_mape.csv", index=False, encoding="utf-8-sig")
    print(f"[cvm/{mode}] 설정 {len(tables)}개를 구간별 MAPE 로 채점 ({time.time() - t0:.0f}초). 저장된 예측이 없어 건너뛴 것 {len(missing)}개 {missing[:5]}")
    show(summary(table).head(25))
    return 0


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """구간별 성적표 -> 설정마다 한 줄 (구간별 상대 MAPE, 평균, 가장 나빴던 구간, 이동평균 3종·랜덤워크를 이긴 구간 수)."""
    ma = table[table.family == "ma"]
    scale = ma[ma.lookback == SCALE[1]].set_index("fold").MAPE
    ma_best = ma.groupby("fold").MAPE.min()
    nv = table[table.family == "naive"].set_index("fold").MAPE
    t = table.copy()
    t["rel"] = t.MAPE / t.fold.map(scale)
    t["beats_ma"] = t.MAPE < t.fold.map(ma_best) - 1e-12
    t["beats_naive"] = t.MAPE < t.fold.map(nv) - 1e-12
    wide = t.pivot_table(index=KEYS, columns="fold", values="rel", sort=False)
    wide.columns = [f"rel_{int(k)}" for k in wide.columns]
    g = t.groupby(KEYS, sort=False)
    out = wide.join(g.agg(cv_mean=("rel", "mean"), cv_worst=("rel", "max"), cv_best=("rel", "min"), mape_mean=("MAPE", "mean"),
                          wins_ma=("beats_ma", "sum"), wins_naive=("beats_naive", "sum"), source=("source", "first"))).reset_index()
    return out.sort_values("cv_mean", kind="mergesort").reset_index(drop=True)


def all_scores(lab: Lab) -> pd.DataFrame:
    """1차 성적표에 MAPE 2차 최적화 설정의 성적을 더한 것."""
    table = pd.read_csv(lab.out / "fold_mape.csv")
    extra = lab.out / "fold_mape_tuned.csv"
    if extra.exists():
        more = pd.read_csv(extra)
        more["source"] = [source_of(fs, fam) for fs, fam in zip(more.feature_set, more.family)]
        table = pd.concat([table, more], ignore_index=True)
    return table


class TunerM(Tuner):
    """h25_cv.Tuner 의 절차(변수 더해 가기 -> 입력 기간 -> 학습 표본 수 -> LightGBM 설정값)를 그대로 쓰고, 점수만 상대 MAPE 로 바꿉니다.

    시험해 보는 설정의 예측은 3번 메뉴와 같은 폴더(tune_raw)에 저장합니다. 같은 설정이면 점수가 달라도 예측은 같으므로 다시 돌리지 않습니다.
    """

    prefix = "cvm"

    def __init__(self, mode: str, jobs: int, zs_jobs: int) -> None:
        from joblib import Parallel

        self.lab = LabM(mode)
        self.pools = {False: Parallel(n_jobs=jobs, backend="loky"), True: Parallel(n_jobs=zs_jobs, backend="loky")}
        first = pd.read_csv(self.lab.out / "fold_mape.csv")
        ma = first[(first.family == SCALE[0]) & (first.lookback == SCALE[1])]
        self.scale = ma.sort_values("fold").MAPE.to_numpy()
        self.first = summary(first)
        self.first = self.first[self.first.source == "1차"].reset_index(drop=True)   # 시작점은 미리 정한 후보 가운데 점수가 가장 좋은 설정
        self.n_runs = 0

    def run(self, exps: list[dict], cache: str = "tune_raw") -> list[tuple[dict, np.ndarray, pd.DataFrame]]:
        """실험들을 돌려 (실험, 구간별 상대 MAPE, 구간별 지표) 를 돌려줍니다."""
        from h25_run import ZERO_SHOT

        self.n_runs += len(exps)
        res = self.pools[exps[0]["model"] in ZERO_SHOT](self.lab.job(e, cache) for e in exps)
        return [(e, fs.sort_values("fold").MAPE.to_numpy() / self.scale, fs) for e, _, fs in res]


def tune(mode: str, jobs: int, zs_jobs: int, families: list[str]) -> int:
    tuner = TunerM(mode, jobs, zs_jobs)
    lab = tuner.lab
    old = json.loads(lab.tune_file.read_text(encoding="utf-8")) if lab.tune_file.exists() else {"results": []}
    results = {r["family"]: r for r in old["results"]}
    for fam in families:
        results[fam] = tuner.tune(fam)
        lab.tune_file.write_text(json.dumps({"experiments": [r["experiment"] for r in results.values()], "results": list(results.values()),
                                             "metric": "MAPE", "scale": f"이동평균 {SCALE[1]}일", "min_gain": MIN_GAIN, "min_folds": MIN_FOLDS,
                                             "max_features": 6, "max_features_by_family": MAX_FEATURES, "keep_after_first": 12,
                                             "keep_after_first_by_family": KEEP_AFTER_FIRST, "lookbacks": LOOKBACKS, "samples": SAMPLES,
                                             "grid_size": len(LGBM_GRID)}, ensure_ascii=False, indent=1), encoding="utf-8")
        rows = [pd.DataFrame(r["scores"]) for r in results.values()]
        pd.concat(rows, ignore_index=True).to_csv(lab.out / "fold_mape_tuned.csv", index=False, encoding="utf-8-sig")
    print(f"모두 {tuner.n_runs}번 실행(저장된 예측을 다시 쓴 것 포함). 저장: {lab.tune_file}")
    return 0


def select(mode: str) -> int:
    """구간 평균 점수(상대 MAPE)로 모델군별 설정과 최종 설정을 고릅니다."""
    lab = LabM(mode)
    board = summary(all_scores(lab))
    usable = board[board.source.isin(["1차", "MAPE 2차"])]          # 다른 기준으로 찾았던 2차 설정과 기준선(이동평균)은 견줌으로만 둡니다
    real = usable[usable.family != "naive"]
    picked: dict[tuple, str] = {}

    def add(row, role: str) -> None:
        picked.setdefault((row.family, int(row.lookback), row.feature_set), role)

    add(board[board.family == "naive"].iloc[0], "랜덤워크")
    for _, g in real.groupby("family", sort=False):
        best = g.iloc[0]
        add(best, "모델군 최고")
        if (g.source != "1차").any() and (g.source == "1차").any():   # 2차 최적화를 한 모델은 1차 최고와 2차 설정을 둘 다 평가에 올려 견줍니다
            one, two = g[g.source == "1차"].iloc[0], g[g.source != "1차"].iloc[0]
            rels = [f"rel_{k}" for k in range(1, CV_FOLDS + 1)]
            if np.allclose(one[rels].to_numpy(float), two[rels].to_numpy(float), rtol=0, atol=1e-9):
                continue   # 2차에서 아무것도 바뀌지 않은 모델: 같은 예측을 두 번 올리지 않습니다
            add(one, "견줌: 1차 최고")
            add(two, "견줌: MAPE 2차")
    mid = real[~real.family.isin(SAME_MID)]                          # 가운데 선을 스스로 예측하는 설정
    for _, row in mid.head(5).iterrows():
        add(row, "MAPE 상위 5")
    final = usable[~usable.family.isin(("vol", "garch"))].iloc[0]    # 점수가 같으면 랜덤워크로 칩니다 (정렬이 순서를 지키고, 랜덤워크가 먼저 채점됨)
    rank = {(r.family, int(r.lookback), r.feature_set): i + 1 for i, r in enumerate(usable.itertuples())}   # 고를 수 있는 후보 안에서의 순위
    exps = []
    for (fam, lb, fs), role in picked.items():
        at = (board.family == fam) & (board.lookback == lb) & (board.feature_set == fs)
        v = board[at].iloc[0]
        exps.append({"model": fam, "lookback": lb, "feature_set": fs, "role": role, "source": v.source, "cv_mean": float(v.cv_mean), "cv_worst": float(v.cv_worst),
                     "mape_mean": float(v.mape_mean), "wins_ma": int(v.wins_ma), "wins_naive": int(v.wins_naive),
                     "rels": [float(v[f"rel_{k}"]) for k in range(1, CV_FOLDS + 1)], "cv_rank": rank.get((fam, lb, fs))})
    board.to_csv(lab.out / "cvm_board.csv", index=False, encoding="utf-8-sig")
    nv = board[board.family == "naive"].iloc[0]
    lab.selected_file.write_text(json.dumps({
        "rule": f"5개 검증 구간의 상대 MAPE(이동평균 {SCALE[1]}일 대비) 평균이 가장 낮은 설정을 모델군마다 하나씩, 전체에서 하나(최종 선택)",
        "n_candidates": int(len(usable)), "n_first": int((board.source == "1차").sum()), "experiments": exps,
        "final": {"model": final.family, "lookback": int(final.lookback), "feature_set": final.feature_set, "cv_mean": float(final.cv_mean),
                  "cv_worst": float(final.cv_worst), "mape_mean": float(final.mape_mean), "source": final.source},
        "naive": {"cv_mean": float(nv.cv_mean), "mape_mean": float(nv.mape_mean), "rels": [float(nv[f"rel_{k}"]) for k in range(1, CV_FOLDS + 1)]},
        "n_beat_naive_mean": int((mid.cv_mean < nv.cv_mean - 1e-12).sum()), "n_mid": int(len(mid)),
        "n_beat_naive_all": int((mid.wins_naive == CV_FOLDS).sum())}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"후보 {len(usable)}개. 최종 선택: {final.family} L{int(final.lookback)} {final.feature_set} (구간 평균 {final.cv_mean:.4f}, 가장 나빴던 구간 {final.cv_worst:.4f}). "
          f"랜덤워크 {nv.cv_mean:.4f}")
    show(pd.DataFrame(exps).drop(columns=["rels"]))
    print("\n구간 평균 상위 20")
    show(usable.head(20))
    return 0


def test(mode: str, jobs: int) -> int:
    """고른 설정을 평가 구간에서 채점합니다. 이미 평가 실행에 있는 설정은 그 예측을 그대로 가져다 씁니다 (같은 설정·같은 구간)."""
    new = ROOT / "outputs_h25_testcvm" / mode / "raw"
    new.mkdir(parents=True, exist_ok=True)
    copied = 0
    for e in json.loads(CVM_SELECTED.read_text(encoding="utf-8"))["experiments"]:
        name = f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet"
        for old in (ROOT / "outputs_h25_test" / mode / "raw", ROOT / "outputs_h25_testcv" / mode / "raw"):
            if (old / name).exists() and not (new / name).exists():
                shutil.copy2(old / name, new / name)
                copied += 1
    print(f"기존 평가 실행에서 가져온 예측 {copied}개")
    return run_stage("testcvm", mode, jobs, selected=CVM_SELECTED)


def main() -> int:
    parser = argparse.ArgumentParser(description="25거래일 예측: 여러 검증 구간에서 MAPE 로 고르기")
    parser.add_argument("stage", choices=["score", "tune", "select", "test"])
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--jobs", type=int, default=7, help="동시에 돌리는 실험 수 (학습형 모델)")
    parser.add_argument("--zs-jobs", type=int, default=4, help="동시에 돌리는 실험 수 (사전학습 모델, 메모리를 많이 씀)")
    parser.add_argument("--families", default="", help="쉼표로 구분한 모델 (tune 에서 꼭 적습니다)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    if args.stage == "score":
        return score(args.mode)
    if args.stage == "tune":
        return tune(args.mode, args.jobs, args.zs_jobs, fams)
    if args.stage == "select":
        return select(args.mode)
    return test(args.mode, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
