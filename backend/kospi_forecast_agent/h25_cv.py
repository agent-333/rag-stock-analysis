"""25거래일 예측 3차: 검증 구간 하나가 아니라 여러 시기에서 고르게 좋았던 설정을 고릅니다.

  python h25_cv.py run    [--jobs 7] [--zs-jobs 4]      # 모든 후보를 2020-01 ~ 2025-08 의 모든 거래일에서 실행하고 5개 구간으로 나눠 채점
  python h25_cv.py tune   --families ridge,var,lgbm      # 변수 더해 가기·설정값 찾기를 5개 구간의 평균 성적으로 다시
  python h25_cv.py select                                # 구간 평균 성적으로 모델군별 설정과 최종 설정을 고름 -> outputs_h25/cv_selected.json
  python h25_cv.py test   [--jobs 5]                     # 고른 설정을 평가 구간에서 채점 -> outputs_h25_testcv

왜 다시 하는가
- 검증 구간 하나(2024-07 ~ 2025-08)에서 고른 설정은 평가 구간에서 순위가 뒤집혔습니다 (그 구간에만 맞춰진 것).
- 그래서 고르는 구간을 5개로 늘렸습니다. 2020-01-02 부터 기존 검증 구간의 끝까지를 같은 길이로 5등분한 것입니다.

고르는 규칙 (평가 구간을 보기 전에 정해 둠)
- 구간마다 상대 Pinball = 그 설정의 Pinball / 같은 구간 랜덤워크의 Pinball. 설정의 점수는 5개 구간의 평균입니다.
- 모델군마다 점수가 가장 낮은 설정 하나, 그리고 전체에서 점수가 가장 낮은 설정('최종 선택')을 고릅니다.
- 2차 최적화에서 변수나 설정값을 바꾸는 것은 점수가 0.3% 넘게 좋아지고, 5개 구간 가운데 4개 이상에서 좋아질 때만 받아들입니다.

미래 정보: 모든 예측은 그 시점까지의 자료로만 학습합니다(기존 실행기 그대로). 평가 구간(2025-09 이후)의 성적은 고르는 데 쓰지 않습니다.
주의: 미리 정해 둔 입력 조합(안정성 선별, deep EDA 조합)은 2024-05 까지의 자료를 보고 만든 것이라, 앞쪽 구간에서의 성적은 실제보다 좋게 보일 수 있습니다.
"""
from __future__ import annotations

import argparse
import itertools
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
from h25_run import CV_TUNE, OUT, SETS_FILE, ZERO_SHOT, candidates, config_path, exp_cfg, exp_cols, tuned_experiments  # noqa: E402
from h25_run import run as run_stage  # noqa: E402
from src.evaluation.metrics import score_rows, test_only  # noqa: E402
from src.evaluation.rolling import finalize, run_raw  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.registry import available_models, model_classes  # noqa: E402

CV_SELECTED = OUT / "cv_selected.json"
KEYS = ["model", "family", "lookback", "feature_set"]
MIN_GAIN = 0.003          # 2차 최적화: 평균 점수가 이 비율보다 덜 좋아지면 받아들이지 않음
MIN_FOLDS = 4             # 2차 최적화: 5개 구간 가운데 이만큼 이상에서 좋아져야 받아들임
MAX_FEATURES = {"chronos3": 4}   # 더하는 변수 수의 상한 (없으면 6)
KEEP_AFTER_FIRST = {"chronos3": 8}   # 첫 단계 성적 상위 몇 개만 다음 단계의 후보로 남길지 (없으면 12). 계산을 줄이려고 둡니다
LOOKBACKS = [20, 30, 60, 120, 250]
SAMPLES = [500, 1000, 2000]
LGBM_GRID = [{"params": {"num_leaves": nl, "learning_rate": lr, "min_data_in_leaf": md}, "rounds": rd}
             for nl, (lr, rd), md in itertools.product([4, 8, 16], [(0.08, 60), (0.03, 150), (0.03, 300)], [20, 60])]


def fold_map(plan, n_rows: int) -> np.ndarray:
    """행 번호 -> 구간 번호(1..CV_FOLDS). 채점하지 않는 행은 -1."""
    out = np.full(n_rows, -1)
    for k, part in enumerate(np.array_split(plan.test_origins, CV_FOLDS), 1):
        out[part] = k
    return out


def fold_scores(fin: pd.DataFrame, fold_of: np.ndarray) -> pd.DataFrame:
    """예측 표(finalize 결과)를 구간별 지표로 줄입니다."""
    t = test_only(fin)
    sc = score_rows(t)
    sc["fold"] = fold_of[t["origin_idx"].to_numpy()]
    return sc.groupby("fold").agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), Pinball=("pinball", "mean"), PICP80=("in80", "mean"),
                                  PICP90=("in90", "mean"), Winkler80=("winkler80", "mean"), Winkler90=("winkler90", "mean"),
                                  DA=("dir_hit", "mean"), Width90=("width90", "mean")).reset_index()


def _cv_one(exp: dict, values: np.ndarray, names: list[str], cols: list[str], plan, cfg: dict, mode: str, cache: str,
            close: np.ndarray, dates: pd.DatetimeIndex, fold_of: np.ndarray) -> tuple[dict, float, pd.DataFrame]:
    """실험 하나를 전체 구간에서 돌리고 구간별 지표를 돌려줍니다 (다른 프로세스에서 실행). 구간 보정(ACI)은 본 실험과 같습니다."""
    import torch

    torch.set_num_threads(2)
    cls = model_classes(extra=True)[exp["model"]]
    t0 = time.time()
    raw = run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], [names.index(n) for n in cols], cols, values, plan,
                  exp_cfg(cfg, exp), mode, Path(cache))
    meta = {"model": cls.name, "family": exp["model"], "lookback": exp["lookback"], "feature_set": exp["feature_set"]}
    fs = fold_scores(finalize(raw, meta, exp["model"] != "naive", close, dates, values[:, 0], plan, cfg), fold_of)
    for k, v in meta.items():
        fs[k] = v
    return exp, time.time() - t0, fs


class Lab:
    """여러 검증 구간 실행에 쓰는 자료·계획·작업 묶음."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.c = nodes.context(config_path("cv"), mode)
        self.cfg, self.mat, self.plan = self.c["cfg"], self.c["mat"], self.c["plan"]
        self.out = self.c["out"]
        self.names, self.values, self.dates = list(self.mat.columns), self.mat.to_numpy(), self.mat.index
        self.fold_of = fold_map(self.plan, len(self.mat))
        self.sets = json.loads(SETS_FILE.read_text(encoding="utf-8"))["sets"]
        self.labels = {k: s["label"] for k, s in self.cfg["data"]["features"].items()}
        # 시험 실행(smoke)의 결과가 본 실행의 선정 파일을 덮어쓰지 않게 합니다
        self.tune_file = CV_TUNE if mode == "full" else self.out / "cv_tune.json"
        self.selected_file = CV_SELECTED if mode == "full" else self.out / "cv_selected.json"

    def job(self, exp: dict, cache: str):
        from joblib import delayed

        cols = exp_cols(exp, self.sets)
        return delayed(_cv_one)(exp, self.values, self.names, cols, self.plan, self.cfg, self.mode, str(self.out / cache), self.c["close"],
                                self.dates, self.fold_of)

    def folds(self) -> list[dict]:
        """구간별 날짜와 그 시기의 성격 (하루 평균 움직임, 지수 변화)."""
        close, r, hz = self.c["close"], self.values[:, 0], self.cfg["horizon"]
        out = []
        for k, part in enumerate(np.array_split(self.plan.test_origins, CV_FOLDS), 1):
            a, b = int(part[0]), int(part[-1])
            out.append({"fold": k, "first": f"{self.dates[a]:%Y-%m-%d}", "last": f"{self.dates[b]:%Y-%m-%d}", "n": int(len(part)),
                        "last_target": f"{self.dates[b + hz]:%Y-%m-%d}", "daily_move": float(np.abs(r[a + 1: b + hz + 1]).mean() * 100),
                        "index_change": float((close[b + hz] / close[a] - 1) * 100)})
        return out


def run(mode: str, jobs: int, zs_jobs: int, families: list[str]) -> int:
    """모든 후보를 전체 구간에서 실행하고 구간별 성적표를 만듭니다."""
    from joblib import Parallel

    lab = Lab(mode)
    models, skipped = available_models(lab.cfg)
    exps = candidates(lab.cfg, lab.sets, [m for m in models if not families or m in families])
    if mode == "full" and not families:
        exps += tuned_experiments()   # 검증 구간 하나로 찾았던 2차 최적화 설정. 다른 시기에서는 어땠는지 견주려고 함께 돌립니다
    folds = lab.folds()
    print(f"[cv/{mode}] 실험 {len(exps)}개, 시점 {len(lab.plan.origins)}개 (준비 {lab.plan.n_warmup}, 채점 {len(lab.plan.test_origins)}), "
          f"건너뛴 모델 {list(skipped) or '없음'}", flush=True)
    for f in folds:
        print(f"  구간 {f['fold']}: {f['first']} ~ {f['last']} ({f['n']}일), 하루 평균 움직임 {f['daily_move']:.2f}%, 지수 {f['index_change']:+.1f}%", flush=True)
    t0 = time.time()
    fast = [e for e in exps if e["model"] not in ZERO_SHOT]
    slow = sorted([e for e in exps if e["model"] in ZERO_SHOT], key=lambda e: (e["model"], -len(exp_cols(e, lab.sets)), -e["lookback"]))
    done = Parallel(n_jobs=jobs, backend="loky")(lab.job(e, "raw") for e in fast)
    print(f"  학습형 모델 {len(done)}개 완료 ({time.time() - t0:.0f}초). 가장 오래 걸린 것: "
          + ", ".join(f"{e['model']} L{e['lookback']} {e['feature_set']} {s:.0f}초" for e, s, _ in sorted(done, key=lambda x: -x[1])[:3]), flush=True)
    if slow:
        t1 = time.time()
        zs = Parallel(n_jobs=zs_jobs, backend="loky")(lab.job(e, "raw") for e in slow)
        print(f"  사전학습 모델 {len(zs)}개 완료 ({time.time() - t1:.0f}초)", flush=True)
        done += zs
    tables = [fs for _, _, fs in done]
    nv = next((e for e in exps if e["model"] == "naive"), None)
    if nv is not None:   # 두 번째 기준선: 랜덤워크에 같은 구간 보정(ACI)을 적용한 것
        raw = pd.read_parquet(lab.out / "raw" / f"naive_L{nv['lookback']}_{nv['feature_set']}.parquet")
        meta = {"model": "랜덤워크 + ACI", "family": "naive_aci", "lookback": nv["lookback"], "feature_set": "target_only"}
        fs = fold_scores(finalize(raw, meta, True, lab.c["close"], lab.dates, lab.values[:, 0], lab.plan, lab.cfg), lab.fold_of)
        tables.append(fs.assign(**meta))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(lab.out / "fold_scores.csv", index=False, encoding="utf-8-sig")
    (lab.out / "folds.json").write_text(json.dumps({"folds": folds, "n_experiments": len(exps), "seconds": round(time.time() - t0),
                                                    "warmup": int(lab.plan.n_warmup), "skipped": skipped}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[cv] 전체 {time.time() - t0:.0f}초. 저장: {lab.out / 'fold_scores.csv'}")
    if nv is not None:
        show(summary(table).head(15))
    return 0


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """구간별 성적표 -> 설정마다 한 줄 (구간별 상대 Pinball, 평균, 가장 나빴던 구간, 랜덤워크+ACI 를 이긴 구간 수)."""
    nv = table[table.family == "naive"].set_index("fold")
    aci = table[table.family == "naive_aci"].set_index("fold")
    t = table.copy()
    t["rel"] = t.Pinball / t.fold.map(nv.Pinball)
    t["mase"] = t.MAE / t.fold.map(nv.MAE)
    t["beats_aci"] = t.Pinball < t.fold.map(aci.Pinball) if len(aci) else False
    wide = t.pivot_table(index=KEYS, columns="fold", values="rel", sort=False)
    wide.columns = [f"rel_{int(k)}" for k in wide.columns]
    g = t.groupby(KEYS, sort=False)
    out = wide.join(g.agg(cv_mean=("rel", "mean"), cv_worst=("rel", "max"), cv_best=("rel", "min"), wins_naive=("rel", lambda s: int((s < 1).sum())),
                          wins_aci=("beats_aci", "sum"), mase=("mase", "mean"), picp90=("PICP90", "mean"), picp90_min=("PICP90", "min"))).reset_index()
    return out.sort_values("cv_mean").reset_index(drop=True)


def show(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.round(3).to_string(index=False))


def all_scores(lab: Lab) -> pd.DataFrame:
    """1차 성적표에 2차 최적화 설정의 성적을 더한 것."""
    table = pd.read_csv(lab.out / "fold_scores.csv")
    extra = lab.out / "fold_scores_tuned.csv"
    if extra.exists():
        table = pd.concat([table, pd.read_csv(extra)], ignore_index=True)
    return table


class Tuner:
    """변수 더해 가기와 설정값 찾기를 구간 평균 점수로 합니다."""

    prefix = "cv"   # 찾은 설정의 이름 앞머리. 점수를 바꿔 다시 찾을 때(h25_cvm.py)는 다른 앞머리를 써서 저장된 예측이 섞이지 않게 합니다

    def __init__(self, mode: str, jobs: int, zs_jobs: int) -> None:
        from joblib import Parallel

        self.lab = Lab(mode)
        self.pools = {False: Parallel(n_jobs=jobs, backend="loky"), True: Parallel(n_jobs=zs_jobs, backend="loky")}
        first = pd.read_csv(self.lab.out / "fold_scores.csv")
        self.naive = first[first.family == "naive"].sort_values("fold").Pinball.to_numpy()
        self.first = summary(first)
        self.n_runs = 0

    def run(self, exps: list[dict], cache: str = "tune_raw") -> list[tuple[dict, np.ndarray, pd.DataFrame]]:
        """실험들을 돌려 (실험, 구간별 상대 Pinball, 구간별 지표) 를 돌려줍니다."""
        self.n_runs += len(exps)
        res = self.pools[exps[0]["model"] in ZERO_SHOT](self.lab.job(e, cache) for e in exps)
        return [(e, fs.sort_values("fold").Pinball.to_numpy() / self.naive, fs) for e, _, fs in res]

    @staticmethod
    def better(new: np.ndarray, cur: np.ndarray) -> bool:
        """평균이 MIN_GAIN 넘게 좋아지고, MIN_FOLDS 개 이상의 구간에서 좋아졌는가"""
        return (cur.mean() - new.mean()) / cur.mean() >= MIN_GAIN and int((new < cur).sum()) >= min(MIN_FOLDS, len(cur))

    def tune(self, fam: str) -> dict:
        lab = self.lab
        target = lab.c["target"]
        mine = self.first[(self.first.family == fam) & ~self.first.feature_set.astype(str).str.startswith("tuned_")]
        first = mine.iloc[0]                                   # 1차 후보 가운데 구간 평균이 가장 좋은 설정
        lookback = int(first.lookback)
        t0 = time.time()
        base = {"model": fam, "lookback": lookback}
        rels = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        # ---- 1) 변수 더해 가기
        chosen = [target]
        _, cur, _ = self.run([{**base, "feature_set": f"g_{fam}_L{lookback}_none", "cols": chosen}])[0]
        path = [{"step": 0, "added": "(변수 없음)", "cv_mean": float(cur.mean()), "rels": rels(cur), "n_tried": 1}]
        pool = [f for f in lab.names if f != target]
        while len(chosen) - 1 < MAX_FEATURES.get(fam, 6):
            rest = [f for f in pool if f not in chosen]
            if not rest:
                break
            exps = [{**base, "feature_set": f"g_{fam}_L{lookback}_" + "-".join(sorted(chosen[1:] + [f])), "cols": chosen + [f]} for f in rest]
            res = sorted(self.run(exps), key=lambda x: x[1].mean())
            if len(chosen) == 1:   # 첫 단계의 성적 상위만 다음 단계의 후보로 남깁니다
                pool = [e["cols"][-1] for e, _, _ in res[: KEEP_AFTER_FIRST.get(fam, 12)]]
            ok = [(e, v) for e, v, _ in res if self.better(v, cur)]
            if not ok:
                e, v, _ = res[0]
                path.append({"step": len(chosen), "added": f"(멈춤: 가장 좋은 후보 {lab.labels[e['cols'][-1]]}도 평균 {100 * (cur.mean() - v.mean()) / cur.mean():+.2f}%, "
                                                           f"좋아진 구간 {int((v < cur).sum())}개)", "cv_mean": float(v.mean()), "rels": rels(v), "n_tried": len(exps)})
                break
            e, v = ok[0]
            chosen, cur = e["cols"], v
            path.append({"step": len(chosen) - 1, "added": lab.labels[chosen[-1]], "cv_mean": float(v.mean()), "rels": rels(v), "n_tried": len(exps)})
            print(f"  [{fam}] 변수 {len(chosen) - 1}개: + {lab.labels[chosen[-1]]} -> 구간 평균 {v.mean():.4f} {rels(v)}", flush=True)
        tag = "-".join(sorted(chosen[1:])) or "none"
        # ---- 2) 입력 기간
        res = self.run([{"model": fam, "lookback": lb, "feature_set": f"g_{fam}_L{lb}_{tag}", "cols": chosen} for lb in LOOKBACKS])
        lb_table = [{"lookback": e["lookback"], "cv_mean": float(v.mean()), "rels": rels(v)} for e, v, _ in res]
        e, v, _ = min(res, key=lambda x: x[1].mean())
        if self.better(v, cur):
            lookback, cur = e["lookback"], v
        final = {"model": fam, "lookback": lookback, "cols": chosen}
        # ---- 3) 학습 표본 수 (재학습이 없는 사전학습 모델은 해당 없음)
        n_table = []
        samples = int(lab.cfg["train"]["max_samples"])
        if fam not in ZERO_SHOT:
            res = self.run([{**final, "feature_set": f"g_{fam}_L{lookback}_{tag}_n{n}", "max_samples": n} for n in SAMPLES])
            n_table = [{"max_samples": e["max_samples"], "cv_mean": float(v.mean()), "rels": rels(v)} for e, v, _ in res]
            e, v, _ = min(res, key=lambda x: x[1].mean())
            if self.better(v, cur):
                samples, cur = int(e["max_samples"]), v
            final["max_samples"] = samples
        # ---- 4) 모델 설정값 (LightGBM 계열)
        hp_table = []
        if fam in ("lgbm", "lgbm_reg"):
            res = self.run([{**final, "feature_set": f"g_{fam}_L{lookback}_{tag}_n{samples}_hp{i}", "kwargs": g} for i, g in enumerate(LGBM_GRID)])
            hp_table = [{**e["kwargs"]["params"], "rounds": e["kwargs"]["rounds"], "cv_mean": float(v.mean())} for e, v, _ in res]
            e, v, _ = min(res, key=lambda x: x[1].mean())
            if self.better(v, cur):
                final["kwargs"], cur = e["kwargs"], v
        # ---- 찾은 설정을 본 실험과 같은 이름 규칙으로 한 번 더 돌려 성적표에 넣습니다
        final["feature_set"] = f"{self.prefix}_{fam}"
        _, cur, fs = self.run([final], cache="raw")[0]
        print(f"[{fam}] 1차 최고 {first.cv_mean:.4f} ({first.feature_set}, {int(first.lookback)}일) -> 2차 {cur.mean():.4f} "
              f"(변수 {len(chosen) - 1}개, {lookback}일, 표본 {samples}{', 설정 ' + json.dumps(final['kwargs'], ensure_ascii=False) if final.get('kwargs') else ''}) "
              f"{time.time() - t0:.0f}초", flush=True)
        return {"experiment": final, "family": fam, "first_mean": float(first.cv_mean), "first_set": first.feature_set, "first_lookback": int(first.lookback),
                "tuned_mean": float(cur.mean()), "tuned_rels": rels(cur), "path": path, "lookbacks": lb_table, "samples": n_table, "grid": hp_table,
                "features": [lab.labels[f] for f in chosen[1:]], "seconds": round(time.time() - t0), "scores": fs.to_dict("records")}


def tune(mode: str, jobs: int, zs_jobs: int, families: list[str]) -> int:
    tuner = Tuner(mode, jobs, zs_jobs)
    lab = tuner.lab
    old = json.loads(lab.tune_file.read_text(encoding="utf-8")) if lab.tune_file.exists() else {"results": []}
    results = {r["family"]: r for r in old["results"]}
    for fam in families:
        results[fam] = tuner.tune(fam)
        lab.tune_file.write_text(json.dumps({"experiments": [r["experiment"] for r in results.values()], "results": list(results.values()),
                                             "min_gain": MIN_GAIN, "min_folds": MIN_FOLDS, "max_features": 6, "max_features_by_family": MAX_FEATURES,
                                             "keep_after_first": 12, "keep_after_first_by_family": KEEP_AFTER_FIRST, "lookbacks": LOOKBACKS,
                                             "samples": SAMPLES, "grid_size": len(LGBM_GRID)}, ensure_ascii=False, indent=1), encoding="utf-8")
        rows = [pd.DataFrame(r["scores"]) for r in results.values()]
        pd.concat(rows, ignore_index=True).to_csv(lab.out / "fold_scores_tuned.csv", index=False, encoding="utf-8-sig")
    print(f"모두 {tuner.n_runs}번 실행. 저장: {lab.tune_file}")
    return 0


def select(mode: str) -> int:
    """구간 평균 점수로 모델군별 설정과 최종 설정을 고르고, 고른 설정들의 앙상블을 같은 구간에서 채점합니다."""
    lab = Lab(mode)
    table = all_scores(lab)
    board = summary(table)
    board["source"] = np.where(board.feature_set.astype(str).str.startswith("cv_"), "여러 구간 2차",
                               np.where(board.feature_set.astype(str).str.startswith("tuned_"), "구간 하나 2차", "1차"))
    usable = board[board.source != "구간 하나 2차"]   # 검증 구간 하나로 찾은 설정은 견줌으로만 두고 고르지는 않습니다 (그 구간을 보고 만든 것이라)
    real = usable[~usable.family.isin(["naive", "naive_aci", "ensemble"])]
    picked: dict[tuple, str] = {}

    def add(row, role: str) -> None:
        picked.setdefault((row.family, int(row.lookback), row.feature_set), role)

    add(board[board.family == "naive"].iloc[0], "기준선")
    for _, g in real.groupby("family", sort=False):
        best = g.iloc[0]
        add(best, "모델군 최고")
        if (g.source != "1차").any() and (g.source == "1차").any():   # 2차 최적화를 한 모델은 1차 최고와 2차 설정을 둘 다 평가에 올려 견줍니다
            one, two = g[g.source == "1차"].iloc[0], g[g.source != "1차"].iloc[0]
            rels = [f"rel_{k}" for k in range(1, CV_FOLDS + 1)]
            if np.allclose(one[rels].to_numpy(float), two[rels].to_numpy(float), rtol=0, atol=1e-9):
                continue   # 2차에서 아무것도 바뀌지 않은 모델: 같은 예측을 두 번 올리면 앙상블에 같은 전문가가 둘 들어갑니다
            add(one, "견줌: 1차 최고")
            add(two, "견줌: 여러 구간 2차")
    for _, row in real.head(5).iterrows():
        add(row, "여러 구간 상위 5")
    final = usable[~usable.family.isin(["naive", "ensemble"])].iloc[0]   # 랜덤워크 + ACI 도 고를 수 있는 후보입니다
    exps = []
    for (fam, lb, fs), role in picked.items():
        v = board[(board.family == fam) & (board.lookback == lb) & (board.feature_set == fs)].iloc[0]
        exps.append({"model": fam, "lookback": lb, "feature_set": fs, "role": role, "source": v.source, "cv_mean": float(v.cv_mean), "cv_worst": float(v.cv_worst),
                     "wins_naive": int(v.wins_naive), "wins_aci": int(v.wins_aci), "cv_mase": float(v.mase), "cv_picp90": float(v.picp90),
                     "rels": [float(v[f"rel_{k}"]) for k in range(1, CV_FOLDS + 1)], "cv_rank": int(board.index[(board.family == fam) & (board.lookback == lb) & (board.feature_set == fs)][0]) + 1})
    # ---- 고른 설정들의 앙상블을 같은 구간에서 (가중치는 정답이 나온 예측의 손실만으로 날마다 고침)
    tuned = {(e["model"], e["lookback"], e["feature_set"]): e for e in tuned_experiments(include_cv=True)}
    models = model_classes(extra=True)
    frames = []
    for e in exps:
        raw = pd.read_parquet(lab.out / "raw" / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet")
        meta = {"model": models[e["model"]].name, "family": e["model"], "lookback": e["lookback"], "feature_set": e["feature_set"]}
        frames.append(finalize(raw, meta, e["model"] != "naive", lab.c["close"], lab.dates, lab.values[:, 0], lab.plan, lab.cfg))
    ens, _ = nodes.build_ensemble(frames, lab.c)
    nv = table[table.family == "naive"].sort_values("fold")
    es = fold_scores(ens, lab.fold_of).sort_values("fold")
    ens_rels = (es.Pinball.to_numpy() / nv.Pinball.to_numpy()).tolist()
    board.to_csv(lab.out / "cv_board.csv", index=False, encoding="utf-8-sig")
    lab.selected_file.write_text(json.dumps({
        "rule": "5개 검증 구간의 상대 Pinball(랜덤워크 대비) 평균이 가장 낮은 설정을 모델군마다 하나씩, 전체에서 하나(최종 선택)",
        "n_candidates": int(len(usable)), "n_first": int((board.source == "1차").sum()), "experiments": exps,
        "final": {"model": final.family, "lookback": int(final.lookback), "feature_set": final.feature_set, "cv_mean": float(final.cv_mean),
                  "cv_worst": float(final.cv_worst), "source": final.source},
        "ensemble": {"rels": ens_rels, "cv_mean": float(np.mean(ens_rels)), "cv_worst": float(np.max(ens_rels)), "n_experts": len(frames)},
        "tuned_keys": [list(k) for k in tuned]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"후보 {len(usable)}개. 최종 선택: {final.family} L{int(final.lookback)} {final.feature_set} (구간 평균 {final.cv_mean:.4f}, 가장 나빴던 구간 {final.cv_worst:.4f})")
    print(f"고른 설정 {len(frames)}개의 앙상블: 구간 평균 {np.mean(ens_rels):.4f} {[round(x, 3) for x in ens_rels]}")
    show(pd.DataFrame(exps).drop(columns=["rels"]))
    print("\n구간 평균 상위 20")
    show(board.head(20))
    return 0


def test(mode: str, jobs: int) -> int:
    """고른 설정을 평가 구간에서 채점합니다. 이미 평가 실행에 있는 설정은 그 예측을 그대로 가져다 씁니다 (같은 설정·같은 구간)."""
    old, new = ROOT / "outputs_h25_test" / mode / "raw", ROOT / "outputs_h25_testcv" / mode / "raw"
    new.mkdir(parents=True, exist_ok=True)
    copied = 0
    for e in json.loads(CV_SELECTED.read_text(encoding="utf-8"))["experiments"]:
        name = f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet"
        if (old / name).exists() and not (new / name).exists():
            shutil.copy2(old / name, new / name)
            copied += 1
    print(f"기존 평가 실행에서 가져온 예측 {copied}개")
    return run_stage("testcv", mode, jobs, selected=CV_SELECTED)


def main() -> int:
    parser = argparse.ArgumentParser(description="25거래일 예측: 여러 검증 구간으로 고르기")
    parser.add_argument("stage", choices=["run", "tune", "select", "test"])
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--jobs", type=int, default=7, help="동시에 돌리는 실험 수 (학습형 모델)")
    parser.add_argument("--zs-jobs", type=int, default=4, help="동시에 돌리는 실험 수 (사전학습 모델, 메모리를 많이 씀)")
    parser.add_argument("--families", default="", help="쉼표로 구분한 모델. run 은 비우면 전부, tune 은 꼭 적습니다")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    if args.stage == "run":
        return run(args.mode, args.jobs, args.zs_jobs, fams)
    if args.stage == "tune":
        return tune(args.mode, args.jobs, args.zs_jobs, fams)
    if args.stage == "select":
        return select(args.mode)
    return test(args.mode, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
