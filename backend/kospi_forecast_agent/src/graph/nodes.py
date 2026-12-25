"""LangGraph 노드 7개와 조건부 라우터."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import ROOT, build_dataset, load_config, load_dataset
from src.data.preprocess import audit, model_matrix
from src.data.splitter import RollingPlan, history, rolling_plan
from src.evaluation import report
from src.evaluation.metrics import Q_COLS, evaluate, test_only
from src.evaluation.rolling import RAW_COLS, finalize, run_raw
from src.features.analysis import feature_stats, select_feature_sets
from src.graph.state import ExperimentState
from src.models.ensemble import combine
from src.models.registry import FAMILY_LABELS, available_models

log = logging.getLogger("kospi_agent")


@lru_cache(maxsize=4)
def context(config_path: str, mode: str) -> dict:
    """설정, 자료, 평가 계획을 한 번만 읽어 둡니다."""
    cfg = load_config(config_path)
    build_dataset(cfg)
    df = load_dataset(cfg)
    r = cfg["rolling"][mode]
    last_test = None
    if r.get("test_end_target"):  # 평가에 쓰는 정답의 마지막 날짜. 그 뒤는 실사례 검증용으로 떼어 둡니다.
        dates = df.index[1:]
        last_test = int(np.searchsorted(dates, pd.Timestamp(r["test_end_target"]), side="right")) - 1 - cfg["horizon"]
    plan = rolling_plan(len(df) - 1, cfg["horizon"], r["n_test"], r["warmup"], last_test)  # 입력 행렬은 첫 행을 버립니다
    if r.get("max_holdout") is not None and plan.n_holdout > int(r["max_holdout"]):
        # 평가 뒤의 시점을 이만큼만 예측합니다 (검증 실행처럼 뒤쪽 예측이 필요 없을 때 계산을 줄임)
        keep = len(plan.origins) - plan.n_holdout + int(r["max_holdout"])
        plan = RollingPlan(plan.origins[:keep], plan.n_warmup, int(r["max_holdout"]))
    info = audit(df, cfg, train_end=int(plan.origins[0]) + 1)
    if "difference" in cfg["data"]:  # 설정에 적혀 있으면 그 목록만 차분합니다 (실행마다 달라지지 않게)
        info["difference"] = list(cfg["data"]["difference"])
    mat = model_matrix(df, cfg, info["difference"])
    out = ROOT / cfg["outputs"] / mode
    out.mkdir(parents=True, exist_ok=True)
    return {"cfg": cfg, "df": df, "plan": plan, "audit": info, "mat": mat, "out": out,
            "close": df[cfg["data"]["target_col"]].to_numpy()[1:], "target": cfg["data"]["target_feature"]}


def ctx(state: ExperimentState) -> dict:
    return context(state["config_path"], state["mode"])


def data_audit(state: ExperimentState) -> dict:
    """결측·정렬·이상치 점검, ADF 검정, 로그수익률 파이프라인 준비."""
    c = ctx(state)
    a = c["audit"]
    plan, dates = c["plan"], c["mat"].index
    a = {**a, "test_first": f"{dates[plan.test_origins[0]]:%Y-%m-%d}", "test_last": f"{dates[plan.test_origins[-1]]:%Y-%m-%d}",
         "test_last_target": f"{dates[plan.test_origins[-1] + c['cfg']['horizon']]:%Y-%m-%d}",
         "n_test": int(len(plan.test_origins)), "n_warmup": int(plan.n_warmup), "n_holdout": int(plan.n_holdout)}
    note = (f"data_audit: {a['n_rows']}행, 결측 {sum(a['missing'].values())}건, ADF 비정상 {a['nonstationary']} "
            f"-> 타겟은 로그수익률, 차분 변수 {a['difference'] or '없음'}")
    log.info(note)
    return {"audit": a, "decisions": [note]}


def correlation_feature_selection(state: ExperimentState) -> dict:
    """첫 예측 시점 이전 자료만으로 Spearman, CCF, Granger, VIF 를 계산하고 변수 조합을 정합니다."""
    c = ctx(state)
    train = c["mat"].iloc[: int(c["plan"].origins[0])]  # 첫 예측 시점보다 앞선 행만
    stats = feature_stats(train, c["target"], c["cfg"]["horizon"])
    sets = select_feature_sets(stats, c["target"], refine=bool(state.get("refine_features")))
    stats.to_csv(c["out"] / "feature_stats.csv", index=False, encoding="utf-8-sig")
    note = "correlation_feature_selection: " + ", ".join(f"{k}({len(v)}개)" for k, v in sets.items())
    log.info(note)
    return {"feature_stats": stats.round(4).to_dict(orient="records"), "feature_sets": sets, "decisions": [note]}


def experiment_planner(state: ExperimentState) -> dict:
    """입력 기간 × 변수 조합 × 모델군 실험 목록을 만듭니다. 내용이 같은 변수 조합은 한 번만 돌립니다."""
    c = ctx(state)
    cfg = c["cfg"]
    models, skipped = available_models(cfg, state.get("models"))
    seen, sets = set(), {}
    for name, cols in state["feature_sets"].items():
        key = tuple(sorted(cols))
        if key not in seen:
            seen.add(key)
            sets[name] = cols
    matrix = []
    for key, cls in models.items():
        if key == "naive":
            matrix.append({"model": key, "lookback": cfg["lookbacks"][0], "feature_set": "target_only", "use_aci": False})
            continue
        for lb in cfg["lookbacks"]:
            for fs in sets:
                use_aci = bool(state.get("recalibrate_ci")) or getattr(cls, "default_aci", False)
                matrix.append({"model": key, "lookback": lb, "feature_set": fs, "use_aci": use_aci})
    note = (f"experiment_planner: 실험 {len(matrix)}개 (모델 {len(models)}종 × 입력 기간 {len(cfg['lookbacks'])} × 변수 조합 {len(sets)}), "
            f"ACI 전체 적용={bool(state.get('recalibrate_ci'))}, 건너뜀={list(skipped) or '없음'}")
    log.info(note)
    return {"matrix": matrix, "skipped": skipped, "decisions": [note]}


def rolling_window_runner(state: ExperimentState) -> dict:
    """1일 단위 Rolling Window 로 D+1~D+H 분위수를 예측하고 원지수로 복원해 저장합니다."""
    c = ctx(state)
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    models, _ = available_models(cfg, state.get("models"))
    names = list(mat.columns)
    values = mat.to_numpy()
    frames = []
    for exp in state["matrix"]:
        cols = [c["target"]] if exp["feature_set"] == "target_only" else state["feature_sets"][exp["feature_set"]]
        idx = [names.index(n) for n in cols]
        cls = models[exp["model"]]
        raw = run_raw(cls, exp["model"], exp["lookback"], exp["feature_set"], idx, cols, values, plan, cfg,
                      state["mode"], c["out"] / "raw")
        meta = {"model": cls.name, "family": exp["model"], "lookback": exp["lookback"], "feature_set": exp["feature_set"]}
        frames.append(finalize(raw, meta, exp["use_aci"], c["close"], mat.index, values[:, 0], plan, cfg))
    # 설정에 ensemble: false 가 있으면 앙상블을 만들지 않습니다 (평가 기간이 짧아 가중치를 배우기 어려울 때)
    use_ens = bool(cfg.get("ensemble", True))
    ens, ens_info = build_ensemble(frames, c) if use_ens else (None, {})
    pred = pd.concat(frames + ([ens] if use_ens else []), ignore_index=True)
    path = c["out"] / "predictions.parquet"
    pred.to_parquet(path, index=False)
    note = (f"rolling_window_runner: 예측 {len(pred):,}행 저장 (실험 {len(frames)}개 + 앙상블 {int(use_ens)}개, 시점 {len(plan.origins)} × {cfg['horizon']}일. "
            f"평가 {len(plan.test_origins)}, 준비 {plan.n_warmup}, 평가 이후 {plan.n_holdout})")
    log.info(note)
    return {"predictions_path": str(path), "ensemble": ens_info, "decisions": [note]}


def build_ensemble(frames: list[pd.DataFrame], c: dict) -> tuple[pd.DataFrame, dict]:
    """모든 실험을 전문가로 삼아 예측 기간별·분위수별 온라인 가중치로 결합합니다(CRPS Learning + BOA).

    가중치는 정답이 이미 나온 예측의 손실만으로 날마다 고치므로 미래 정보가 들어가지 않습니다.
    """
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    hz = np.arange(1, cfg["horizon"] + 1)
    n = len(plan.origins)
    keyed = [f.sort_values(["h", "origin_idx"]) for f in frames]
    base = keyed[0]
    # (H, n, K, Q): 원지수 분위수를 누적 로그수익률로 되돌립니다.
    q = np.stack([np.log(f[Q_COLS].to_numpy() / f[["base"]].to_numpy()).reshape(len(hz), n, len(Q_COLS)) for f in keyed], axis=2)
    actual = base["r_actual"].to_numpy().reshape(len(hz), n)
    combined, weights = combine(q, actual, hz, cfg["quantiles"])
    raw = pd.DataFrame({"origin_idx": base["origin_idx"].to_numpy(), "h": base["h"].to_numpy()})
    raw[RAW_COLS] = combined.reshape(-1, len(Q_COLS))
    meta = {"model": "앙상블", "family": "ensemble", "lookback": 0, "feature_set": "전체 결합"}
    ens = finalize(raw, meta, False, c["close"], mat.index, mat.to_numpy()[:, 0], plan, cfg)
    # 평가 구간에서의 평균 가중치: 예측 기간 × 전문가
    test = slice(plan.n_warmup, n - plan.n_holdout)
    mean_w = weights[:, test, :].mean(axis=1)  # (H, K)
    rows = []
    for k, f in enumerate(keyed):
        m = f.iloc[0]
        rows += [{"family": m["family"], "model": m["model"], "lookback": int(m["lookback"]), "feature_set": m["feature_set"],
                  "h": int(h), "weight": float(mean_w[i, k])} for i, h in enumerate(hz)]
    w = pd.DataFrame(rows)
    w.to_csv(c["out"] / "ensemble_weights.csv", index=False, encoding="utf-8-sig")
    info = {"n_experts": len(frames), "method": "CRPS Learning + BOA (Berrisch & Ziel 2023), 늦은 피드백 보정과 분위수 평활",
            "top_family_by_h": {int(h): g.groupby("family").weight.sum().idxmax() for h, g in w.groupby("h")}}
    return ens, info


def evaluator_and_critic(state: ExperimentState) -> dict:
    """지표를 계산하고, 구간 적중률과 MASE 를 보고 다음 단계를 정합니다."""
    c = ctx(state)
    cfg = c["cfg"]
    pred = pd.read_parquet(state["predictions_path"])
    board, by_h = evaluate(test_only(pred))
    board.to_csv(c["out"] / "leaderboard.csv", index=False, encoding="utf-8-sig")
    by_h.to_csv(c["out"] / "leaderboard_by_horizon.csv", index=False, encoding="utf-8-sig")
    real = board[board.family != "naive"]
    top = real.head(cfg["critic"]["top_k"])
    lo, hi = cfg["critic"]["picp90_range"]
    it = int(state.get("iteration", 0))
    picp_bad = bool(((top.PICP90 < lo) | (top.PICP90 > hi)).any())
    all_mase_bad = bool((real.MASE >= 1.0).all())
    update: dict = {"leaderboard": board.head(20).round(4).to_dict(orient="records")}
    if it < cfg["critic"]["max_iterations"] and picp_bad and not state.get("recalibrate_ci"):
        update.update(route="recalibrate", recalibrate_ci=True, iteration=it + 1)
        why = f"상위 {len(top)}개 모델의 90% 구간 적중률 {top.PICP90.round(3).tolist()} 이 목표({lo}~{hi})를 벗어남 -> 모든 모델에 ACI 보정 적용"
    elif it < cfg["critic"]["max_iterations"] and all_mase_bad and not state.get("refine_features"):
        update.update(route="refine", refine_features=True, iteration=it + 1)
        why = f"모든 모델의 MASE 가 1 이상 (최소 {real.MASE.min():.3f}) -> 변수 조합 재탐색"
    else:
        update["route"] = "xai"
        why = (f"종료: 반복 {it}회, 상위 모델 PICP90 {top.PICP90.round(3).tolist()}, 최소 MASE {real.MASE.min():.3f}"
               + (" (최대 반복 도달)" if it >= cfg["critic"]["max_iterations"] else ""))
    note = "evaluator_and_critic: " + why
    log.info(note)
    update["decisions"] = [note]
    return update


def route_after_critic(state: ExperimentState) -> str:
    return state["route"]


def xai_attribution(state: ExperimentState) -> dict:
    """모델군 × 입력 기간별로 마지막 평가 시점에서 다시 학습해 변수 영향력(D+1, D+H)을 뽑습니다."""
    c = ctx(state)
    cfg, mat, plan = c["cfg"], c["mat"], c["plan"]
    models, _ = available_models(cfg, state.get("models"))
    names = list(mat.columns)
    hist = history(mat.to_numpy(), int(plan.test_origins[-1]))
    rows = []
    for key, cls in models.items():
        if key == "naive":
            continue
        for lb in cfg["lookbacks"]:
            model = cls(lb, cfg["horizon"], cfg["quantiles"], names, max_samples=cfg["train"]["max_samples"],
                        seed=cfg["train"]["seed"], epochs=cfg["train"]["deep_epochs"][state["mode"]],
                        batch_size=cfg["train"]["batch_size"]).fit(hist)
            if hasattr(model, "learned_adjacency"):  # GNN 이 학습한 인접 행렬 (행 = 받는 변수, 열 = 주는 변수)
                pd.DataFrame(model.learned_adjacency(), index=names, columns=names).to_csv(
                    c["out"] / f"gnn_adjacency_L{lb}.csv", encoding="utf-8-sig")
            for hz, imp in model.get_feature_importance().items():
                rows += [{"family": key, "model": cls.name, "lookback": lb, "horizon": hz, "feature": f, "importance": v}
                         for f, v in imp.items()]
    xai = pd.DataFrame(rows)
    path = c["out"] / "xai_importance.csv"
    xai.to_csv(path, index=False, encoding="utf-8-sig")
    note = f"xai_attribution: 모델군 {xai.family.nunique()}종 × 입력 기간 {len(cfg['lookbacks'])} × 2개 예측 기간의 변수 영향력 저장"
    log.info(note)
    return {"xai_path": str(path), "decisions": [note]}


def report_synthesizer(state: ExperimentState) -> dict:
    """리더보드, 예측 기간별 오차, 구간 적중률, 상관 대 XAI 비교를 담은 보고서와 차트를 만듭니다."""
    c = ctx(state)
    path = report.build(state, c, FAMILY_LABELS)
    note = f"report_synthesizer: {Path(path).name} 와 차트 저장"
    log.info(note)
    return {"report_path": str(path), "decisions": [note]}
