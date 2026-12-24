"""비정형 피처 시험 결과 비교: 넣기 전(base) / 넣은 뒤(head) / 가짜 피처(fake), 모두 2026년 자료만으로 학습.

1. 평가 구간(예측 시점 7월 1일 ~ 10월 16일)에서 모델군 × 입력 기간별로 '전부 넣은 조합'끼리 짝지어 비교
2. 앙상블과, 각 설정에서 가장 좋았던 실험끼리 비교
3. 실사례(평가가 끝난 11월 이후): 매주 월요일 기준 예측의 오차 비교 (모델 선정에는 쓰지 않은 구간)
참고로 2017년부터 학습한 기존 실행(outputs/full)의 같은 구간 성적을 함께 둡니다.

사용: python unstruct_compare.py   (결과 표는 outputs_unstruct/ 에 저장)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import KEYS, evaluate, score_rows, test_only  # noqa: E402

OUT = ROOT / "outputs_unstruct"
ARMS = {"base": "넣기 전", "head": "넣은 뒤", "fake": "가짜 피처"}
SHOWCASE_START = "2026-11-01"  # 실사례 기준일: 이날 이후, 평가가 끝난 뒤의 매주 월요일 (자료의 마지막 날까지)


def load(kind: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / f"outputs_u26_{kind}" / "full" / "predictions.parquet")


def block_boot(diff: np.ndarray, block: int = 10, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """예측 시점별 손실 차이의 평균에 대한 이동 블록 부트스트랩 95% 구간."""
    rng = np.random.default_rng(seed)
    m = len(diff)
    starts = rng.integers(0, m - block + 1, size=(n, int(np.ceil(m / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :m]
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def per_origin(scored: pd.DataFrame, family: str, lookback: int, feature_set: str) -> pd.DataFrame:
    """한 실험의 예측 시점별 평균 오차(절대 오차, pinball)."""
    s = scored[(scored.family == family) & (scored.lookback == lookback) & (scored.feature_set == feature_set)]
    return s.groupby("origin")[["abs_err", "pinball"]].mean()


def main() -> int:
    OUT.mkdir(exist_ok=True)
    pred = {k: load(k) for k in ARMS}
    for k, p in pred.items():
        bad = int(p[["q05", "q50", "q95"]].isna().any(axis=1).sum())
        t = test_only(p)
        print(f"{ARMS[k]}: 예측 {len(p):,}행, 평가 시점 {t.origin.min():%Y-%m-%d} ~ {t.origin.max():%Y-%m-%d} ({t.origin.nunique()}일), "
              f"실험 {p.groupby(KEYS).ngroups}개, 값이 빈 예측 {bad}행, 구간 보정 적용 실험 비율 {p.groupby(KEYS).aci.first().mean():.2f}")
    boards = {k: evaluate(test_only(p))[0] for k, p in pred.items()}
    scored = {k: score_rows(test_only(p)) for k, p in pred.items()}
    all_set = {k: next(s for s in boards[k].feature_set.unique() if s.startswith("all_")) for k in ARMS}
    naive_mae = boards["base"].loc[boards["base"].family == "naive", "MAE"].iloc[0]

    # ---- 1. 모델군 × 입력 기간: 전부 넣은 조합끼리
    rows = []
    fam_lb = boards["base"][boards["base"].feature_set == all_set["base"]][["family", "lookback"]].drop_duplicates()
    pairs = [(f, int(lb), None) for f, lb in fam_lb.itertuples(index=False)]
    if all((boards[k].family == "ensemble").any() for k in ARMS):  # 앙상블은 세 설정 모두에 있을 때만 견줍니다
        pairs.append(("ensemble", 0, "전체 결합"))
    for fam, lb, fs in pairs:
        row = {"모델군": fam, "입력 기간": lb}
        po = {}
        for k in ARMS:
            name = fs or all_set[k]
            b = boards[k][(boards[k].family == fam) & (boards[k].lookback == lb) & (boards[k].feature_set == name)].iloc[0]
            row[f"MASE {ARMS[k]}"], row[f"Pinball {ARMS[k]}"], row[f"방향 {ARMS[k]}"] = b.MASE, b.Pinball, b.DA
            row[f"90%구간 {ARMS[k]}"] = b.PICP90
            po[k] = per_origin(scored[k], fam, lb, name)
        for other in ("head", "fake"):
            d = (po[other].abs_err - po["base"].abs_err).to_numpy()
            lo, hi = block_boot(d)
            row[f"MAE 변화% {ARMS[other]}"] = d.mean() / po["base"].abs_err.mean() * 100
            row[f"95% 하한 {ARMS[other]}"], row[f"95% 상한 {ARMS[other]}"] = lo / po["base"].abs_err.mean() * 100, hi / po["base"].abs_err.mean() * 100
        rows.append(row)
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "u26_paired.csv", index=False, encoding="utf-8-sig")

    # ---- 2. 각 설정의 순위표 상위 (모든 변수 조합 포함)
    tops = []
    for k in ARMS:
        b = boards[k][boards[k].family != "naive"]
        best = b.sort_values("MASE").groupby("family", sort=False).head(1).assign(설정=ARMS[k])
        tops.append(best[["설정", "family", "model", "lookback", "feature_set", "MASE", "MAE", "Pinball", "PICP90", "DA"]])
        boards[k].to_csv(OUT / f"u26_leaderboard_{k}.csv", index=False, encoding="utf-8-sig")
    tops = pd.concat(tops, ignore_index=True)
    tops.to_csv(OUT / "u26_best_by_family.csv", index=False, encoding="utf-8-sig")

    # ---- 참고: 2017년부터 학습한 기존 실행의 같은 구간
    ref_rows = []
    full = pd.read_parquet(ROOT / "outputs" / "full" / "predictions.parquet")
    origins = test_only(pred["base"]).origin.unique()
    fs_ = score_rows(full[full.origin.isin(origins) & full.actual.notna()])
    for (fam, model, lb, fset), g in fs_.groupby(["family", "model", "lookback", "feature_set"]):
        ref_rows.append({"family": fam, "model": model, "lookback": lb, "feature_set": fset, "MAE": g.abs_err.mean(),
                         "MASE": g.abs_err.mean() / naive_mae, "Pinball": g.pinball.mean(), "DA": g.dir_hit.mean(), "n": len(g)})
    ref = pd.DataFrame(ref_rows).sort_values("MASE")
    ref.to_csv(OUT / "u26_reference_long_history.csv", index=False, encoding="utf-8-sig")

    # ---- 3. 11월 실사례
    show = []
    for k in ARMS:
        p = pred[k]
        best = boards[k][boards[k].family.isin(["naive", "ensemble"]) == False].sort_values("Pinball").iloc[0]  # noqa: E712
        picks = {**({"앙상블": p.family == "ensemble"} if (p.family == "ensemble").any() else {}),
                 "평가 1위 실험": (p.family == best.family) & (p.lookback == best.lookback) & (p.feature_set == best.feature_set),
                 "기준선": p.family == "naive"}
        for label, mask in picks.items():
            monday = p.holdout & (p.origin >= SHOWCASE_START) & (p.origin.dt.weekday == 0)
            s = p[mask & monday & p.actual.notna()]
            for origin, g in s.groupby("origin"):
                show.append({"설정": ARMS[k], "모델": label + (f" ({best.model} L={best.lookback} {best.feature_set})" if label == "평가 1위 실험" else ""),
                             "기준일": f"{origin:%m-%d}", "비교한 날 수": len(g), "MAE": (g.q50 - g.actual).abs().mean(),
                             "90%구간 적중": ((g.actual >= g.q05) & (g.actual <= g.q95)).mean(),
                             "방향 적중": (np.sign(g.q50 - g.base) == np.sign(g.actual - g.base)).mean()})
    show = pd.DataFrame(show)
    show.to_csv(OUT / "u26_showcase_november.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(f"\n변수 조합 이름: {all_set}")
    print("\n[1] 짝지은 비교 (전부 넣은 조합, MASE)")
    cols = ["모델군", "입력 기간"] + [f"MASE {v}" for v in ARMS.values()] + ["MAE 변화% 넣은 뒤", "95% 하한 넣은 뒤", "95% 상한 넣은 뒤", "MAE 변화% 가짜 피처"]
    print(paired[cols].round(3).to_string(index=False))
    print("\n[1-b] Pinball, 방향 적중, 90% 구간 적중")
    cols = ["모델군", "입력 기간"] + [f"{m} {v}" for m in ("Pinball", "방향", "90%구간") for v in ARMS.values()]
    print(paired[cols].round(3).to_string(index=False))
    print("\n[2] 설정별 모델군 최고 실험 (MASE 기준)")
    print(tops.round(3).to_string(index=False))
    print("\n[참고] 2017년부터 학습한 기존 실행, 같은 구간 상위 8개와 앙상블")
    print(pd.concat([ref.head(8), ref[ref.family == "ensemble"]]).drop_duplicates().round(3).to_string(index=False))
    print("\n[3] 실사례 (기준일별 MAE)")
    piv = show.pivot_table(index=["모델", "기준일"], columns="설정", values="MAE").round(1)
    print(piv.to_string())
    print(show.groupby(["설정", show.모델.str.split(" \\(").str[0]])[["MAE", "90%구간 적중", "방향 적중"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
