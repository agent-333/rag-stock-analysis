"""비정형 피처(증권사 리포트·공시에서 뽑은 하루 단위 표)를 KOSPI 예측에 넣어 보는 테스트.

하는 일
1. EDA: 채워진 비율, KOSPI 수익률·변동성과의 순위 상관, 기존 입력 변수 11개와 겹치는 정도
2. 직접 추가: LightGBM 입력에 비정형 피처를 더했을 때와 안 더했을 때 비교
3. 오차 보정: 지금 모델의 예측 오차를 비정형 피처로 보정했을 때 비교
2, 3 은 날짜를 뒤섞은 '가짜 피처'로도 똑같이 돌려, 좋아진 폭이 우연으로도 나오는 크기인지 봅니다.

미래 정보 누출 방지
- 비정형 피처의 t 일 행은 t 일 09:00 이전 정보입니다. 예측 시점은 t 일 장 마감 뒤이므로 t 일 행까지만 씁니다.
- 학습에는 정답(t+1..t+H)이 예측 시점 이전에 모두 나온 표본만 씁니다.

사용: python unstruct_test.py            (결과는 outputs_unstruct/ 에 저장)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.loader import load_config, load_dataset, processed_file  # noqa: E402
from src.data.preprocess import model_matrix  # noqa: E402
from src.data.splitter import summarize  # noqa: E402

HEAD_FILE = "processed:KOSPI_비정형피처_v1.1_용주님용/daily_kospi_head.parquet"
OUT = ROOT / "outputs_unstruct"
QUANTILES = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
H = 10
EVAL_FIRST, EVAL_LAST_TARGET = "2026-04-01", "2026-10-31"  # 평가 구간: 정답은 10월 말까지 (11월은 실사례용으로 남겨 둠)
MAX_SAMPLES = 1000
RETRAIN_EVERY = 5
LGBM_SEEDS = [42, 43, 44, 45, 46]
N_PLACEBO_LGBM, N_PLACEBO_RIDGE = 10, 200
MIN_STAGE2 = 40  # 오차 보정 모델을 학습하는 데 필요한 최소 표본 수


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """기존 입력 행렬(11개 변수), 같은 날짜에 맞춘 비정형 피처, 종가를 돌려줍니다."""
    cfg = load_config()
    df = load_dataset(cfg)
    diff = json.loads((ROOT / "outputs/full/summary.json").read_text(encoding="utf-8"))["audit"]["difference"]
    mat = model_matrix(df, cfg, diff)
    close = df[cfg["data"]["target_col"]].to_numpy()[1:]
    head = pd.read_parquet(processed_file(HEAD_FILE))
    head["date"] = pd.to_datetime(head["date"])
    head = head.drop(columns=["cutoff_ts"]).set_index("date").astype(float)
    return mat, head.reindex(mat.index), close


def future_cum(ret: np.ndarray) -> np.ndarray:
    """각 행 s 의 s+1..s+h 누적 로그수익률 (h=1..H). 미래가 없으면 NaN."""
    csum = np.concatenate([[0.0], np.cumsum(ret)])
    out = np.full((len(ret), H), np.nan)
    for h in range(1, H + 1):
        out[: len(ret) - h, h - 1] = csum[h + 1:] - csum[1: len(ret) - h + 1]
    return out


def base_table(mat: np.ndarray, lookback: int) -> np.ndarray:
    """기존 변수의 요약 입력(마지막 값, 5일 평균, 창 평균, 창 표준편차). 창이 모자란 앞쪽 행은 NaN."""
    from numpy.lib.stride_tricks import sliding_window_view

    out = np.full((len(mat), mat.shape[1] * 4), np.nan)
    out[lookback - 1:] = summarize(sliding_window_view(mat, lookback, axis=0).transpose(0, 2, 1))
    return out


def head_table(head: pd.DataFrame) -> np.ndarray:
    """비정형 피처의 요약 입력: 그날 값과 최근 5일 평균(빈칸은 건너뜀). 빈칸은 그대로 둡니다."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.concatenate([head.to_numpy(), head.rolling(5, min_periods=1).mean().to_numpy()], axis=1)


def permute_2026(head: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """가짜 피처: 값이 있는 구간 안에서 날짜(행)를 통째로 뒤섞습니다. 분포는 같고 날짜와의 연결만 끊깁니다."""
    out = head.copy()
    rows = np.flatnonzero(head.notna().any(axis=1).to_numpy())
    out.iloc[rows] = head.iloc[rng.permutation(rows)].to_numpy()
    return out


# ---------------------------------------------------------------- 1. EDA
def eda(mat: pd.DataFrame, head: pd.DataFrame) -> pd.DataFrame:
    """비정형 피처별 채워진 비율과, 수익률·변동성과의 Spearman 순위 상관."""
    ret = mat.iloc[:, 0]
    y = future_cum(ret.to_numpy())
    absr = ret.abs()
    targets = {
        "당일 수익률": ret,
        "다음 날 수익률": pd.Series(y[:, 0], index=mat.index),
        "5일 뒤까지 수익률": pd.Series(y[:, 4], index=mat.index),
        "10일 뒤까지 수익률": pd.Series(y[:, 9], index=mat.index),
        "앞으로 5일 변동성": absr.rolling(5).mean().shift(-5),
    }
    seen = head.notna().any(axis=1)
    rows = []
    for col in head:
        row = {"피처": col, "채워진 비율(%)": round(head.loc[seen, col].notna().mean() * 100, 1)}
        for name, t in targets.items():
            ok = head[col].notna() & t.notna()
            rho, p = spearmanr(head.loc[ok, col], t[ok])
            row[name], row[name + " p"] = round(float(rho), 3), float(p)
        others = mat.loc[seen].corrwith(head.loc[seen, col], method="spearman").abs()
        row["가장 닮은 기존 변수"], row["닮은 정도"] = others.idxmax(), round(float(others.max()), 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    # 여러 번 검정하므로 Benjamini-Hochberg 로 보정한 값을 함께 둡니다 (하루짜리 대상만: 겹치는 기간이 없어 p 값이 유효)
    for name in ("당일 수익률", "다음 날 수익률"):
        p = out[name + " p"].to_numpy()
        order = np.argsort(p)
        adj = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        out[name + " 보정p"] = pd.Series(np.minimum(adj, 1.0), index=order).sort_index().to_numpy()
    return out


# ---------------------------------------------------------------- 2. 직접 추가 (LightGBM)
def lgbm_run(x: np.ndarray, y: np.ndarray, origins: np.ndarray, seed: int) -> np.ndarray:
    """origins 의 각 시점에서 (H, Q) 분위수 예측. 기존 파이프라인의 LightGBM 과 같은 설정입니다."""
    import lightgbm as lgb

    params = {"objective": "quantile", "learning_rate": 0.08, "num_leaves": 8, "min_data_in_leaf": 20,
              "feature_fraction": 0.8, "lambda_l2": 1.0, "verbose": -1, "seed": seed, "num_threads": 4}
    usable = ~np.isnan(x[:, 0])  # 입력 창이 다 찬 행
    out = np.empty((len(origins), H, len(QUANTILES)))
    models: list[list] = []
    for i, t in enumerate(origins):
        if i % RETRAIN_EVERY == 0:
            rows = np.flatnonzero(usable[: t - H + 1])[-MAX_SAMPLES:]  # 정답이 t 이전에 모두 나온 표본만
            models = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for h in range(H):
                    data = lgb.Dataset(x[rows], label=y[rows, h], free_raw_data=False)
                    models.append([lgb.train({**params, "alpha": float(q)}, data, num_boost_round=60) for q in QUANTILES])
        out[i] = np.sort(np.stack([np.stack([m.predict(x[t: t + 1])[0] for m in row]) for row in models]), axis=-1)
    return out


# ---------------------------------------------------------------- 3. 오차 보정 (2단계 Ridge)
def stage2(base_q50: np.ndarray, y: np.ndarray, head_last: np.ndarray, origins: np.ndarray, first_eval: int) -> np.ndarray:
    """기존 모델의 중앙값 예측 오차(y - 예측)를 비정형 피처로 설명하는 Ridge 를 날마다 다시 맞춰 보정값을 냅니다.

    base_q50: (len(origins), H) 기존 모델의 누적 로그수익률 예측. origins 는 비정형 피처가 있는 구간의 예측 시점.
    돌려주는 값: (len(origins), H) 보정값. first_eval 이전이거나 표본이 모자라면 0.
    """
    corr = np.zeros_like(base_q50)
    resid = y[origins] - base_q50
    for i, t in enumerate(origins):
        if t < first_eval:
            continue
        train = np.flatnonzero(origins <= t - H)  # 정답이 t 이전에 모두 나온 예측만
        if len(train) < MIN_STAGE2:
            continue
        xtr = head_last[origins[train]]
        med = np.nanmedian(xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        xtr = np.where(np.isnan(xtr), med, xtr)
        mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        xte = np.where(np.isnan(head_last[t]), med, head_last[t])
        model = RidgeCV(alphas=[10.0, 100.0, 1000.0, 10000.0]).fit((xtr - mu) / sd, resid[train])
        corr[i] = model.predict(((xte - mu) / sd)[None])[0]
    return corr


# ---------------------------------------------------------------- 평가
def per_origin_loss(q: np.ndarray, y: np.ndarray, close_base: np.ndarray) -> dict[str, np.ndarray]:
    """예측 시점 × 예측 기간별 오차. q: (n, H, Q) 누적 로그수익률 분위수, y: (n, H) 실제, close_base: (n,) 기준일 종가."""
    level = close_base[:, None, None] * np.exp(q)
    actual = close_base[:, None] * np.exp(y)
    mid = level[:, :, 2]
    pin = np.mean([np.maximum(a * (actual - level[:, :, k]), (a - 1) * (actual - level[:, :, k]))
                   for k, a in enumerate(QUANTILES)], axis=0)
    pred_dir, act_dir = np.sign(mid - close_base[:, None]), np.sign(actual - close_base[:, None])
    return {"abs": np.abs(mid - actual), "pin": pin, "hit": (pred_dir == act_dir).astype(float),
            "in90": ((actual >= level[:, :, 0]) & (actual <= level[:, :, 4])).astype(float),
            "naive": np.abs(close_base[:, None] - actual)}


def summary(loss: dict[str, np.ndarray]) -> dict[str, float]:
    """전체 평균 지표와 예측 기간(D+1, D+5, D+10)별 MASE."""
    out = {"MASE": loss["abs"].mean() / loss["naive"].mean(), "MAE": loss["abs"].mean(), "Pinball": loss["pin"].mean(),
           "방향 적중": loss["hit"].mean(), "90% 구간 적중": loss["in90"].mean()}
    for h in (1, 5, 10):
        out[f"MASE D+{h}"] = loss["abs"][:, h - 1].mean() / loss["naive"][:, h - 1].mean()
    return {k: float(v) for k, v in out.items()}


def block_boot(diff: np.ndarray, block: int = 10, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """예측 시점별 손실 차이(새 - 기존)의 평균과, 이동 블록 부트스트랩 95% 구간. 음수면 새 쪽이 더 좋습니다."""
    rng = np.random.default_rng(seed)
    m = len(diff)
    starts = rng.integers(0, m - block + 1, size=(n, int(np.ceil(m / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :m]
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    mat, head, close = load_all()
    dates = mat.index
    ret = mat.iloc[:, 0].to_numpy()
    y = future_cum(ret)
    seen = np.flatnonzero(head.notna().any(axis=1).to_numpy())
    missing_dates = [f"{d:%Y-%m-%d}" for d in dates[(dates >= dates[seen[0]]) & ~head.notna().any(axis=1).to_numpy()]]
    print(f"비정형 피처: {dates[seen[0]]:%Y-%m-%d} ~ {dates[seen[-1]]:%Y-%m-%d}, {len(seen)}거래일, 그 사이 빠진 날 {missing_dates}")

    # ---- 1. EDA
    e = eda(mat, head)
    e.to_csv(OUT / "eda_head_features.csv", index=False, encoding="utf-8-sig")
    inter = head.iloc[seen].corr(method="spearman")
    inter.round(3).to_csv(OUT / "eda_head_intercorr.csv", encoding="utf-8-sig")
    print("\n[EDA]")
    print(e.drop(columns=[c for c in e if c.endswith(" p")]).to_string(index=False))

    # ---- 평가 구간
    last = int(np.searchsorted(dates, pd.Timestamp(EVAL_LAST_TARGET), side="right")) - 1 - H
    first = int(np.searchsorted(dates, pd.Timestamp(EVAL_FIRST)))
    ev = np.arange(first, last + 1)
    print(f"\n평가 구간: 예측 시점 {dates[first]:%Y-%m-%d} ~ {dates[last]:%Y-%m-%d} ({len(ev)}일), 정답은 {dates[last + H]:%Y-%m-%d} 까지")
    results, tests = [], []

    # ---- 2. 직접 추가
    hx = head_table(head)
    for lookback in (30, 60):
        bx = base_table(mat.to_numpy(), lookback)
        runs = {"기존 11개": [], "11개 + 비정형": []}
        for seed in LGBM_SEEDS:
            runs["기존 11개"].append(per_origin_loss(lgbm_run(bx, y, ev, seed), y[ev], close[ev]))
            runs["11개 + 비정형"].append(per_origin_loss(lgbm_run(np.hstack([bx, hx]), y, ev, seed), y[ev], close[ev]))
        avg = {k: {m: np.mean([r[m] for r in v], axis=0) for m in v[0]} for k, v in runs.items()}
        for k, v in avg.items():
            results.append({"테스트": "직접 추가", "모델": f"LightGBM L={lookback}", "입력": k, **summary(v)})
        placebo = []
        for j in range(N_PLACEBO_LGBM):
            fake = head_table(permute_2026(head, np.random.default_rng(1000 + j)))
            pl = per_origin_loss(lgbm_run(np.hstack([bx, fake]), y, ev, LGBM_SEEDS[0]), y[ev], close[ev])
            placebo.append(summary(pl))
        base_seed0 = summary(runs["기존 11개"][0])
        for metric, key in (("MAE", "abs"), ("Pinball", "pin")):
            d = (avg["11개 + 비정형"][key] - avg["기존 11개"][key]).mean(axis=1)
            mean, lo, hi = block_boot(d)
            real = summary(runs["11개 + 비정형"][0])[metric] - base_seed0[metric]
            fake_d = np.array([p[metric] - base_seed0[metric] for p in placebo])
            tests.append({"테스트": "직접 추가", "모델": f"LightGBM L={lookback}", "지표": metric, "기존": avg["기존 11개"][key].mean(),
                          "차이(새-기존)": mean, "95% 하한": lo, "95% 상한": hi, "차이(%)": mean / avg["기존 11개"][key].mean() * 100,
                          "가짜 피처 차이 평균": fake_d.mean(), "가짜가 더 좋았던 비율": float((fake_d <= real).mean()),
                          "가짜 횟수": len(fake_d)})
        print(f"  직접 추가 L={lookback} 완료")

    # ---- 3. 오차 보정: 지금 파이프라인의 예측(최고 모델, 앙상블)에 적용
    pred = pd.read_parquet(ROOT / "outputs/full/predictions.parquet")
    board = pd.read_csv(ROOT / "outputs/full/leaderboard.csv")
    top = board.iloc[0]
    picks = {f"지금 1위 모델 ({top.model} L={top.lookback} {top.feature_set})": (pred.model == top.model) & (pred.lookback == top.lookback) & (pred.feature_set == top.feature_set),
             "지금 앙상블": pred.family == "ensemble"}
    s2 = np.arange(seen[0], last + 1)  # 비정형 피처가 있는 첫날부터의 예측 시점
    head_last = head.to_numpy()
    for label, mask in picks.items():
        p = pred[mask].sort_values(["origin_idx", "h"])
        p = p[p.origin_idx.isin(s2)]
        if p.origin_idx.nunique() != len(s2):
            print(f"  [건너뜀] {label}: 예측이 {p.origin_idx.nunique()}/{len(s2)}일만 있습니다")
            continue
        if not np.allclose(p.base.to_numpy()[::H], close[s2]):
            raise ValueError("예측 파일의 기준일 종가가 자료와 다릅니다 (행 번호가 어긋남).")
        q = np.log(p[["q05", "q10", "q50", "q90", "q95"]].to_numpy().reshape(len(s2), H, 5) / close[s2][:, None, None])
        keep = s2 >= first
        base_loss = per_origin_loss(q[keep], y[ev], close[ev])
        corr = stage2(q[:, :, 2], y, head_last, s2, first)
        new_loss = per_origin_loss((q + corr[:, :, None])[keep], y[ev], close[ev])
        results.append({"테스트": "오차 보정", "모델": label, "입력": "기존 그대로", **summary(base_loss)})
        results.append({"테스트": "오차 보정", "모델": label, "입력": "+ 비정형 보정", **summary(new_loss)})
        fakes = []
        for j in range(N_PLACEBO_RIDGE):
            fc = stage2(q[:, :, 2], y, permute_2026(head, np.random.default_rng(5000 + j)).to_numpy(), s2, first)
            fakes.append(summary(per_origin_loss((q + fc[:, :, None])[keep], y[ev], close[ev])))
        for metric, key in (("MAE", "abs"), ("Pinball", "pin")):
            d = (new_loss[key] - base_loss[key]).mean(axis=1)
            mean, lo, hi = block_boot(d)
            fake_d = np.array([f[metric] for f in fakes]) - base_loss[key].mean()
            tests.append({"테스트": "오차 보정", "모델": label, "지표": metric, "기존": base_loss[key].mean(), "차이(새-기존)": mean,
                          "95% 하한": lo, "95% 상한": hi, "차이(%)": mean / base_loss[key].mean() * 100,
                          "가짜 피처 차이 평균": fake_d.mean(), "가짜가 더 좋았던 비율": float((fake_d <= mean).mean()),
                          "가짜 횟수": len(fake_d)})
        print(f"  오차 보정 {label} 완료 (보정이 실제로 들어간 날 {int((np.abs(corr[keep]).sum(axis=1) > 0).sum())}/{len(ev)})")

    res, tst = pd.DataFrame(results), pd.DataFrame(tests)
    res.to_csv(OUT / "model_results.csv", index=False, encoding="utf-8-sig")
    tst.to_csv(OUT / "model_tests.csv", index=False, encoding="utf-8-sig")
    (OUT / "meta.json").write_text(json.dumps({
        "head_first": f"{dates[seen[0]]:%Y-%m-%d}", "head_last": f"{dates[seen[-1]]:%Y-%m-%d}", "head_days": int(len(seen)),
        "eval_first": f"{dates[first]:%Y-%m-%d}", "eval_last": f"{dates[last]:%Y-%m-%d}", "eval_days": int(len(ev)),
        "eval_last_target": f"{dates[last + H]:%Y-%m-%d}", "lgbm_seeds": LGBM_SEEDS, "placebo_lgbm": N_PLACEBO_LGBM,
        "placebo_ridge": N_PLACEBO_RIDGE}, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print("\n[모델 결과]")
    print(res.round(4).to_string(index=False))
    print("\n[전후 차이 검정] (차이가 음수면 비정형 피처를 넣은 쪽이 더 좋음)")
    print(tst.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
