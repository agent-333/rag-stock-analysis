"""최종 보고서(Markdown), 차트(PNG), 웹 페이지용 요약(JSON)을 만듭니다."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.loader import feature_labels  # noqa: E402
from src.evaluation.metrics import test_only  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
BLUE, GRAY, INK = "#0066cc", "#7a7a7a", "#1d1d1f"
SHADES = ["#0066cc", "#1d1d1f", "#7a7a7a", "#2997ff", "#b0b0b5", "#333333"]


def md_table(df: pd.DataFrame, floats: int = 3) -> str:
    """DataFrame 을 Markdown 표로 바꿉니다."""
    def cell(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:,.{floats}f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep, *("| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False))])


def best_per_family(board: pd.DataFrame) -> pd.DataFrame:
    """모델군마다 Pinball 손실이 가장 작은 실험 하나."""
    return board.sort_values("Pinball").groupby("family", sort=False).head(1).reset_index(drop=True)


def charts(out, board: pd.DataFrame, by_h: pd.DataFrame, pred: pd.DataFrame, xai: pd.DataFrame, labels: dict,
           fam: dict, target_name: str = "KOSPI") -> list[str]:
    """비교 차트를 PNG 로 저장하고 파일 이름을 돌려줍니다."""
    best = best_per_family(board)
    names = [f"{fam[r.family]}\n{r.model}" for r in best.itertuples()]
    files = []

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(names, best.MASE, color=[GRAY if f == "naive" else BLUE for f in best.family])
    ax.axhline(1.0, color=INK, lw=1, ls="--")
    for i, v in enumerate(best.MASE):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("MASE (랜덤워크 = 1)")
    ax.set_title("모델군별 최고 실험의 MASE (전체 예측 기간 평균)")
    fig.savefig(out / "chart_leaderboard_mase.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append("chart_leaderboard_mase.png")

    keys = ["family", "lookback", "feature_set"]
    bh = by_h.merge(best[keys], on=keys)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (f, g) in enumerate(bh.groupby("family", sort=False)):
        axes[0].plot(g.h, g.RMSE, marker="o", color=SHADES[i % len(SHADES)], label=fam[f])
        axes[1].plot(g.h, g.MASE, marker="o", color=SHADES[i % len(SHADES)], label=fam[f])
    axes[0].set(xlabel="예측 기간 (D+h)", ylabel="RMSE (지수 포인트)", title="예측 기간별 RMSE")
    axes[1].set(xlabel="예측 기간 (D+h)", ylabel="MASE", title="예측 기간별 MASE")
    axes[1].axhline(1.0, color=INK, lw=1, ls="--")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "chart_horizon_error.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append("chart_horizon_error.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(best))
    ax.bar(x - 0.2, best.PICP80 * 100, 0.4, color=GRAY, label="80% 구간")
    ax.bar(x + 0.2, best.PICP90 * 100, 0.4, color=BLUE, label="90% 구간")
    ax.axhline(80, color=GRAY, lw=1, ls="--")
    ax.axhline(90, color=BLUE, lw=1, ls="--")
    ax.set_xticks(x, names)
    ax.set_ylabel("실제값이 구간 안에 든 비율 (%)")
    ax.set_title("신뢰구간 적중률 (점선: 목표)")
    ax.legend(frameon=False)
    fig.savefig(out / "chart_coverage.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append("chart_coverage.png")

    real = board[board.family != "naive"]
    piv = real.groupby(["family", "lookback"]).Pinball.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(piv.columns)
    for i, lb in enumerate(piv.columns):
        ax.bar(np.arange(len(piv)) + i * w, piv[lb], w, color=SHADES[i], label=f"입력 {lb}일")
    ax.set_xticks(np.arange(len(piv)) + w * (len(piv.columns) - 1) / 2, [fam[f] for f in piv.index])
    ax.set_ylabel("Pinball 손실 (변수 조합 평균)")
    ax.set_title("입력 기간별 비교")
    ax.legend(frameon=False)
    fig.savefig(out / "chart_lookback.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append("chart_lookback.png")

    if len(xai):
        hz = sorted(xai.horizon.unique(), key=lambda s: int(s[1:]))
        fig, axes = plt.subplots(1, len(hz), figsize=(6.5 * len(hz), 4.8))
        for ax, h in zip(np.atleast_1d(axes), hz):
            m = xai[xai.horizon == h].groupby(["feature", "family"]).importance.mean().unstack()
            m = m.loc[[f for f in labels if f in m.index]]
            im = ax.imshow(m, cmap="Blues", vmin=0, vmax=max(0.5, float(np.nanmax(m.to_numpy()))))
            ax.set_xticks(range(m.shape[1]), [fam[c].split(" ", 1)[-1] for c in m.columns], rotation=30, ha="right")
            ax.set_yticks(range(m.shape[0]), [labels[f] for f in m.index])
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    ax.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if m.iat[i, j] > 0.3 else INK)
            ax.set_title(f"변수 영향력 (D+{h[1:]}, 입력 기간 평균)")
        fig.savefig(out / "chart_xai.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        files.append("chart_xai.png")

    top = board[board.family != "naive"].iloc[0]
    sel = pred[(pred.family == top.family) & (pred.lookback == top.lookback) & (pred.feature_set == top.feature_set)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, h in zip(axes, (1, int(pred.h.max()))):
        g = sel[sel.h == h].sort_values("target_date")
        ax.fill_between(g.target_date, g.q05, g.q95, color=BLUE, alpha=0.15, label="90% 구간")
        ax.fill_between(g.target_date, g.q10, g.q90, color=BLUE, alpha=0.25, label="80% 구간")
        ax.plot(g.target_date, g.q50, color=BLUE, lw=1.2, label="예측 중앙값")
        ax.plot(g.target_date, g.actual, color=INK, lw=1.2, label=f"실제 {target_name}")
        ax.set_title(f"D+{h} 예측과 실제 ({top.model}, 입력 {top.lookback}일, {top.feature_set})")
        ax.set_ylabel(target_name)
    axes[0].legend(frameon=False, ncol=4, fontsize=8)
    fig.savefig(out / "chart_forecast_band.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append("chart_forecast_band.png")
    return files


def build(state: dict, c: dict, fam: dict) -> str:
    """보고서와 차트, 요약 JSON 을 만들고 보고서 경로를 돌려줍니다."""
    cfg, out = c["cfg"], c["out"]
    labels = feature_labels(cfg)
    pred = pd.read_parquet(state["predictions_path"])
    pred = test_only(pred)
    board = pd.read_csv(out / "leaderboard.csv")
    by_h = pd.read_csv(out / "leaderboard_by_horizon.csv")
    xai = pd.read_csv(state["xai_path"]) if state.get("xai_path") else pd.DataFrame()
    stats = pd.DataFrame(state["feature_stats"])
    a = state["audit"]
    files = charts(out, board, by_h, pred, xai, labels, fam, cfg["data"]["target_col"])
    best = best_per_family(board)
    real = board[board.family != "naive"]
    hmax = cfg["horizon"]
    show = ["model", "lookback", "feature_set", "MASE", "RMSE", "MAE", "MAPE", "Pinball", "PICP80", "PICP90", "Winkler90", "DA"]
    keys = ["family", "lookback", "feature_set"]
    bh = by_h.merge(best[keys], on=keys)
    hz_mase = bh.pivot(index="model", columns="h", values="MASE").reindex(best.model).reset_index()
    hz_da = bh.pivot(index="model", columns="h", values="DA").reindex(best.model).reset_index()
    hz_picp = bh.pivot(index="model", columns="h", values="PICP90").reindex(best.model).reset_index()
    for t in (hz_mase, hz_da, hz_picp):
        t.columns = ["모델"] + [f"D+{h}" for h in t.columns[1:]]
    lb = real.groupby(["model", "lookback"])[["MASE", "Pinball", "PICP90"]].mean().reset_index()
    fs = real.groupby(["model", "feature_set"])[["MASE", "Pinball", "PICP90"]].mean().reset_index()
    stats_show = stats.assign(feature=stats.feature.map(labels))

    xai_tables, corr_vs_xai = "", pd.DataFrame()
    if len(xai):
        avg = xai.groupby(["horizon", "feature"]).importance.mean().unstack(0)
        rank = xai.groupby(["model", "lookback", "horizon"]).apply(
            lambda g: labels[g.sort_values("importance", ascending=False).feature.iloc[0]], include_groups=False).unstack("horizon")
        rank.columns = [f"가장 큰 변수 (D+{c[1:]})" for c in rank.columns]
        xai_tables = md_table(rank.reset_index().rename(columns={"model": "모델", "lookback": "입력 기간"}))
        sp1, sph = stats.set_index("feature")["spearman_fwd1"].abs(), stats.set_index("feature")[f"spearman_fwd{hmax}"].abs()
        corr_vs_xai = pd.DataFrame({
            "변수": [labels[f] for f in avg.index], "|Spearman| D+1": sp1.reindex(avg.index).to_numpy(),
            "XAI 평균 D+1": avg["h1"].to_numpy(), f"|Spearman| D+{hmax}": sph.reindex(avg.index).to_numpy(),
            f"XAI 평균 D+{hmax}": avg[f"h{hmax}"].to_numpy()}).sort_values("XAI 평균 D+1", ascending=False)

    top = real.iloc[0]
    exps = real[real.family != "ensemble"]   # 실험(모델 × 입력 기간 × 변수 조합)만. 앙상블은 따로 셉니다.
    n_beat = int((exps.MASE < 1).sum())
    lines = [
        f"# {cfg['data']['target_col']} D+1~D+{hmax} 예측 실험 최종 보고서", "",
        f"- 실행 모드: `{state['mode']}` · 평가 구간: {a['test_first']} ~ {a['test_last']} (예측 시점 {a['n_test']}개, 하루씩 전진)",
        f"- 입력: {cfg['data'].get('source_label', 'KRX 원본 7종')}에서 고른 변수 {len(cfg['data']['features'])}개 · 입력 기간 {cfg['lookbacks']}거래일 · 예측 기간 D+1~D+{hmax} · 분위수 {cfg['quantiles']}",
        "- MASE 는 같은 평가 구간에서 랜덤워크(오늘 종가 그대로)의 MAE 대비 비율입니다. 1보다 작아야 랜덤워크보다 낫습니다.",
        "- 이 보고서는 분석 방법을 연습하기 위한 자료이며 투자 권유가 아닙니다.", "",
        "## 1. 결론", "",
        f"- 실험 {len(exps)}개 가운데 랜덤워크보다 MAE 가 작은(MASE < 1) 실험은 {n_beat}개입니다. 앙상블을 포함한 최소 MASE 는 {real.MASE.min():.3f}"
        f" ({real.loc[real.MASE.idxmin(), 'model']}, 입력 {int(real.loc[real.MASE.idxmin(), 'lookback'])}일)입니다.",
        f"- Pinball 손실 기준 1위는 {top.model} (입력 {int(top.lookback)}일, {top.feature_set}) 입니다: MASE {top.MASE:.3f}, "
        f"90% 구간 적중률 {top.PICP90 * 100:.1f}%, 방향 적중률 {top.DA * 100:.1f}%.",
        f"- 랜덤워크 기준선: MAE {board[board.family == 'naive'].MAE.iloc[0]:,.1f}포인트, 90% 구간 적중률 "
        f"{board[board.family == 'naive'].PICP90.iloc[0] * 100:.1f}%.", "",
        "## 2. 데이터 점검 (data_audit)", "",
        f"- 기간 {a['first']} ~ {a['last']}, {a['n_rows']:,}거래일. 결측 {sum(a['missing'].values())}건, 날짜 오름차순 {a['monotonic']}, 가장 긴 휴장 간격 {a['max_gap_days']}일.",
        f"- ADF p 값(첫 예측 시점 이전 자료): " + ", ".join(f"{k} {v}" for k, v in a["adf_p"].items()),
        f"- 비정상으로 판정: {a['nonstationary']}. 타겟은 로그수익률로 바꿔 학습하고, 입력 변수 {a['difference'] or '없음'} 은(는) 1차 차분했습니다.",
        "- 5 표준편차를 넘는 값: " + ", ".join(f"{labels[k]} {v}건" for k, v in a["outliers_5sd"].items()) + " (지우지 않고 그대로 사용).", "",
        "## 3. 변수 관계와 변수 조합 (correlation_feature_selection)", "",
        "첫 예측 시점 이전 자료만 사용했습니다. Granger p 값은 시차 1~5 중 최솟값에 Bonferroni 보정을 한 값입니다.", "",
        md_table(stats_show, 4), "",
        *[f"- `{k}`: {', '.join(labels[x] for x in v)}" for k, v in state["feature_sets"].items()], "",
        "## 4. 실험 구성 (experiment_planner)", "",
        f"- 실험 {len(state['matrix'])}개. 재학습 주기(거래일): {cfg['retrain_every']}. 그 사이에는 매일 최신 입력으로 추론만 합니다.",
        *[f"- 건너뜀 `{k}`: {v}" for k, v in state.get("skipped", {}).items()], "",
        "## 5. 비평가의 판단 기록 (evaluator_and_critic)", "", *[f"{i}. {d}" for i, d in enumerate(state["decisions"], 1)], "",
        "## 6. 리더보드", "", "### 모델군별 최고 실험", "", md_table(best[show]), "",
        "### 전체 상위 15개 (Pinball 손실 순)", "", md_table(board[show].head(15)), "",
        "## 7. 예측 기간별 결과 (모델군별 최고 실험)", "", "### MASE", "", md_table(hz_mase), "",
        "### 방향 적중률 (DA)", "", md_table(hz_da), "", "### 90% 구간 적중률 (PICP)", "", md_table(hz_picp), "",
        "## 8. 입력 기간·변수 조합 비교", "", md_table(lb.rename(columns={"model": "모델", "lookback": "입력 기간"})), "",
        md_table(fs.rename(columns={"model": "모델", "feature_set": "변수 조합"})), "",
        "## 9. 변수 영향력 (xai_attribution)", "",
        "모델군마다 방법이 다릅니다: VAR 은 예측오차 분산분해, Ridge 는 표준화 계수, LightGBM 은 TreeSHAP, "
        "딥러닝은 순열 중요도, GNN 은 노드 제거(ablation), 사전학습 모델은 LOCO 입니다. 값은 합이 1 이 되게 맞췄습니다.", "",
        xai_tables, "", "### 상관관계와 XAI 영향력 비교", "", md_table(corr_vs_xai) if len(corr_vs_xai) else "(없음)", "",
        "## 10. 차트", "", *[f"- ![{f}]({f})" for f in files], "",
    ]
    path = out / "final_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "mode": state["mode"], "audit": a, "config": {k: cfg[k] for k in ("lookbacks", "horizon", "quantiles", "retrain_every")},
        "ensemble": state.get("ensemble", {}),
        "feature_labels": labels, "feature_sets": state["feature_sets"], "feature_stats": state["feature_stats"],
        "skipped": state.get("skipped", {}), "decisions": state["decisions"], "n_experiments": int(len(exps)),
        "n_beat_naive": n_beat, "iteration": int(state.get("iteration", 0)), "families": fam,
        "target": cfg["data"]["target_col"], "source_label": cfg["data"].get("source_label", "KRX 원본 7종"),
        "origins": {k: v.get("origin", "") for k, v in cfg["data"]["features"].items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return str(path)
