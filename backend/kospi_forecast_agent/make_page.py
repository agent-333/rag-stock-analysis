"""실험 결과를 웹 페이지로 만듭니다. 화면 모양은 레포의 DESIGN.md 와 EDA 페이지의 틀을 그대로 씁니다.

실행: python make_page.py --mode full
결과: docs/experiment/kospi_forecast.html
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from eda_krx7 import TEMPLATE, fig, stat, tile, vals  # noqa: E402
from src.evaluation.metrics import test_only  # noqa: E402
from src.evaluation.report import best_per_family  # noqa: E402

PAGE = ROOT.parents[1] / "docs" / "experiment" / "kospi_forecast.html"
SUBNAV = '''  <span class="name">3 · 예측 모델 비교</span>
  <span class="links">
    <a class="plain" href="#pipeline">파이프라인</a><a class="plain" href="#data">데이터</a><a class="plain" href="#models">모델</a>
    <a class="plain" href="#forecasts">모델별 예측</a><a class="plain" href="#ensemble">앙상블</a>
    <a class="plain" href="#interval">신뢰구간</a><a class="plain" href="#compare">비교</a><a class="plain" href="#xai">변수 영향력</a>
    <a class="plain" href="#limits">한계</a><a class="btn-primary" href="#leaderboard">리더보드</a>
  </span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>입력: 국내 시장 자료 7종에서 하나씩 고른 변수 7개와 미국 시장 자료에서 고른 변수 4개 (하루 단위).</li>
    <li>다시 실행: <code>python backend/kospi_forecast_agent/main.py --mode full</code>, 페이지는 <code>make_page.py --mode full</code>.</li>
    <li>자세한 표는 <code>backend/kospi_forecast_agent/outputs/full/final_report.md</code> 에 있습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''
MODEL_INFO = {  # 모델군: (구현, 신뢰구간 만드는 법, 변수 영향력 계산법)
    "var": ("VAR (직접 구현한 최소제곱, 시차 1~2를 BIC로 선택)", "누적 예측오차 분산을 식으로 계산한 정규분포 구간", "예측오차 분산분해"),
    "ridge": ("Ridge 다중 출력 (예측 기간마다 직접 예측)", "학습 잔차 분위수 + ACI 보정", "표준화 계수"),
    "lgbm": ("LightGBM 분위수 회귀 (h와 분위수마다 모델 1개)", "분위수 손실로 직접 학습", "TreeSHAP"),
    "deep": ("iTransformer 방식 (변수 = 토큰, 직접 구현)", "분위수 손실로 직접 학습", "순열 중요도"),
    "gnn": ("MTGNN 방식 축소판 (변수 = 노드, 인접 행렬 학습)", "분위수 손실로 직접 학습", "노드 제거(ablation)"),
    "chronos2": ("Chronos-2 (사전학습 모델, 재학습 없음)", "모델이 분위수를 직접 출력", "LOCO"),   # 예전 실행 결과를 읽을 때만 씁니다
    "chronos3": ("Chronos-3 small (사전학습 모델, 재학습 없음)", "모델이 분위수를 직접 출력", "LOCO"),
    "timesfm": ("TimesFM 3.0 (사전학습 모델, 재학습 없음)", "10~90% 분위수 출력, 5%·95%는 정규 근사", "LOCO"),
    "ensemble": ("모든 실험의 분위수 예측을 가중 평균 (CRPS Learning + BOA)", "결합한 분위수 (전문가가 이미 보정됨)", "–"),
}
NODES = [
    ("data_audit", "결측, 휴장일 정렬, 이상치를 점검하고 ADF 검정으로 비정상 여부를 판정"),
    ("correlation_feature_selection", "첫 예측 시점 이전 자료로 Spearman, 시차 교차상관, Granger, VIF를 계산해 변수 조합을 선정"),
    ("experiment_planner", "입력 기간 × 변수 조합 × 모델군의 실험 목록을 작성"),
    ("rolling_window_runner", "하루씩 전진하며 D+1~D+H 분위수를 예측하고 원지수로 복원해 저장. 끝에 앙상블을 만듦"),
    ("evaluator_and_critic", "지표를 계산하고, 구간 적중률과 MASE를 보고 되돌릴지 결정"),
    ("xai_attribution", "모델군 × 입력 기간별 변수 영향력을 D+1과 D+H로 나눠 추출"),
    ("report_synthesizer", "리더보드, 차트, 최종 보고서를 작성"),
]


def table(headers: list[str], rows: list[list], right: set[int] = frozenset()) -> str:
    """간단한 표 카드."""
    head = "".join(f"<th{' class=\"r\"' if i in right else ''}>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(
        f"<td class=\"{'r' if i in right else 'name' if i == 0 else ''}\">{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="card table-card in-figs"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def section(anchor: str, tone: str, eyebrow: str, title: str, lead: str, inner: str) -> str:
    return (f'<section class="tile {tone}" id="{anchor}"><div class="inner"><p class="eyebrow">{eyebrow}</p>'
            f'<h2>{title}</h2><p class="lead">{lead}</p>{inner}</div></section>')


def pct(v: float, dec: int = 1) -> str:
    return "–" if pd.isna(v) else f"{v * 100:.{dec}f}%"


def build(mode: str, config_path: str | Path | None = None, eda_link: str = "../eda/krx_eda.html") -> tuple[dict, str]:
    """실험 결과 페이지의 (차트 데이터, 본문). config_path 를 주면 그 설정의 결과 폴더와 이름을 씁니다."""
    from src.data.loader import load_config

    conf = load_config(config_path)
    out = ROOT / conf.get("outputs", "outputs") / mode
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    target = conf["data"]["target_col"]                                   # 예측 대상 이름 (KOSPI, NASDAQ)
    source = conf["data"].get("source_label", "국내 시장 자료 7종")        # 입력 자료 이름
    origins = {k: v.get("origin", "") for k, v in conf["data"]["features"].items()}
    board = pd.read_csv(out / "leaderboard.csv")
    by_h = pd.read_csv(out / "leaderboard_by_horizon.csv")
    pred = test_only(pd.read_parquet(out / "predictions.parquet"))  # 평가 구간만 (준비 구간, 11월 이후 제외)
    xai = pd.read_csv(out / "xai_importance.csv")
    stats = pd.DataFrame(s["feature_stats"])
    a, labels, fam, cfg = s["audit"], s["feature_labels"], s["families"], s["config"]
    hmax = cfg["horizon"]
    lb_text = "·".join(str(x) for x in cfg["lookbacks"])   # 입력 기간 목록 (예: 30·60·90)
    fam_short = {k: v.split(" ", 1)[-1] for k, v in fam.items()}
    real = board[board.family != "naive"].reset_index(drop=True)      # 앙상블 포함
    exps = real[real.family != "ensemble"].reset_index(drop=True)      # 실험(모델 × 입력 기간 × 변수 조합)만
    has_ens = bool((real.family == "ensemble").any())
    naive = board[board.family == "naive"].iloc[0]
    best = best_per_family(board)
    top = real.iloc[0]
    low = real.loc[real.MASE.idxmin()]

    def conf_of(r) -> str:
        """실험의 설정을 짧게 적습니다."""
        if r.family == "ensemble":
            return f"실험 {len(exps)}개와 랜덤워크를 결합"
        return "변수 없이 종가만 사용" if r.family == "naive" else f"입력 {int(r.lookback)}일, {r.feature_set}"
    keys = ["family", "lookback", "feature_set"]
    charts: dict[str, dict] = {}

    def name_of(r) -> str:
        return f"{r.model} · {int(r.lookback)}일 · {r.feature_set}" if r.family != "naive" else "랜덤워크 (기준선)"

    # ---------- 리더보드 ----------
    bs = best.sort_values("MASE")
    charts["lb_mase"] = {"type": "hbar", "pos": True, "cats": [fam_short[f] + " · " + m for f, m in zip(bs.family, bs.model)],
                         "v": vals(bs.MASE, 3), "lim": float(np.ceil(bs.MASE.max() * 5) / 5), "dec": 3, "vdec": 3, "tdec": 2,
                         "ref": 1.0, "tip": "MASE"}
    bh = by_h.merge(best[keys], on=keys)
    order = list(bs.family)
    hz = bh.pivot(index="family", columns="h", values="MASE").loc[order]
    charts["lb_heat"] = {"type": "heat", "labels": [fam_short[f] for f in order], "xlabels": [f"D+{h}" for h in hz.columns],
                         "z": [vals(r, 2) for _, r in hz.iterrows()], "lo": float(hz.min().min()) - 0.02,
                         "hi": float(hz.max().max()), "dec": 2, "row": "모델군: ", "col": "예측 기간: ", "lw": 130}
    da = bh.pivot(index="family", columns="h", values="DA").loc[[f for f in order if f != "naive"]] * 100
    charts["lb_da"] = {"type": "heat", "labels": [fam_short[f] for f in da.index], "xlabels": [f"D+{h}" for h in da.columns],
                       "z": [vals(r, 1) for _, r in da.iterrows()], "lo": 40, "hi": max(60.0, float(da.max().max())), "dec": 1,
                       "unit": "%", "row": "모델군: ", "col": "예측 기간: ", "lw": 130}
    sel = pred[(pred.family == top.family) & (pred.lookback == top.lookback) & (pred.feature_set == top.feature_set)]
    dates = sorted(sel.origin.unique())
    nv = pred[pred.family == "naive"]

    # ---------- 모델별 예측 그래프 (D+1 ~ D+H 전부) ----------
    tdates = sorted(pd.to_datetime(pred.target_date.dropna().unique()))   # 첫 시점의 D+1 ~ 마지막 시점의 D+H
    actual = pred.drop_duplicates("target_date").set_index("target_date").actual.reindex(tdates)
    mkey = pd.Series([f"{d:%Y-%m}" for d in tdates])
    months = [[k, int(v.min()), int(v.max())] for k, v in mkey.groupby(mkey).groups.items()]
    nv_err = nv.assign(e=(nv.q50 - nv.actual).abs(), ym=nv.target_date.dt.strftime("%Y-%m"))
    nv_month = nv_err.groupby(["h", "ym"]).e.mean()
    bh_all = by_h.merge(best[keys], on=keys).set_index(["family", "h"])
    fc_models, band_lo, band_hi = {}, [], []
    for r in best.itertuples():
        g = pred[(pred.family == r.family) & (pred.lookback == r.lookback) & (pred.feature_set == r.feature_set)]
        g = g.assign(e=(g.q50 - g.actual).abs(), ym=g.target_date.dt.strftime("%Y-%m"))
        cnt = g.groupby(["h", "ym"]).e.size()
        ratio = (g.groupby(["h", "ym"]).e.mean() / nv_month).where(cnt >= 3)   # 3일이 안 되는 달은 비워 둡니다
        q50, lo, hi, mase_m = [], [], [], []
        for h in range(1, hmax + 1):
            gh = g[g.h == h].sort_values("origin")
            q50.append(vals(gh.q50, 0)); lo.append(vals(gh.q05, 0)); hi.append(vals(gh.q95, 0))
            mase_m.append(vals(ratio.loc[h].reindex([m[0] for m in months]), 3))
            band_lo.append(gh.q05.quantile(0.01)); band_hi.append(gh.q95.quantile(0.99))
        fc_models[r.family] = {"name": r.model, "q50": q50, "lo": lo, "hi": hi, "mase_m": mase_m,
                               "mase": vals(bh_all.loc[r.family].MASE.reindex(range(1, hmax + 1)), 3),
                               "picp": vals(bh_all.loc[r.family].PICP90.reindex(range(1, hmax + 1)) * 100, 1)}
    span = float(actual.max() - actual.min())
    charts["fc"] = {"type": "fc", "dates": [f"{d:%Y-%m-%d}" for d in tdates], "actual": vals(actual, 0), "months": months, "dec": 0,
                    "ymin": float(max(min(actual.min(), np.median(band_lo)) - 0.04 * span, actual.min() - 0.45 * span)),
                    "ymax": float(min(max(actual.max(), np.median(band_hi)) + 0.04 * span, actual.max() + 0.45 * span)),
                    "models": fc_models}

    def fc_card(r, is_best: bool) -> str:
        badge = '<span class="badge">가장 우수</span>' if is_best else ""
        return (f'<figure class="{"fig wide best" if is_best else "fig"}"><figcaption><span class="fig-title">{r.model}{badge}</span>'
                f'<span class="fig-note">{fam_short[r.family]} · {conf_of(r)} · <span data-fc-stat></span></span></figcaption>'
                f'<div class="chart" data-chart="fc" data-model="{r.family}"></div></figure>')

    others = best[best.family != top.family]
    others = pd.concat([others[others.family != "naive"], others[others.family == "naive"]])   # 랜덤워크는 맨 뒤
    picker = ('<div class="hpick" role="group" aria-label="예측 기간 고르기"><span class="lab">예측 기간</span>'
              + "".join(f'<button type="button" data-h="{h}" class="{"on" if h == 1 else ""}" aria-pressed="{"true" if h == 1 else "false"}">D+{h}</button>'
                        for h in range(1, hmax + 1)) + '</div>')
    t_fc = (
        f'<section class="tile light" id="forecasts"><div class="inner wide"><p class="eyebrow">rolling_window_runner</p>'
        f'<h2>모델별 예측과 실제</h2><p class="lead">모델군마다 가장 좋은 실험의 예측을 D+1부터 D+{hmax}까지 모두 그렸습니다. 예측 기간을 누르면 모든 그래프가 함께 바뀝니다.</p>'
        f'{picker}<div class="figs">{fc_card(top, True)}{"".join(fc_card(r, False) for r in others.itertuples())}</div>'
        '<ul class="findings">'
        f'<li><b>그래프 읽는 법</b>: 가로축은 예측한 날(목표일)입니다. D+h 그래프의 파란 점 하나는 그날보다 h거래일 앞선 기준일에 만든 예측입니다.</li>'
        f'<li><b>기준일 이후의 실제값은 쓰지 않습니다</b>: 기준일 하루에 D+1부터 D+{hmax}까지 한꺼번에 예측합니다. D+2 이후를 예측할 때 D+1의 실제값을 넣지 않습니다. '
        'VAR은 자기가 낸 예측값을 다음 날 입력으로 다시 넣어 이어 가고, Ridge·LightGBM·딥러닝·사전학습 모델은 예측 기간마다 기준일까지의 자료로 바로 예측합니다. '
        '그래서 예측 기간이 길수록 예측선이 실제보다 늦게 따라가고 오차가 커집니다.</li>'
        '<li><b>위 그림(선)</b>과 <b>아래 그림(막대)</b>은 따로 그렸지만 가로축 날짜를 똑같이 맞췄습니다. 막대 하나는 그 달에 목표일이 든 예측들의 MASE입니다. '
        '점선(1.0)보다 낮은 파란 막대는 그 달에 랜덤워크보다 정확했다는 뜻이고, 회색 막대는 반대입니다.</li>'
        f'<li>옅은 파란 배경의 카드가 Pinball 손실 기준 1위({top.model})입니다. 모든 카드의 세로축은 같습니다. 구간이 세로축을 벗어나는 모델은 그만큼 구간이 넓은 것입니다.</li>'
        '</ul></div></section>')

    # ---------- 앙상블 ----------
    t_ens = ""
    if has_ens:
        ens = real[real.family == "ensemble"].iloc[0]
        ens_rank = int(real.index[real.family == "ensemble"][0]) + 1
        w = pd.read_csv(out / "ensemble_weights.csv")
        wf = w.groupby(["family", "h"]).weight.sum().unstack()
        wf = wf.loc[wf.mean(axis=1).sort_values(ascending=False).index]
        charts["ens_w"] = {"type": "heat", "labels": [fam_short[f] for f in wf.index], "xlabels": [f"D+{h}" for h in wf.columns],
                           "z": [vals(r * 100, 0) for _, r in wf.iterrows()], "lo": 0, "hi": float(wf.max().max() * 100), "dec": 0,
                           "unit": "%", "row": "모델군: ", "col": "예측 기간: "}
        eh = by_h[by_h.family == "ensemble"].set_index("h").MASE
        single = by_h[~by_h.family.isin(["ensemble", "naive"])].groupby("h").MASE.min()     # 그 예측 기간에서 가장 좋았던 단일 실험
        charts["ens_mase"] = {"type": "bar", "cats": [f"D+{h}" for h in eh.index], "v": vals(eh, 3), "dec": 3, "h": 260}
        n_exp_h = w[w.family != "naive"].groupby("h").apply(lambda g: int((g.weight > 1.0 / len(g)).sum()), include_groups=False)
        topw = w.groupby(["family", "model", "lookback", "feature_set"]).weight.mean().sort_values(ascending=False).head(5)
        ens_rows = [[m, fam_short[f], "–" if f == "naive" else f"{int(lb)}일", fs, f"{v * 100:.1f}%"] for (f, m, lb, fs), v in topw.items()]
        wh1, whH = wf[1].idxmax(), wf[hmax].idxmax()
        t_ens = (
            f'<section class="tile parchment" id="ensemble"><div class="inner"><p class="eyebrow">예측 기간별 정확도 → 가중치</p>'
            f'<h2>앙상블 모델</h2><p class="lead">예측 기간마다 최근에 잘 맞은 모델에 더 큰 가중치를 주어 {int(w.groupby("h").size().iloc[0])}개 예측을 하나로 합쳤습니다.</p>'
            f'<div class="stats">{stat(f"{ens.MASE:.3f}", f"앙상블의 MASE (전체 예측 기간 평균). 순위 {ens_rank}위 / {len(real)}")}'
            f'{stat(pct(ens.PICP90), "앙상블의 90% 구간 적중률")}'
            f'{stat(fam_short[wh1].split(" (")[0], f"D+1에서 가중치가 가장 큰 모델군 ({wf.loc[wh1, 1] * 100:.0f}%)")}'
            f'{stat(fam_short[whH].split(" (")[0], f"D+{hmax}에서 가중치가 가장 큰 모델군 ({wf.loc[whH, hmax] * 100:.0f}%)")}</div>'
            '<ul class="findings">'
            '<li><b>방법</b>: CRPS Learning(Berrisch·Ziel, 2023)입니다. 여러 모델의 분위수 예측을 가중 평균하되, 가중치를 예측 기간(D+1~D+'
            f'{hmax})마다 따로 둡니다. 같은 모델도 가까운 날과 먼 날에서 성적이 다르기 때문입니다. 분위수(5·10·50·90·95%)별 손실은 평균해서 씁니다(분위수 평활). 평가 기간이 250일 안팎이라 양 끝 분위수만의 손실은 잡음이 크기 때문입니다.</li>'
            '<li><b>가중치를 고치는 규칙</b>: BOA(Bernstein Online Aggregation)라는 온라인 학습법으로 날마다 고칩니다. 분위수 손실(Pinball)이 작았던 모델의 가중치가 커집니다. '
            '어느 모델을 쓸지 사람이 미리 고르지 않고, 처음에는 모두 같은 가중치에서 시작합니다.</li>'
            f'<li><b>미래 정보</b>: 기준일의 D+h 가중치는 정답이 이미 나온 예측(h거래일 이전 기준일까지)의 손실만으로 정합니다. D+h 예측은 정답이 h일 늦게 나오므로 가중치를 고치는 속도를 1/h로 줄였습니다. 결합에 들어가는 예측이 이미 구간 보정을 거친 것이라, 합친 뒤에 다시 보정하지는 않았습니다.</li>'
            '<li><b>설정을 고친 과정</b>: 처음에는 속도 조절과 분위수 평활 없이 돌렸는데, 먼 예측 기간에서 최근에 우연히 잘 맞은 모델을 과하게 따라가 단순 평균보다 나빴습니다. 그래서 위 두 가지를 넣었습니다. 이 수정은 평가 구간의 결과를 본 뒤에 한 것이므로, 앙상블의 성적도 조금 낙관적일 수 있습니다.</li>'
            f'<li><b>결과</b>: 앙상블의 MASE는 {ens.MASE:.3f}로 {len(real)}개 가운데 {ens_rank}위(Pinball 기준)입니다. '
            f'예측 기간별로 가장 좋았던 단일 실험의 MASE는 D+1 {single.loc[1]:.3f}, D+{hmax} {single.loc[hmax]:.3f}이고, 앙상블은 D+1 {eh.loc[1]:.3f}, D+{hmax} {eh.loc[hmax]:.3f}입니다. '
            '단일 실험의 최고 성적은 결과를 다 본 뒤에 고른 것이고, 앙상블은 미리 알 수 없는 상태에서 얻은 성적이라는 차이가 있습니다.</li>'
            '</ul>'
            f'<div class="figs">{fig("ens_w", "예측 기간별 모델군 가중치", "평가 구간 평균, 단위 %. 세로로 더하면 100", wide=True)}'
            f'{fig("ens_mase", "앙상블의 예측 기간별 MASE", "1보다 작으면 랜덤워크보다 정확")}'
            + table(["가중치가 큰 실험", "모델군", "입력 기간", "변수 조합", "평균 가중치"], ens_rows, {4}).replace("in-figs", "")
            + '</div></div></section>')
    up_share = float((nv.actual > nv.base).mean())
    top_up = float((sel.q50 > sel.base).mean())
    show = real.head(10)
    lb_table = table(["순위", "모델", "입력 기간", "변수 조합", "MASE", "RMSE", "MAPE", "Pinball", "PICP 90%", "DA"],
                     [[i + 1, r.model, f"{int(r.lookback)}일" if r.lookback else "–", r.feature_set, f"{r.MASE:.3f}", f"{r.RMSE:,.0f}", f"{r.MAPE:.2f}%",
                       f"{r.Pinball:,.1f}", pct(r.PICP90), pct(r.DA)] for i, r in enumerate(show.itertuples())]
                     + [["–", "랜덤워크 (기준선)", "–", "–", f"{naive.MASE:.3f}", f"{naive.RMSE:,.0f}", f"{naive.MAPE:.2f}%",
                         f"{naive.Pinball:,.1f}", pct(naive.PICP90), "–"]], {0, 4, 5, 6, 7, 8, 9})
    n_beat = int((exps.MASE < 1).sum())
    t_board = tile(
        "leaderboard", "dark", "evaluator_and_critic", "리더보드",
        f"기준일 {a['test_first']} ~ {a['test_last']}, 예측 시점 {a['n_test']}개를 하루씩 전진하며 평가했습니다.",
        [stat(f"{len(exps)}개", f"실험 수 (그중 MASE < 1 은 {n_beat}개)" + (", 여기에 앙상블 1개" if has_ens else "")),
         stat(f"{low.MASE:.3f}", f"가장 낮은 MASE ({low.model}, {conf_of(low)})"),
         stat(top.model, f"Pinball 손실 1위 ({conf_of(top)})"),
         stat(pct(top.DA), f"1위 모델의 방향 적중률 (D+1~D+{hmax} 평균)")],
        ["MASE는 같은 평가 구간에서 랜덤워크(오늘 종가가 그대로 이어진다고 보는 예측)의 평균 절대 오차 대비 비율입니다. 1보다 작아야 랜덤워크보다 낫습니다.",
         (f"실험 {len(exps)}개 중 {n_beat}개가 랜덤워크보다 오차가 작았습니다. 가장 좋은 것도 차이는 {abs(1 - low.MASE) * 100:.1f}% 정도입니다." if n_beat else
          f"실험 {len(exps)}개 중 랜덤워크보다 오차가 작은 것은 없었습니다. 가장 좋은 것도 랜덤워크보다 오차가 {abs(low.MASE - 1) * 100:.1f}% 큽니다."),
         "순위는 Pinball 손실(분위수 예측 전체의 정확도) 기준입니다. 표의 RMSE와 Pinball 단위는 지수 포인트입니다.",
         f"방향 적중률을 읽을 때: 평가 구간에서 실제로 오른 비율이 {up_share * 100:.1f}%였습니다. '항상 오른다'고만 해도 이만큼 맞습니다. "
         f"1위 모델은 예측의 {top_up * 100:.0f}%가 '오른다'였고 적중률은 {top.DA * 100:.1f}%입니다. D+1~D+{hmax} 예측은 기간이 겹쳐서 표본이 서로 독립이 아닙니다.",
         f"{len(real)}개 중 가장 좋은 것을 고른 결과이므로, 1위의 성능은 실제보다 좋게 보일 수 있습니다. 그래서 고르는 데 쓰지 않은 11월로 한 번 더 확인했습니다(4번 메뉴)."],
        [fig("lb_mase", "모델군별 최고 실험의 MASE", "점선은 랜덤워크(1.0). 왼쪽일수록 좋음"),
         fig("lb_heat", "예측 기간별 MASE", "모델군별 최고 실험. 색이 진할수록 오차가 큼"),
         fig("lb_da", "예측 기간별 방향 적중률", "기준일 대비 D+h 의 오르내림을 맞힌 비율. 50%가 동전 던지기", wide=True)])
    t_table = section("board-table", "light", "상세", "상위 10개 실험", "Pinball 손실이 작은 순서입니다.",
                      f'<div class="figs">{lb_table}</div>')

    # ---------- 신뢰구간 ----------
    bp = best.sort_values("PICP90", ascending=False)
    charts["picp"] = {"type": "hbar", "pos": True, "cats": [fam_short[f] + " · " + m for f, m in zip(bp.family, bp.model)],
                      "v": vals(bp.PICP90 * 100, 1), "lim": 100, "dec": 1, "vdec": 1, "tdec": 0, "ref": 90, "unit": "%", "tip": "90% 구간 적중률"}
    pc = bh.pivot(index="family", columns="h", values="PICP90").loc[order] * 100
    charts["picp_heat"] = {"type": "heat", "labels": [fam_short[f] for f in order], "xlabels": [f"D+{h}" for h in pc.columns],
                           "z": [vals(r, 0) for _, r in pc.iterrows()], "lo": 60, "hi": 100, "dec": 0, "unit": "%",
                           "row": "모델군: ", "col": "예측 기간: ", "lw": 130}
    ok = int(((exps.PICP90 >= 0.85) & (exps.PICP90 <= 0.95)).sum())
    t_int = tile(
        "interval", "light", "신뢰구간", "구간은 얼마나 맞았나",
        "90% 구간이면 실제값이 10번 중 9번은 그 안에 들어와야 합니다.",
        [stat(pct(top.PICP90), "1위 모델의 90% 구간 적중률"), stat(pct(top.PICP80), "1위 모델의 80% 구간 적중률"),
         stat(f"{ok}/{len(exps)}", "90% 구간 적중률이 85~95% 안에 든 실험"),
         stat(f"{top.Width90:.1f}%", "1위 모델의 90% 구간 평균 폭 (기준일 종가 대비)")],
        ["PICP는 실제값이 구간 안에 들어온 비율입니다. 목표보다 낮으면 구간이 너무 좁고, 높으면 너무 넓은 것입니다.",
         "ACI(Adaptive Conformal Inference)는 지나간 예측이 빗나가면 구간을 넓히고 맞으면 좁히는 보정입니다. 정답이 이미 나온 예측의 오차만 씁니다.",
         "비평가 노드가 상위 모델의 적중률이 목표 범위를 벗어난 것을 보고, 모든 모델에 ACI 보정을 적용하도록 한 번 되돌렸습니다." if any(
             "ACI 보정 적용" in d for d in s["decisions"]) else "비평가 노드가 확인한 결과 상위 모델의 적중률이 목표 범위 안에 있어 재보정 없이 진행했습니다.",
         f"랜덤워크 기준선의 90% 구간 적중률은 {pct(naive.PICP90)}입니다."],
        [fig("picp", "모델군별 90% 구간 적중률", "점선은 목표 90%"),
         fig("picp_heat", "예측 기간별 90% 구간 적중률", "모델군별 최고 실험, 단위 %")])

    # ---------- 입력 기간·변수 조합 ----------
    fams = [f for f in order if f not in ("naive", "ensemble")]
    lbp = exps.groupby(["family", "lookback"]).MASE.mean().unstack().loc[fams]
    charts["cmp_lb"] = {"type": "heat", "labels": [fam_short[f] for f in fams], "xlabels": [f"입력 {c}일" for c in lbp.columns],
                        "z": [vals(r, 3) for _, r in lbp.iterrows()], "lo": float(lbp.min().min()) - 0.01,
                        "hi": float(lbp.max().max()), "dec": 3, "row": "모델군: ", "col": "", "lw": 130}
    fsp = exps.groupby(["family", "feature_set"]).MASE.mean().unstack().loc[fams]
    charts["cmp_fs"] = {"type": "heat", "labels": [fam_short[f] for f in fams], "xlabels": list(fsp.columns),
                        "z": [vals(r, 3) for _, r in fsp.iterrows()], "lo": float(np.nanmin(fsp.to_numpy())) - 0.01,
                        "hi": float(np.nanmax(fsp.to_numpy())), "dec": 3, "row": "모델군: ", "col": "변수 조합: ", "lw": 130}
    lb_mean = exps.groupby("lookback").MASE.mean()
    fs_mean = exps.groupby("feature_set").MASE.mean()
    t_cmp = tile(
        "compare", "parchment", "experiment_planner", "입력 기간과 변수 조합 비교",
        f"입력 기간 {lb_text}거래일과 변수 조합별로 MASE 평균을 냈습니다.",
        [stat(f"{int(lb_mean.idxmin())}일", f"평균 MASE가 가장 낮은 입력 기간 ({lb_mean.min():.3f})"),
         stat(f"{int(lb_mean.idxmax())}일", f"가장 높은 입력 기간 ({lb_mean.max():.3f})"),
         stat(fs_mean.idxmin(), f"평균 MASE가 가장 낮은 변수 조합 ({fs_mean.min():.3f})"),
         stat(fs_mean.idxmax(), f"가장 높은 변수 조합 ({fs_mean.max():.3f})")],
        [f"VAR은 입력 기간이 곧 추정에 쓰는 자료 길이입니다. 30일은 변수 {len(labels)}개를 추정하기에 짧아서 오차가 커집니다.",
         "Ridge와 LightGBM은 입력 기간 안의 값을 요약(마지막 값, 최근 5일 평균, 전체 평균, 표준편차)해서 넣었습니다.",
         "변수 조합: " + " / ".join(f"<strong>{k}</strong> = {', '.join(labels[x] for x in v)}" for k, v in s["feature_sets"].items())],
        [fig("cmp_lb", "입력 기간별 MASE", "변수 조합 평균. 색이 진할수록 오차가 큼"),
         fig("cmp_fs", "변수 조합별 MASE", "입력 기간 평균. 색이 진할수록 오차가 큼")])

    # ---------- XAI ----------
    feats = [f for f in labels if f in set(xai.feature)]
    xf = [f for f in fams if f in set(xai.family)]
    figs_x = []
    for h in ("h1", f"h{hmax}"):
        m = xai[xai.horizon == h].groupby(["feature", "family"]).importance.mean().unstack().loc[feats, xf]
        charts[f"xai_{h}"] = {"type": "heat", "labels": [labels[f] for f in feats], "xlabels": [fam_short[f].split(" ")[0] for f in xf],
                              "z": [vals(r, 2) for _, r in m.iterrows()], "lo": 0, "hi": max(0.5, float(m.max().max())), "dec": 2,
                              "row": "변수: ", "col": "모델군: ", "lw": 150}
        figs_x.append(fig(f"xai_{h}", f"변수 영향력 (D+{h[1:]})", f"입력 기간 {lb_text}일 평균. 열마다 합이 1"))
    avg = xai.groupby(["horizon", "feature"]).importance.mean().unstack(0).loc[feats]
    top1, toph = avg["h1"].idxmax(), avg[f"h{hmax}"].idxmax()
    st = stats.set_index("feature")
    t_xai = tile(
        "xai", "dark", "xai_attribution", "어떤 변수가 예측에 쓰였나",
        "모델군마다 다른 방법으로 변수 영향력을 계산해 합이 1이 되게 맞췄습니다.",
        [stat(labels[top1], f"D+1 예측에서 평균 영향력이 가장 큰 변수 ({avg.loc[top1, 'h1']:.2f})"),
         stat(labels[toph], f"D+{hmax} 예측에서 가장 큰 변수 ({avg.loc[toph, f'h{hmax}']:.2f})"),
         stat(f"{len(xf)}종", "영향력을 계산한 모델군"), stat(f"{len(cfg['lookbacks'])}개", f"비교한 입력 기간 ({', '.join(str(x) for x in cfg['lookbacks'])}일)")],
        ["계산 방법: VAR은 예측오차 분산분해, Ridge는 표준화 계수, LightGBM은 TreeSHAP, 딥러닝은 순열 중요도(변수를 섞었을 때 손실 증가), GNN은 노드 제거, 사전학습 모델은 LOCO(변수를 하나씩 빼고 예측이 얼마나 달라지는지)입니다.",
         f"방법이 서로 달라서 모델군 사이의 숫자를 그대로 비교하기는 어렵습니다. 같은 모델군 안에서 D+1과 D+{hmax}이 어떻게 다른지를 보는 용도입니다.",
         "영향력이 크다는 것은 '모델이 그 변수에 많이 기댔다'는 뜻이지, 그 변수가 실제로 미래를 잘 맞힌다는 뜻은 아닙니다. 리더보드에서 보듯 예측력 자체가 약합니다."],
        figs_x)
    rank = xai.loc[xai.groupby(["family", "lookback", "horizon"]).importance.idxmax()]
    rk = rank.assign(feature=rank.feature.map(labels)).pivot_table(index=["family", "lookback"], columns="horizon", values="feature", aggfunc="first")
    rk = rk.loc[[i for i in rk.index if i[0] in xf]]
    cmp_rows = [[labels[f], f"{abs(st.loc[f, 'spearman_fwd1']):.3f}", f"{avg.loc[f, 'h1']:.2f}", f"{abs(st.loc[f, f'spearman_fwd{hmax}']):.3f}",
                 f"{avg.loc[f, f'h{hmax}']:.2f}"] for f in avg.sort_values("h1", ascending=False).index]
    t_xai_table = section(
        "xai-table", "light", "상세", "입력 기간·예측 기간별 핵심 변수", "모델군과 입력 기간마다 영향력이 가장 큰 변수입니다.",
        '<div class="figs">' + table(["모델군", "입력 기간", "핵심 변수 (D+1)", f"핵심 변수 (D+{hmax})"],
                                     [[fam_short[i[0]], f"{i[1]}일", r["h1"], r[f"h{hmax}"]] for i, r in rk.iterrows()])
        + table(["변수", "상관 크기 (D+1)", "XAI 영향력 (D+1)", f"상관 크기 (D+{hmax})", f"XAI 영향력 (D+{hmax})"], cmp_rows, {1, 2, 3, 4})
        + '</div><ul class="findings"><li>아래 표의 "상관 크기"는 첫 예측 시점 이전 자료에서 변수와 이후 수익률의 Spearman 상관 절댓값입니다.</li>'
          '<li>상관은 모두 0.1 안팎으로 작습니다. 모델이 어떤 변수에 영향력을 크게 주더라도 그 근거가 되는 관계 자체가 약하다는 뜻입니다.</li></ul>')

    # ---------- 파이프라인 ----------
    decisions = "".join(f"<li>{d}</li>" for d in s["decisions"])
    loops = s["iteration"]
    t_pipe = section(
        "pipeline", "light", "LangGraph", "실험 파이프라인", "노드 7개가 순서대로 실행되고, 비평가 노드가 필요하면 앞 단계로 되돌립니다.",
        f'<div class="stats">{stat("7개", "노드 수")}{stat(f"{loops}회", "비평가가 되돌린 횟수 (최대 2회)")}'
        f'{stat(f"{len(real)}개", "최종 실험 수")}{stat("SQLite", "단계별 상태 저장(체크포인트)")}</div>'
        '<div class="figs">' + table(["순서", "노드", "하는 일"], [[i + 1, f"<code>{n}</code>", d] for i, (n, d) in enumerate(NODES)], {0})
        + f'</div><ul class="findings"><li>되돌림 규칙: 상위 모델의 90% 구간 적중률이 85~95%를 벗어나면 구간을 재보정하고, 모든 모델의 MASE가 1 이상이면 변수 조합을 다시 찾습니다.</li>'
          f'<li>실제 실행에서 노드가 남긴 판단 기록입니다.<ol>{decisions}</ol></li></ul>')

    # ---------- 데이터 ----------
    diff = set(a["difference"])
    feat_rows = [[labels[f], s_origin, f"{a['adf_p'][f]:.4f}", "1차 차분" if f in diff else "그대로", f"{st.loc[f, 'spearman_fwd1']:+.3f}",
                  f"{st.loc[f, f'spearman_fwd{hmax}']:+.3f}", f"{st.loc[f, 'ccf_max_abs']:.3f} ({int(st.loc[f, 'ccf_best_lag'])}일)",
                  "–" if pd.isna(st.loc[f, "granger_p"]) else f"{st.loc[f, 'granger_p']:.3f}", f"{st.loc[f, 'vif']:.2f}"]
                 for f, s_origin in ((f, origins.get(f, "")) for f in labels)]
    feat_rows = [[str(c).replace("-", "−") if i >= 4 else c for i, c in enumerate(r)] for r in feat_rows]
    t_data = section(
        "data", "parchment", "data_audit · correlation_feature_selection", "입력 데이터와 변수",
        f"{source}에서 변수를 하나씩 골랐습니다. 통계는 모두 첫 예측 시점 이전 자료로 계산했습니다.",
        f'<div class="stats">{stat(f"{a["n_rows"]:,}일", f"{a["first"]} ~ {a["last"]}")}{stat(f"{len(labels)}개", "입력 변수")}'
        f'{stat(f"{a["adf_p"]["log_" + target]:.2f}", f"{target} 로그 수준의 ADF p값 (비정상)")}{stat(f"{sum(a["missing"].values())}건", "결측")}</div>'
        '<div class="figs">' + table(["변수", "원본", "ADF p값", "처리", "상관 (D+1)", f"상관 (D+{hmax})", "최대 교차상관 (시차)", "Granger p값", "VIF"],
                                     feat_rows, {2, 4, 5, 6, 7, 8})
        + f'</div><ul class="findings"><li>{target} 지수는 단위근이 있어(비정상) 로그수익률로 바꿔 학습했고, 예측한 누적 로그수익률을 기준일 종가에 곱해 원지수로 되돌렸습니다.</li>'
          f'<li>입력 변수 중 ADF p값이 0.05를 넘은 것은 1차 차분했습니다: {", ".join(labels[f] for f in a["difference"]) or "없음"}.</li>'
          '<li>Granger p값은 시차 1~5 중 가장 작은 값에 Bonferroni 보정을 한 값입니다. 0.05보다 작으면 그 변수의 과거가 지수 수익률을 설명하는 데 도움이 된다는 뜻입니다.</li>'
          '<li>미래 정보 누출 방지: 표준화, 변수 조합 선정, ACI 보정은 모두 각 예측 시점 이전 자료만 씁니다. 이를 확인하는 테스트가 모두 통과했습니다.</li></ul>')

    # ---------- 모델 ----------
    every = cfg["retrain_every"]
    ran = set(real.family)
    m_rows = [[fam[k], MODEL_INFO[k][0], MODEL_INFO[k][1], f"{every[k]}거래일" if k in every else "매일 가중치 갱신", MODEL_INFO[k][2],
               "실행" if k in ran else "건너뜀 (패키지 없음)"] for k in MODEL_INFO if k in fam and (k in every or (k == "ensemble" and has_ens))]
    fm_keys = [k for k in ("chronos3", "timesfm") if k in ran]
    fm_ran = bool(fm_keys)
    fm_best = {k: exps[exps.family == k].sort_values("MASE").iloc[0] for k in fm_keys}
    fm_line = ("다시 학습하지 않고 쓴 사전학습 모델의 가장 좋은 MASE는 "
               + ", ".join(f"{r.model} {r.MASE:.3f}(90% 구간 적중률 {pct(r.PICP90)})" for k, r in fm_best.items())
               + "입니다.") if fm_ran else "사전학습 모델(Chronos-3, TimesFM 3.0)은 이번 실행에 포함되지 않았습니다."
    skipped = "".join(f"<li><strong>{k}</strong>: {v}</li>" for k, v in s["skipped"].items())
    t_models = section(
        "models", "light", "모델", f"비교한 모델군 {len(m_rows)}종", "모든 모델은 같은 인터페이스(fit, predict_quantiles, get_feature_importance)를 씁니다.",
        '<div class="figs">' + table(["모델군", "구현", "신뢰구간", "재학습 주기", "변수 영향력", "상태"], m_rows) + '</div>'
        '<ul class="findings"><li>재학습 사이에는 모수를 고정하고, 매일 최신 입력으로 추론만 합니다.</li>'
        '<li>딥러닝과 GNN은 학습 시간을 줄이려고 작은 크기로 직접 구현했습니다. 논문의 원래 구조를 그대로 옮긴 것은 아닙니다.</li>'
        f'<li>건너뛴 모델과 설치 방법:<ul>{skipped or "<li>없음</li>"}</ul></li></ul>')

    # ---------- 한계 ----------
    t_lim = section(
        "limits", "parchment", "해석할 때", "한계와 주의할 점", "결과를 읽을 때 함께 봐야 할 내용입니다.",
        '<ul class="findings">'
        + (f'<li>평가 구간({a["test_first"]} ~ {a["test_last"]})은 변동성이 매우 컸던 시기입니다. 다른 시기에는 순위가 달라질 수 있습니다.</li>' if target == "KOSPI" else
           f'<li>평가 구간은 {a["test_first"]} ~ {a["test_last"]}의 1년입니다. 다른 시기에는 순위가 달라질 수 있습니다.</li>')
        + ''
        f'<li>{len(real)}개 중 가장 좋은 것을 평가 구간의 성적으로 골랐습니다. 여러 개 중 최고를 고르면 우연히 좋았던 것이 뽑히므로, 1위의 수치는 낙관적입니다. '
        f'평가에 쓴 정답은 {a.get("test_last_target", a["test_last"])}까지이고, 그 뒤 11월은 고르는 데 쓰지 않고 4번 메뉴(실사례 검증)에서 따로 확인했습니다.</li>'
        '<li>비평가 노드의 재보정 결정도 평가 구간의 적중률을 보고 내린 것입니다. 엄밀하게는 별도의 검증 구간으로 결정해야 합니다.</li>'
        + (
            '<li>사전학습 모델(Chronos-3 small, TimesFM 3.0)은 이 자료로 다시 학습하지 않고 받은 그대로 썼습니다(제로샷). 이 모델들이 미리 학습한 자료에 평가 기간의 시장 자료가 들어 있었는지는 확인할 수 없습니다.</li>'
            '<li>TimesFM 3.0은 10~90% 분위수만 내므로 5%와 95%는 정규분포를 가정해 늘려 잡은 근사값입니다. 또 TimesFM 3.0의 가중치는 비상업·연구용 라이선스입니다.</li>'
            if fm_ran else
            '<li>사전학습 모델(Chronos-3, TimesFM 3.0)은 이번 실행에 포함되지 않았습니다.</li>')
        +
        '<li>GPU가 있지만 CPU용 torch로 실행했습니다. 모델이 작아서 CPU로도 충분했고, GPU용 torch를 설치하면 코드가 자동으로 GPU를 씁니다.</li>'
        '<li>MASE는 표준 정의(학습 구간의 오차로 나눔) 대신, 같은 평가 구간의 랜덤워크 오차로 나눴습니다. KOSPI 실험에서 학습 구간과 평가 구간의 변동성이 크게 달라 표준 정의로는 비교가 어려웠기 때문입니다.</li>'
        '</ul>')

    hero = (
        f'<section class="tile light hero"><div class="inner"><h1>{target} D+1~D+{hmax} 예측 실험</h1>'
        f'<p class="lead">{source}로 {hmax}거래일 앞까지 예측하는 모델 {len(ran) - has_ens}종{"과 이들을 합친 앙상블" if has_ens else ""}을 LangGraph 파이프라인으로 비교했습니다.</p>'
        '<p class="cta"><a class="btn-primary" href="#leaderboard">리더보드 보기</a>'
        f'<a class="btn-secondary" href="{eda_link}">데이터 EDA</a></p>'
        f'<div class="stats">{stat(f"{len(exps)}개", "실험 (모델 × 입력 기간 × 변수 조합)")}{stat(f"{a["n_test"]}일", "하루씩 전진하며 평가한 예측 시점")}'
        f'{stat(f"{low.MASE:.3f}", "가장 낮은 MASE (랜덤워크 = 1)")}{stat(f"{n_beat}/{len(exps)}", "랜덤워크보다 오차가 작은 실험")}</div></div></section>')
    concl = "".join(f"<li>{x}</li>" for x in [
        f"실험 {len(exps)}개 중 랜덤워크보다 평균 절대 오차가 작은 것은 {n_beat}개입니다. 가장 낮은 MASE는 {low.MASE:.3f}({low.model}, {conf_of(low)})입니다.",
        f"분위수 예측 전체로 본 1위는 {top.model}({conf_of(top)})입니다. MASE {top.MASE:.3f}, 90% 구간 적중률 {pct(top.PICP90)}, 방향 적중률 {pct(top.DA)}.",
        f"예측 기간을 D+{hmax}까지 늘렸습니다. 기준일 하루에 D+1~D+{hmax}을 한꺼번에 예측하고, 그 사이의 실제값은 넣지 않습니다. 모든 모델의 예측 그래프는 '모델별 예측'에 있습니다.",
        f"모델군별 최고 실험의 MASE는 " + ", ".join(f"{fam_short[r.family]} {r.MASE:.3f}" for r in bs.itertuples() if r.family != "naive") + "입니다.",
        f"입력 기간은 {int(lb_mean.idxmin())}일이 평균적으로 가장 좋았고({lb_mean.min():.3f}), {int(lb_mean.idxmax())}일이 가장 나빴습니다({lb_mean.max():.3f}).",
        f"비평가 노드는 {loops}회 되돌렸습니다. " + ("구간 적중률이 목표를 벗어나 모든 모델에 ACI 보정을 적용했습니다. " if any("ACI 보정 적용" in d for d in s["decisions"]) else "")
        + ("모든 모델의 MASE가 1 이상이어서 변수 조합을 다시 찾았습니다." if any("변수 조합 재탐색" in d for d in s["decisions"]) else ""),
        fm_line,
    ])
    t_concl = section("findings", "parchment", "요약", "핵심 결과", "먼저 결론부터 정리했습니다.", f'<ol class="findings">{concl}</ol>')

    body = hero + t_concl + t_pipe + t_data + t_models + t_board + t_table + t_fc + t_ens + t_int + t_cmp + t_xai + t_xai_table + t_lim
    return {"dates": [f"{pd.Timestamp(d):%Y-%m-%d}" for d in dates], "charts": charts}, body


CASE_SUBNAV = '''  <span class="name">4 · 실사례 검증</span>
  <span class="links">
    <a class="plain" href="#all">한눈에 보기</a><a class="plain" href="#each">기준일별</a><a class="plain" href="#errors">오차</a>
    <a class="plain" href="#notes">읽는 법</a>
  </span>'''
CASE_FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>3번 메뉴에서 10월 말까지의 성적으로 고른 1위 모델을 그대로 썼습니다. 그 뒤(11월 이후) 자료는 모델을 고르는 데 쓰지 않았습니다.</li>
    <li>기준일은 평가가 끝난 뒤의 매주 월요일 장 마감 시점입니다. 그날 종가까지의 자료로 D+1부터 D+10까지 한꺼번에 예측했습니다.</li>
    <li>실제 지수는 자료의 마지막 날까지만 있습니다. 그 뒤는 예측만 표시했습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''


def build_case(mode: str, config_path: str | Path | None = None, top_key: tuple[str, int, str] | None = None) -> tuple[dict, str]:
    """'4 실사례 검증' 메뉴의 (차트 데이터, 본문). 11월 매주 월요일을 기준일로 1위 모델의 예측과 실제를 비교합니다."""
    from src.data.loader import load_config, load_dataset

    conf = load_config(config_path)
    out = ROOT / conf.get("outputs", "outputs") / mode
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    target, hmax, a = conf["data"]["target_col"], conf["horizon"], s["audit"]
    board = pd.read_csv(out / "leaderboard.csv")
    real = board[board.family != "naive"].reset_index(drop=True)
    top = real.iloc[0]
    if top_key:  # 평가 성적 1위가 아니라, 미리(검증 구간에서) 골라 둔 설정을 쓸 때
        top = real[(real.family == top_key[0]) & (real.lookback == top_key[1]) & (real.feature_set == top_key[2])].iloc[0]
    pred = pd.read_parquet(out / "predictions.parquet")
    pick = lambda f, lb, fs: pred[(pred.family == f) & (pred.lookback == lb) & (pred.feature_set == fs)]  # noqa: E731
    sel = pick(top.family, top.lookback, top.feature_set)
    nv = pred[pred.family == "naive"]
    close = load_dataset(conf)[target]
    cal = close.index
    # 기준일: 그 달의 매주 (월)요일. 쉬는 날이면 그 주의 다음 거래일.
    # 설정: {month: "2026-11"} 한 달, 또는 {start: "2026-11-01", end: "2026-12-11"} 기간. end 가 없으면 자료의 마지막 날까지.
    show = conf.get("showcase", {"month": f"{cal[-1]:%Y-%m}", "weekday": 0})
    if "start" in show:
        s_first, s_last = pd.Timestamp(show["start"]), min(pd.Timestamp(show.get("end", cal[-1])), cal[-1])
    else:
        _m = pd.Period(show["month"], freq="M")
        s_first, s_last = _m.start_time, _m.end_time
    origins = []
    for day in pd.date_range(s_first, s_last, freq="D"):
        if day.weekday() != show["weekday"]:
            continue
        week = cal[(cal >= day) & (cal < day + pd.Timedelta(days=7)) & (cal <= s_last)]
        if len(week):
            origins.append(week[0])
    months = sorted({o.month for o in origins})
    span = f"{months[0]}월" if len(months) == 1 else f"{months[0]}~{months[-1]}월"   # 화면에 쓰는 기간 이름 (예: 11월, 11~12월)
    last_actual = f"{cal[-1]:%Y-%m-%d}"
    future = pd.bdate_range(cal[-1] + pd.Timedelta(days=1), periods=hmax + 5)   # 자료가 끝난 뒤의 날짜(평일 기준, 휴장일은 반영하지 못함)
    axis = cal.append(future)
    pos = {d: i for i, d in enumerate(axis)}
    charts: dict[str, dict] = {}
    weekday_kr = "월화수목금토일"

    def fan(o: pd.Timestamp, with80: bool) -> tuple[dict, pd.DataFrame]:
        g = sel[sel.origin == o].sort_values("h")
        f = {"name": f"{o:%m-%d}", "base": round(float(g.base.iloc[0]), 2), "q50": vals(g.q50, 0), "lo90": vals(g.q05, 0), "hi90": vals(g.q95, 0)}
        if with80:
            f["lo80"], f["hi80"] = vals(g.q10, 0), vals(g.q90, 0)
        return f, g

    def window(first: int, last: int) -> tuple[list[str], list]:
        days = axis[first:last + 1]
        return [f"{d:%Y-%m-%d}" for d in days], [round(float(close[d]), 2) if d in close.index else None for d in days]

    # 한눈에 보기
    i0, i1 = pos[origins[0]] - 15, pos[origins[-1]] + hmax
    d_all, act_all = window(i0, i1)
    fans = []
    for o in origins:
        f, _ = fan(o, False)
        fans.append({**f, "origin": pos[o] - i0})
    charts["case_all"] = {"type": "case", "dates": d_all, "actual": act_all, "fans": fans, "target": target, "dec": 0, "h": 380}

    # 기준일별
    cards, rows, err_rows, err_labels = [], [], [], []
    stats_all = []
    for k, o in enumerate(origins):
        f, g = fan(o, True)
        j0, j1 = pos[o] - 12, pos[o] + hmax
        d, act = window(j0, j1)
        charts[f"case_{k}"] = {"type": "case", "dates": d, "actual": act, "fans": [{**f, "origin": pos[o] - j0}], "target": target, "dec": 0, "h": 300}
        known = g[g.actual.notna()]
        nk = nv[(nv.origin == o) & nv.actual.notna()]
        n = len(known)
        label = f"{o:%m월 %d일}({weekday_kr[o.weekday()]})"
        if n:
            mape = float(((known.q50 - known.actual).abs() / known.actual).mean() * 100)
            nmape = float(((nk.q50 - nk.actual).abs() / nk.actual).mean() * 100)
            in90 = int(((known.actual >= known.q05) & (known.actual <= known.q95)).sum())
            in80 = int(((known.actual >= known.q10) & (known.actual <= known.q90)).sum())
            last = known.iloc[-1]
            note = (f"확인된 {n}거래일의 평균 오차 {mape:.2f}% (랜덤워크 {nmape:.2f}%). 90% 구간 안 {in90}/{n}일, 80% 구간 안 {in80}/{n}일")
            stats_all.append((n, mape, nmape, in90, in80))
            rows.append([label, f"{g.base.iloc[0]:,.2f}", f"{n}일", f"{mape:.2f}%", f"{nmape:.2f}%", f"{in90}/{n}",
                         f"D+{int(last.h)} 예측 {last.q50:,.0f} / 실제 {last.actual:,.0f}"])
        else:
            note = "기준일이 자료의 마지막 날이라 아직 비교할 실제값이 없습니다. 예측만 표시했습니다"
            rows.append([label, f"{g.base.iloc[0]:,.2f}", "0일", "–", "–", "–", f"D+{hmax} 예측 {g.q50.iloc[-1]:,.0f}"])
        cards.append(f'<figure class="fig{" wide" if len(origins) % 2 and k == len(origins) - 1 else ""}"><figcaption>'
                     f'<span class="fig-title">기준일 {label}</span><span class="fig-note">{note}</span></figcaption>'
                     f'<div class="chart" data-chart="case_{k}"></div></figure>')
        e = ((g.q50 - g.actual) / g.actual * 100).reindex(g.index)
        err_rows.append(vals(e, 2))
        err_labels.append(f"{o:%m-%d} 기준")
    lim = max(1.0, max(abs(v) for r in err_rows for v in r if v is not None))
    charts["case_err"] = {"type": "heat", "labels": err_labels, "xlabels": [f"D+{h}" for h in range(1, hmax + 1)], "z": err_rows,
                          "lo": 0, "hi": float(lim), "dec": 1, "unit": "%", "row": "", "col": "예측 기간: "}
    # 11월 전체(매일 기준일)의 성적: 평가에 쓰지 않은 구간
    hold = sel[sel.holdout & sel.actual.notna() & (sel.origin >= origins[0] - pd.Timedelta(days=3))]
    hnv = nv[nv.holdout & nv.actual.notna() & (nv.origin >= origins[0] - pd.Timedelta(days=3))]
    h_mase = float((hold.q50 - hold.actual).abs().mean() / (hnv.q50 - hnv.actual).abs().mean())
    h_picp = float(((hold.actual >= hold.q05) & (hold.actual <= hold.q95)).mean())
    tot_n = sum(x[0] for x in stats_all)
    w_mape = sum(x[0] * x[1] for x in stats_all) / tot_n
    w_nmape = sum(x[0] * x[2] for x in stats_all) / tot_n
    tot90 = sum(x[3] for x in stats_all)
    name = top.model + ("" if top.family == "ensemble" else f" (입력 {int(top.lookback)}일, {top.feature_set})")
    better = "작았습니다" if w_mape < w_nmape else "컸습니다"
    hero = (
        f'<section class="tile light hero" id="top"><div class="inner"><h1>{target} 실사례 검증</h1>'
        f'<p class="lead">3번 메뉴에서 고른 1위 모델({name})로 {span} 매주 월요일에 D+1~D+{hmax}을 예측하고, 실제 지수와 나란히 놓았습니다.</p>'
        f'<div class="stats">{stat(f"{len(origins)}번", f"기준일 ({span}의 월요일)")}'
        f'{stat(f"{w_mape:.2f}%", f"월요일 기준 예측의 평균 오차 (확인된 {tot_n}건)")}'
        f'{stat(f"{w_nmape:.2f}%", "같은 날 랜덤워크의 평균 오차")}'
        f'{stat(f"{tot90}/{tot_n}", "실제값이 90% 구간 안에 든 횟수")}</div>'
        '<ul class="findings">'
        f'<li>모델은 {a.get("test_last_target", a["test_last"])}까지의 성적으로 골랐습니다. {span} 자료는 모델을 고르는 데 쓰지 않았으므로, 이 화면은 처음 보는 기간에 대한 예측입니다.</li>'
        f'<li>월요일 {len(origins)}번의 예측에서 확인된 {tot_n}건의 평균 오차는 {w_mape:.2f}%로, 랜덤워크({w_nmape:.2f}%)보다 {better}. '
        f'{span}의 모든 거래일을 기준일로 넓혀 보면 MASE는 {h_mase:.3f}, 90% 구간 적중률은 {h_picp * 100:.1f}%입니다(확인된 {len(hold)}건).</li>'
        f'<li>표본이 작습니다. 기준일 {len(origins)}번, 짧은 기간의 결과로 모델의 좋고 나쁨을 판단할 수는 없습니다. 예측이 실제 흐름에서 어떻게 보이는지 확인하는 용도입니다.</li>'
        '</ul></div></section>')
    t_all = (f'<section class="tile parchment" id="all"><div class="inner wide"><p class="eyebrow">한눈에 보기</p><h2>{span} 월요일마다 낸 예측</h2>'
             f'<p class="lead">세로 점선이 기준일입니다. 파란 선은 그날 낸 D+1~D+{hmax} 예측 중앙값, 옅은 띠는 90% 구간, 검은 선은 실제 {target}입니다.</p>'
             f'<div class="figs">{fig("case_all", "기준일별 예측과 실제", f"가로축은 날짜. 실제 지수는 {last_actual}까지 있고, 그 뒤 날짜는 평일 기준으로 표시했습니다(휴장일 미반영)", wide=True)}</div></div></section>')
    t_each = (f'<section class="tile light" id="each"><div class="inner wide"><p class="eyebrow">기준일별</p><h2>기준일 하나씩 보기</h2>'
              f'<p class="lead">기준일 앞 12거래일의 실제 지수와, 그날 낸 D+1~D+{hmax} 예측입니다. 띠는 80%와 90% 구간입니다.</p>'
              f'<div class="figs">{"".join(cards)}</div></div></section>')
    t_err = (f'<section class="tile parchment" id="errors"><div class="inner"><p class="eyebrow">오차</p><h2>예측 기간별 오차</h2>'
             '<p class="lead">예측 중앙값이 실제보다 얼마나 높았는지(+) 낮았는지(−)를 %로 적었습니다. 빈칸은 아직 실제값이 없는 날입니다.</p>'
             f'<div class="figs">{fig("case_err", "기준일 × 예측 기간별 오차", "파란 칸은 예측이 실제보다 높았던 경우, 회색 칸은 낮았던 경우. 색이 진할수록 오차가 큼", wide=True)}'
             + table(["기준일", "기준일 종가", "확인된 날", "평균 오차", "랜덤워크 평균 오차", "90% 구간 안", "가장 먼 확인 지점"], rows, {1, 2, 3, 4, 5})
             + '</div></div></section>')
    t_notes = section(
        "notes", "light", "읽는 법", "이 화면을 읽을 때", "예측을 어떻게 만들었고 무엇을 조심해야 하는지입니다.",
        '<ul class="findings">'
        f'<li><b>기준일 이후의 실제값은 넣지 않았습니다.</b> 월요일 종가까지의 자료로 D+1부터 D+{hmax}까지 한꺼번에 예측했습니다. D+2 이후를 예측할 때 D+1의 실제값을 쓰지 않습니다.</li>'
        + ('<li><b>앙상블의 가중치</b>는 기준일 시점에 정답이 이미 나온 예측의 성적만으로 정한 값입니다. 평가가 끝난 뒤에도 같은 규칙으로 날마다 고쳐 썼습니다.</li>' if top.family == "ensemble" else '')
        + '<li><b>평균 오차</b>는 |예측 중앙값 − 실제| ÷ 실제의 평균입니다. <b>랜덤워크</b>는 기준일 종가가 그대로 이어진다고 보는 예측입니다.</li>'
        f'<li>예측 중앙값은 대체로 기준일 종가 근처에 머뭅니다. 3번 메뉴에서 본 것처럼 방향을 맞히는 힘이 약하기 때문입니다. 이 모델에서 쓸 수 있는 정보는 "어느 범위 안에서 움직일 것인가"입니다.</li>'
        f'<li>실제 지수는 {last_actual}까지 있습니다. 그 뒤 날짜는 실제값을 그리지 못했고, 날짜 눈금은 평일만 센 것이라 실제 거래일과 하루 이틀 다를 수 있습니다.</li>'
        '</ul>')
    return {"dates": [], "charts": charts}, hero + t_all + t_each + t_err + t_notes


ORIGINS: dict[str, str] = {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", default=str(PAGE))
    args = parser.parse_args()
    from src.data.loader import load_config

    ORIGINS.update({k: v["origin"] for k, v in load_config()["data"]["features"].items()})
    data, body = build(args.mode)
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "KOSPI 예측 실험").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"저장: {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
