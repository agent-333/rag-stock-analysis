"""예측 구간(불확실성) 기법 페이지를 만듭니다. 조립은 backend/build_site.py 의 build_uncertainty 가 합니다.

읽는 자료: outputs_h25/uncertainty.json, uncertainty_metrics_{valid,test,stress}.csv, uncertainty_by_h_test.csv, uncertainty_selection.csv
          (uncertainty_lab.py 가 만든 것)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from eda_krx7 import fig, stat, vals  # noqa: E402
from h25_page import LEGAL, li, tile  # noqa: E402
from make_page import table  # noqa: E402

OUT = ROOT / "outputs_h25"
GROUP_ORDER = ["고정 폭", "변동성 조절", "모의 실험", "모델 기반", "온라인 보정"]
SUBNAV = '''  <span class="name">예측 구간 기법</span>
  <span class="links"><a class="plain" href="#methods">후보</a><a class="plain" href="#periods">세 시기</a><a class="plain" href="#shift">무엇이 달랐나</a>
    <a class="plain" href="#horizon">예측 기간별</a><a class="plain" href="#band">시간에 따른 폭</a><a class="plain" href="#apply">적용</a>
    <a class="plain" href="#limits">한계</a><a class="btn-primary" href="#choose">고른 기법</a></span>'''
FOOTER = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>대상: 기준일 종가 대비 D+1 ~ D+25의 KOSPI 누적 수익률. 80%·90% 구간을 기법마다 만들어 같은 조건으로 견주었습니다. 자료는 2026-12-11까지입니다.</li>
    <li>모든 기법은 예측 시점까지의 자료만 씁니다. h일 앞 예측의 정답은 h일 뒤에야 알 수 있으므로, 보정에는 정답이 이미 나온 과거 예측만 썼습니다.</li>
    <li>다시 실행: <code>python backend/kospi_forecast_agent/uncertainty_lab.py</code></li>
  </ul>
  {LEGAL}'''


def pp(v: float) -> str:
    """목표와의 차이(%p) 글자."""
    return f"{v:+.1f}%p".replace("-", "−")


def pct(v: float) -> str:
    return "–" if pd.isna(v) else f"{v * 100:.1f}%"


def build() -> tuple[dict, str]:
    u = json.loads((OUT / "uncertainty.json").read_text(encoding="utf-8"))
    m = {s: pd.read_csv(OUT / f"uncertainty_metrics_{s}.csv").set_index("key") for s in ("valid", "test", "stress")}
    by_h = pd.read_csv(OUT / "uncertainty_by_h_test.csv")
    scores = pd.read_csv(OUT / "uncertainty_selection.csv").set_index("key")
    test, valid, stress = m["test"], m["valid"], m["stress"]
    labels, H = u["labels"], int(u["horizon"])
    picked, pre, naive = u["picked"], u["picked_pre"], u["picked_valid_only"]
    st = u["stages"]
    # 대표로 적용할 기법: 고른 것 가운데 '설정을 나중에 고른 이점'이 없는 첫 번째.
    # 모델 기반 기법은 설정을 검증 구간에서 골랐고 급변기에는 그 설정을 거꾸로 적용했으므로, 점수가 비슷하면 그런 이점이 없는 쪽을 씁니다.
    best = next((k for k in picked if not bool(scores.tuned[k])), picked[0])
    keys = sorted(test.index, key=lambda k: (GROUP_ORDER.index(test.loc[k, "group"]), scores.worst3.get(k, 9)))
    charts: dict[str, dict] = {}

    # ---- 세 시기의 적중률과 점수
    def cov_row(k: str) -> list:
        return [None if k not in t.index else round(float((t.loc[k, "PICP90"] - 0.9) * 100), 1) for t in (valid, stress, test)]

    charts["u_cov"] = {"type": "heat", "negRed": True, "labels": [labels[k] for k in keys], "xlabels": ["검증 (조용한 시기)", "급변기 (2020년)", "평가 (크게 출렁인 시기)"],
                       "z": [cov_row(k) for k in keys], "lo": 0.0, "hi": 30.0, "dec": 1, "unit": "%p", "row": "기법: ", "col": "", "lw": 250}
    charts["u_score"] = {"type": "heat", "labels": [labels[k] for k in keys], "xlabels": ["검증", "급변기 (2020년)", "평가"],
                         "z": [[None if pd.isna(scores.loc[k, c]) else round(float((scores.loc[k, c] - 1) * 100), 0) for c in ("rel_valid", "rel_stress", "rel_test")] for k in keys],
                         "lo": 0.0, "hi": 40.0, "dec": 0, "unit": "%", "row": "기법: ", "col": "", "lw": 250}
    fixed = [k for k in keys if test.loc[k, "group"] in ("고정 폭", "모의 실험")]
    online = [k for k in keys if test.loc[k, "group"] == "온라인 보정"]
    fx_lo, fx_hi = test.loc[fixed, "PICP90"].min(), test.loc[fixed, "PICP90"].max()
    on_lo, on_hi = test.loc[online, "PICP90"].min(), test.loc[online, "PICP90"].max()
    plain = scores[~scores.tuned]                                  # 모델 기반이 아닌 기법 (설정을 검증 성적으로 고르지 않은 것)
    v_best = plain.rel_valid.idxmin()
    in_stress = "model_top" in stress.index                        # 모델 기반 기법도 급변기에서 시험했는가
    rel = lambda k, c, dec=0: f"{(scores.loc[k, c] - 1) * 100:+.{dec}f}%".replace("-", "−")  # noqa: E731
    top_note = ""
    if "model_top" in scores.index:
        worst_txt = "가장 나빴습니다. " if scores.rel_test.idxmax() == "model_top" else "하위권이었습니다. "
        top_note = (f"<strong>{labels['model_top']}</strong>는 25일 예측 실험의 검증 구간에서 1위였던 설정입니다. 검증 점수는 가장 좋았지만({rel('model_top', 'rel_valid')}), "
                    f"평가 구간에서는 {rel('model_top', 'rel_test')}로 {worst_txt}"
                    "검증 구간의 성적으로 설정을 고른 모델이라 검증 점수는 실제보다 좋게 나옵니다.")
    eda_note = ""
    if {"har", "har_eda", "har_aci", "har_eda_aci"} <= set(scores.index):
        eda_note = (f"deep EDA의 변동성 변수(공통 요인의 몫 등)를 변동성 회귀에 더한 효과는 뚜렷하지 않았습니다. 평가 구간 점수가 보정 없이는 {rel('har', 'rel_test')} → {rel('har_eda', 'rel_test')}, "
                    f"ACI를 덧씌우면 {rel('har_aci', 'rel_test', 1)} → {rel('har_eda_aci', 'rel_test', 1)}였습니다(1등 대비, 작을수록 좋음).")

    # ---- 무엇이 달랐나: 변동성
    charts["u_sigma"] = {"type": "line", "dates": u["sigma_all_dates"], "dec": 1, "unit": "%", "h": 300,
                         "series": [{"name": "최근 하루 변동성 (EWMA)", "role": "accent", "v": u["sigma_all"]}]}
    ratio = st["test"]["sigma_mean"] / st["valid"]["sigma_mean"]

    # ---- 예측 기간별 (평가)
    hs = [1, 3, 5, 10, 15, 20, 25]
    show = list(dict.fromkeys(picked + ["normal", "hist"] + [k for k in ("model_top", "ens") if k in test.index]))
    bh = by_h.pivot(index="key", columns="h", values="PICP90")
    charts["u_h"] = {"type": "heat", "negRed": True, "labels": [labels[k] for k in show], "xlabels": [f"D+{h}" for h in hs],
                     "z": [vals((bh.loc[k, hs] - 0.9) * 100, 1) for k in show], "lo": 0.0, "hi": 30.0, "dec": 1, "unit": "%p",
                     "row": "기법: ", "col": "예측 기간: ", "lw": 250}
    bw = by_h.pivot(index="key", columns="h", values="width90")
    charts["u_w"] = {"type": "heat", "labels": [labels[k] for k in show], "xlabels": [f"D+{h}" for h in hs],
                     "z": [vals(bw.loc[k, hs], 1) for k in show], "lo": 0.0, "hi": float(bw.loc[show, hs].to_numpy().max()), "dec": 1, "unit": "%",
                     "row": "기법: ", "col": "예측 기간: ", "lw": 250}

    # ---- 시간에 따른 구간 (D+25)
    ser = u["series"]
    charts["u_band"] = {"type": "line", "dates": u["dates"], "dec": 0, "unit": "%", "h": 380, "ref": 0, "series": [
        {"name": "정규 근사 구간", "role": "muted", "v": ser["normal"]["h25"]["hi"]},
        {"name": "정규 근사 구간 (아래)", "role": "muted", "v": ser["normal"]["h25"]["lo"], "hide": True},
        {"name": f"{labels[best]} 구간", "role": "accent", "v": ser[best]["h25"]["hi"]},
        {"name": f"{labels[best]} 구간 (아래)", "role": "accent", "v": ser[best]["h25"]["lo"], "hide": True},
        {"name": "실제 25일 수익률", "role": "ink", "v": u["actual"]["h25"]}]}

    # ---- 실사례: 부채꼴
    close_dates, close = u["close_dates"], u["close"]
    last = pd.Timestamp(close_dates[-1])
    axis = close_dates + [f"{x:%Y-%m-%d}" for x in pd.bdate_range(last + pd.Timedelta(days=1), periods=H + 5)]
    pos = {x: i for i, x in enumerate(axis)}

    def fan_chart(key: str, only: int | None = None, with80: bool = False, height: int = 360) -> dict:
        fans = u["fans"][key] if only is None else [u["fans"][key][only]]
        i0 = max(0, pos[fans[0]["origin"]] - 12)
        i1 = min(len(axis) - 1, pos[fans[-1]["origin"]] + H)
        dates = axis[i0: i1 + 1]
        actual = [close[i] if i < len(close) else None for i in range(i0, i1 + 1)]
        out = []
        for f in fans:
            one = {"name": f["origin"][5:], "base": f["base"], "q50": f["q50"], "lo90": f["q05"], "hi90": f["q95"], "origin": pos[f["origin"]] - i0}
            if with80:
                one["lo80"], one["hi80"] = f["q10"], f["q90"]
            out.append(one)
        return {"type": "case", "dates": dates, "actual": actual, "fans": out, "target": "KOSPI", "dec": 0, "h": height}

    charts["u_fan_best"] = fan_chart(best)
    charts["u_fan_normal"] = fan_chart("normal")
    cards = ""
    origins = [f["origin"] for f in u["fans"][best]]
    for i, o in enumerate(origins):
        charts[f"u_fan_{i}"] = fan_chart(best, i, True, 300)
        f_b, f_n = u["fans"][best][i], u["fans"]["normal"][i]
        j0 = pos[o]
        seen = [(h, close[j0 + h]) for h in range(1, H + 1) if j0 + h < len(close)]
        if seen:
            in_b = sum(f_b["q05"][h - 1] <= c <= f_b["q95"][h - 1] for h, c in seen)
            in_n = sum(f_n["q05"][h - 1] <= c <= f_n["q95"][h - 1] for h, c in seen)
            note = f"확인된 {len(seen)}거래일 가운데 90% 구간 안: 이 기법 {in_b}일, 정규 근사 {in_n}일"
        else:
            note = "아직 비교할 실제값이 없습니다"
        cards += (f'<figure class="fig"><figcaption><span class="fig-title">기준일 {int(o[5:7])}월 {int(o[8:])}일</span>'
                  f'<span class="fig-note">{note}</span></figcaption><div class="chart" data-chart="u_fan_{i}"></div></figure>')

    # ---- 표
    how = lambda k: re.sub(r"입력 tuned_\w+", "입력 2차 최적화 조합", str(test.loc[k, "how"])).replace("변동성로 회귀", "변동성으로 회귀")  # noqa: E731
    method_rows = [[test.loc[k, "group"], labels[k], how(k)] for k in keys]
    full_rows = [[labels[k], test.loc[k, "group"], pct(valid.PICP90.get(k, np.nan)), pct(stress.PICP90.get(k, np.nan)), pct(test.loc[k, "PICP80"]),
                  f"<strong>{pct(test.loc[k, 'PICP90'])}</strong>", f"{test.loc[k, 'width90']:.1f}%", f"{(scores.rel_test.get(k, np.nan) - 1) * 100:+.0f}%".replace("-", "−"),
                  "고름" if k in picked else ""] for k in keys]
    pick_rows = [[labels[k], how(k), pct(valid.PICP90.get(k, np.nan)), pct(stress.PICP90.get(k, np.nan)), pct(test.loc[k, "PICP90"]),
                  pct(test.loc[k, "PICP80"]), f"{test.loc[k, 'width90']:.1f}%"] for k in picked]
    cond_rows = [[labels[k], pct(test.loc[k, "cov_low"]), pct(test.loc[k, "cov_mid"]), pct(test.loc[k, "cov_high"]), pp(test.loc[k, "cov_gap"] * 100).replace("+", ""),
                  f"{pct(test.loc[k, 'roll_min'])} ~ {pct(test.loc[k, 'roll_max'])}"] for k in show]
    names = lambda ks: ", ".join(labels[k] for k in ks)  # noqa: E731
    n_methods = len(keys)
    b = test.loc[best]
    cov_best = (test.PICP90 - 0.9).abs().idxmin()                   # 평가 구간에서 90% 적중률이 목표에 가장 가까웠던 기법

    hero = ('<section class="tile light hero" id="top"><div class="inner"><h1>예측 구간을 어떻게 정할까</h1>'
            f'<p class="lead">25거래일 앞까지의 KOSPI에 대해 구간을 만드는 기법 {n_methods}가지를 같은 조건으로 견주고, 쓸 만한 것을 골라 실제 예측에 적용했습니다.</p>'
            '<p class="cta"><a class="btn-primary" href="#choose">고른 기법 보기</a><a class="btn-secondary" href="../forecast25.html">25일 예측 모델 시험</a></p>'
            f'<div class="stats">{stat(f"{n_methods}가지", "견준 기법 (고정 폭, 변동성 조절, 모의 실험, 모델 기반, 온라인 보정)")}'
            f'{stat(f"{ratio:.1f}배", "평가 구간의 하루 변동성 (검증 구간 대비)")}'
            f'{stat(f"{fx_lo * 100:.0f}~{fx_hi * 100:.0f}%", "폭이 고정된 기법의 90% 구간 적중률 (평가)")}'
            f'{stat(pct(b.PICP90), f"고른 기법의 90% 구간 적중률 (평가): {labels[best]}")}</div></div></section>')
    t_methods = tile("methods", "parchment", "후보", "구간을 만드는 다섯 갈래",
                     "중앙값은 대부분 ‘오늘 종가 그대로’로 두고, 폭을 어떻게 정하느냐만 달리했습니다.",
                     '<ul class="findings">' + li([
                         "<strong>고정 폭</strong>: 과거의 오차 분포에서 폭을 읽습니다. 시장이 조용하든 요란하든 같은 폭입니다.",
                         "<strong>변동성 조절</strong>: 최근 변동성이 크면 구간을 넓히고 작으면 좁힙니다. 변동성을 재는 방법(EWMA, GARCH, 회귀)에 따라 나뉩니다.",
                         "<strong>모의 실험</strong>: 과거 수익률을 이어 붙여 앞으로의 경로를 여러 개 만들고 그 분포를 읽습니다.",
                         "<strong>모델 기반</strong>: 25일 예측 실험의 모델이 낸 분위수를 그대로 쓰거나 결합합니다.",
                         "<strong>온라인 보정(ACI)</strong>: 위의 구간에 덧씌우는 장치입니다. 지난 예측이 구간을 벗어나면 다음 구간을 넓히고, 들어오면 좁힙니다. 장세가 바뀌어도 긴 기간의 적중률이 목표에 수렴한다는 이론적 보장이 있습니다.",
                         "25일 예측 실험에서 중앙값 예측이 랜덤워크를 뚜렷이 이기지 못했기 때문에, 여기서는 중앙값이 아니라 폭에 집중했습니다. 모델 기반 기법만 모델의 중앙값을 씁니다.",
                     ]) + '</ul><div class="figs">' + table(["묶음", "기법", "만드는 법"], method_rows) + "</div>", wide=True)
    t_periods = tile("periods", "light", "세 시기", "조용한 시기, 급변기, 크게 출렁인 시기",
                     "같은 기법을 성격이 다른 세 시기에서 채점했습니다. 색은 90% 구간의 적중률이 목표(90%)에서 얼마나 벗어났는지입니다.",
                     '<ul class="findings">' + li([
                         f"<strong>검증 구간</strong>({st['valid']['first']} ~ {st['valid']['last']})은 하루 변동성 평균 {st['valid']['sigma_mean']:.2f}%의 조용한 시기였습니다. 여기서는 기법 사이의 차이가 작았고, 모델 기반이 아닌 기법 가운데 구간 점수가 가장 좋은 것은 {labels[v_best]}였습니다.",
                         f"<strong>평가 구간</strong>({st['test']['first']} ~ {st['test']['last']})은 변동성이 {st['test']['sigma_mean']:.2f}%로 {ratio:.1f}배였습니다. "
                         f"폭이 고정된 기법은 90% 구간 적중률이 {fx_lo * 100:.0f}~{fx_hi * 100:.0f}%로 떨어졌고, 온라인 보정을 덧씌운 기법은 {on_lo * 100:.0f}~{on_hi * 100:.0f}%였습니다.",
                         f"<strong>급변기</strong>({u['stress_window'][0][:4]}년, 코로나 급락과 반등)에서는 어떤 기법도 90%를 채우지 못했습니다. 갑작스러운 충격은 25일 뒤에야 정답으로 확인되기 때문에, 보정이 따라가는 데 시간이 걸립니다.",
                         "두 번째 그림은 구간 점수(Winkler: 구간이 넓을수록, 빗나갈수록 벌점)를 그 시기의 1등과 견준 것입니다. 0%가 1등이고, 숫자가 클수록 1등보다 나쁩니다. "
                         "1등은 모델 기반이 아닌 기법 가운데서 잡았습니다. 모델 기반 기법은 설정을 검증 성적으로 골랐기 때문에 검증 칸이 0%보다 낮을 수 있습니다.",
                         top_note, eda_note,
                     ]) + '</ul><div class="figs">'
                     + fig("u_cov", "90% 구간 적중률 − 목표 (세 시기)", "빨간색 = 구간이 너무 좁아 목표에 못 미침, 파란색 = 목표보다 많이 들어옴(구간이 넓음). 단위 %p", wide=True)
                     + fig("u_score", "구간 점수: 그 시기 1등보다 얼마나 나쁜가", "0% = 그 시기의 1등(모델 기반 제외). 진할수록 나쁨", wide=True)
                     + table(["기법", "묶음", "검증 90%", "급변기 90%", "평가 80%", "평가 90%", "평가 구간 폭(90%)", "평가 점수 (1등 대비)", ""], full_rows, {2, 3, 4, 5, 6, 7})
                     + "</div>", wide=True)
    t_shift = tile("shift", "dark", "무엇이 달랐나", f"평가 구간의 변동성은 검증 구간의 {ratio:.1f}배였습니다",
                   "과거의 폭을 그대로 쓰는 기법은, 시장이 과거보다 크게 움직이기 시작하면 구간이 좁아집니다.",
                   '<ul class="findings">' + li([
                       f"하루 평균 움직임(절댓값)은 검증 구간 {st['valid']['abs_ret_mean']:.2f}%, 평가 구간 {st['test']['abs_ret_mean']:.2f}%입니다.",
                       "조용한 시기에는 단순한 기법이 가장 좋아 보입니다. 구간이 좁으면서도 잘 맞기 때문입니다. 그 좁은 구간이 장세가 바뀐 뒤에는 약점이 됩니다.",
                       "변동성에 맞춰 폭을 조절하는 기법도 25일처럼 먼 예측에서는 부족했습니다. 오늘의 변동성이 25일 동안 유지되지 않기 때문입니다.",
                   ]) + '</ul><div class="figs">' + fig("u_sigma", "최근 하루 변동성 (검증 구간 ~ 2026-12-11)", "EWMA(λ=0.94)로 본 하루 수익률의 표준편차", wide=True) + "</div>", wide=True)
    t_choose = tile("choose", "light", "선택", "어떤 기법을 고를 것인가",
                    "언제의 성적을 보고 고르느냐에 따라 답이 달라졌습니다.",
                    '<div class="figs">' + table(["고르는 방법", "뽑힌 기법", "뜻"], [
                        ["검증 구간의 점수만", names(naive), "조용한 시기에 가장 좋았던 기법. 평가 전에 고를 수 있었던 값"],
                        ["검증 + 급변기(2020년) 중 더 나쁜 쪽", names(pre), "과거의 급변기까지 감안. 이것도 평가 전에 고를 수 있었던 값"],
                        ["<strong>검증 + 급변기 + 평가 중 가장 나쁜 쪽</strong>", f"<strong>{names(picked)}</strong>", "세 시기를 모두 겪은 뒤 돌아본, 어느 시기에도 크게 무너지지 않은 기법"],
                    ]) + '</div><ul class="findings">' + li([
                        "<strong>이 페이지는 세 번째 줄의 기법을 골라 적용했습니다.</strong> 다만 이 선택에는 평가 구간의 결과가 들어 있습니다. ‘미리 골랐더니 맞았다’가 아니라 ‘지나고 보니 이것이 가장 덜 무너졌다’는 뜻입니다.",
                        "급변기 시험과 세 번째 기준은 평가 구간의 결과를 본 뒤에 추가했습니다. 처음 계획은 검증 구간만으로 고르는 것이었고, 그 방법이 고른 기법은 평가 구간에서 무너졌습니다.",
                        "이 경험이 주는 실무적 결론은 이렇습니다. 조용한 시기의 성적 차이는 작고 급변기의 차이는 큽니다. 조용할 때 구간이 조금 넓어지는 비용을 치르더라도, 장세가 바뀌면 스스로 넓어지는 장치(온라인 보정)를 달아 두는 편이 안전합니다.",
                        f"고른 기법의 순서는 세 시기 가운데 가장 나빴던 점수가 작은 순서입니다(1등 대비 {', '.join(f'{labels[k]} {rel(k, 'worst3')}' for k in picked)}).",
                        (f"<strong>아래 그림에 대표로 적용한 것은 {labels[best]}입니다.</strong> 맨 앞의 {labels[picked[0]]}와 점수 차이가 거의 없고, {labels[picked[0]]}는 모델 기반이라 "
                         "설정을 검증 구간에서 골랐고 급변기에는 그 설정을 거꾸로 적용한 이점이 있습니다. 그런 이점이 없고 모델 학습도 필요 없는 쪽을 대표로 삼았습니다."
                         if best != picked[0] else ""),
                        f"{labels[best]}의 평가 구간 적중률은 90% 구간 {pct(b.PICP90)}, 80% 구간 {pct(b.PICP80)}입니다. 목표보다 낮습니다. 적중률을 목표에 가장 가깝게 맞춘 것은 "
                        f"{labels[cov_best]}({pct(test.loc[cov_best, 'PICP90'])})였지만 구간 폭이 {test.loc[cov_best, 'width90']:.0f}%로 {labels[best]}({b.width90:.0f}%)보다 넓어 점수는 뒤졌습니다.",
                    ]) + '</ul><div class="figs">'
                    + table(["고른 기법", "만드는 법", "검증 90%", "급변기 90%", "평가 90%", "평가 80%", "평가 구간 폭(90%)"], pick_rows, {2, 3, 4, 5, 6}) + "</div>", wide=True)
    t_h = tile("horizon", "parchment", "예측 기간별", "먼 날일수록 구간을 맞히기 어렵습니다",
               "평가 구간에서 예측 기간별로 90% 구간의 적중률과 폭을 봤습니다.",
               '<ul class="findings">' + li([
                   "가까운 날(D+1~5)은 대부분의 기법이 목표에 가깝고, 먼 날(D+16~25)로 갈수록 폭이 고정된 기법의 적중률이 크게 떨어집니다.",
                   "온라인 보정은 먼 날일수록 느립니다. D+25 예측이 맞았는지는 25일 뒤에야 알 수 있어서, 그동안은 예전 폭으로 예측합니다.",
                   "폭은 기준일 종가 대비 %입니다. 예를 들어 40%는 대략 ‘−20% ~ +20%’ 범위라는 뜻입니다.",
               ]) + '</ul><div class="figs">'
               + fig("u_h", "90% 구간 적중률 − 목표 (예측 기간별, 평가)", "빨간색 = 목표에 못 미침. 단위 %p", wide=True)
               + fig("u_w", "90% 구간의 폭 (예측 기간별, 평가)", "기준일 종가 대비 %. 진할수록 넓음", wide=True) + "</div>", wide=True)
    t_band = tile("band", "light", "시간에 따른 폭", "구간이 시장을 따라 움직이는가",
                  "D+25 예측의 90% 구간과, 25일 뒤에 실제로 나온 수익률을 평가 구간 전체에 걸쳐 겹쳐 그렸습니다.",
                  '<ul class="findings">' + li([
                      "검은 선(실제 수익률)이 구간 밖으로 나간 날이 ‘빗나간 예측’입니다.",
                      "회색(정규 근사)은 폭이 천천히 변해서, 시장이 크게 움직이기 시작한 뒤에도 한동안 좁은 채로 남습니다.",
                      f"파란색({labels[best]})은 빗나간 예측이 확인될 때마다 넓어집니다. 그래도 넓어지는 데는 25일의 시차가 있어, 처음 충격은 피하지 못합니다.",
                  ]) + '</ul><div class="figs">' + fig("u_band", "D+25 예측의 90% 구간과 실제 25일 수익률", "가로축은 예측한 날. 세로축은 기준일 종가 대비 로그 수익률(%)", wide=True)
                  + table(["기법", "변동성 낮은 날", "중간", "높은 날", "최고 − 최저", "60일 이동 적중률의 범위"], cond_rows, {1, 2, 3, 4, 5}) + "</div>"
                  '<ul class="findings">' + li([
                      "표는 예측한 날의 변동성을 셋으로 나눠 90% 구간 적중률을 따로 본 것입니다. 세 칸이 비슷할수록 ‘어떤 장세에서도 고르게 맞는’ 구간입니다.",
                  ]) + "</ul>", wide=True)
    t_apply = tile("apply", "parchment", "적용", "최근 예측에 적용해 보면",
                   f"평가에도 쓰지 않은 11월 이후의 매주 월요일에, {labels[best]}로 D+1 ~ D+{H} 구간을 만들었습니다.",
                   '<ul class="findings">' + li([
                       "세로 점선이 기준일, 옅은 띠가 90% 구간, 검은 선이 실제 KOSPI입니다. 위는 고른 기법, 아래는 견주기 위한 정규 근사입니다.",
                       "실제 지수는 2026-12-11까지 있습니다. 그 뒤 날짜는 예측만 표시했고, 날짜 눈금은 평일 기준입니다.",
                       "기준일이 여섯 번뿐입니다. 기법의 좋고 나쁨은 위의 250거래일 평가로 판단하고, 이 그림은 실제로 어떻게 보이는지 확인하는 용도입니다.",
                   ]) + '</ul><div class="figs">'
                   + fig("u_fan_best", f"{labels[best]}: 기준일별 90% 구간", "기준일마다 D+1 ~ D+25", wide=True)
                   + fig("u_fan_normal", "정규 근사: 기준일별 90% 구간", "같은 기준일, 같은 눈금", wide=True) + cards + "</div>", wide=True)
    t_limits = tile("limits", "light", "한계", "읽을 때 주의할 점", "이 비교가 말해 주는 것과 말해 주지 않는 것입니다.",
                    '<ul class="findings">' + li([
                        "<strong>고른 기법은 평가 구간의 결과를 본 뒤에 정한 것입니다.</strong> 다음 시기에도 이 순서가 유지된다는 보장은 없습니다.",
                        "25일 예측은 이웃한 날끼리 정답 구간이 24일 겹칩니다. 250거래일이라도 서로 다른 정보는 10번 남짓입니다. 적중률 몇 %p의 차이는 우연과 구별하기 어렵습니다.",
                        ("급변기는 2020년 한 번만 시험했습니다. 모델 기반 기법은 2024~25년 검증 구간에서 고른 설정을 2020년에 거꾸로 적용한 것입니다. "
                         "그때는 알 수 없었던 설정이므로 모델 기반 기법의 급변기 성적은 실제보다 좋게 나왔을 수 있습니다."
                         if in_stress else "급변기는 2020년 한 번만 시험했습니다. 모델 기반 기법은 그 시기의 모델 예측이 없어 급변기 칸이 비어 있고, 고르는 대상에서 뺐습니다."),
                        "구간이 넓으면 적중률은 올라가지만 쓸모는 줄어듭니다. 평가 구간에서 고른 기법의 D+25 구간 폭은 기준일 종가의 수십 %에 이릅니다. ‘맞는 구간’과 ‘쓸 만한 구간’은 다릅니다.",
                        "중앙값을 ‘오늘 종가 그대로’로 두었기 때문에 구간은 방향에 대해 아무 말도 하지 않습니다.",
                        "온라인 보정의 속도, 과거 자료를 보는 길이 같은 설정값은 한 가지씩만 썼습니다(보정 속도 0.02, 최근 250개 오차). 설정에 따라 결과가 달라질 수 있습니다.",
                    ]) + "</ul>")
    return {"dates": [], "charts": charts}, hero + t_methods + t_periods + t_shift + t_choose + t_h + t_band + t_apply + t_limits
