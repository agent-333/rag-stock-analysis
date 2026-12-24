"""25거래일 예측 실험의 결과 페이지(3개 메뉴)를 만듭니다. 페이지 조립은 backend/build_site.py 의 build_h25 가 합니다.

메뉴: 1 입력 변수 선별 · 2 모델 시험(검증에서 고르고 평가에서 채점) · 3 여러 구간으로 다시 고르기 · 4 실사례 · 5 MAPE 평가(기준선: 이동평균)
읽는 자료: configs/h25_feature_sets.json, outputs_h25/feature_selection.csv, outputs_h25/selected.json,
          outputs_h25_valid/full, outputs_h25_test/full (h25_config.py, h25_run.py 가 만든 것),
          outputs_h25/cv_selected.json, outputs_h25/cv_tune.json, outputs_h25_cv/full, outputs_h25_testcv/full (h25_cv.py 가 만든 것),
          outputs_h25_mape (h25_mape.py 가 만든 것)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from eda_krx7 import fig, stat, vals  # noqa: E402
from h25_config import HORIZON, SET_LABELS  # noqa: E402
from make_page import build_case, table  # noqa: E402
from src.data.loader import load_config  # noqa: E402

OUT = ROOT / "outputs_h25"
VALID, TEST = ROOT / "outputs_h25_valid" / "full", ROOT / "outputs_h25_test" / "full"
CVDIR, TESTCV = ROOT / "outputs_h25_cv" / "full", ROOT / "outputs_h25_testcv" / "full"
MAPE_DIR = ROOT / "outputs_h25_mape"
KEYS = ["family", "lookback", "feature_set"]
FAMILY = {"naive": "기준선 (랜덤워크)", "naive_aci": "기준선 + ACI", "var": "VAR", "ridge": "Ridge", "lgbm": "LightGBM", "lgbm_reg": "LightGBM 규제 강화",
          "vol": "EWMA 변동성 구간", "garch": "GARCH(1,1) 구간", "deep": "iTransformer", "gnn": "그래프 신경망", "chronos3": "Chronos-3",
          "timesfm": "TimesFM", "ensemble": "앙상블", "ma": "이동평균"}
KIND = {"var": "통계 시계열", "ridge": "선형 회귀", "lgbm": "트리 기반", "lgbm_reg": "트리 기반", "vol": "변동성 구간", "garch": "변동성 구간",
        "deep": "딥러닝", "gnn": "그래프 신경망", "chronos3": "사전학습", "timesfm": "사전학습", "ensemble": "결합"}
SHORT_SET = {"target_only": "변수 없음", "base_11": "기존 11개", "eda_ret": "EDA 수익률", "eda_vol": "EDA 변동성", "eda_core": "EDA 핵심",
             "stable": "안정성 선별", "base_plus_core": "기존 + EDA 핵심"}
SUBNAV_SELECT = '''  <span class="name">1 · 입력 변수 선별</span>
  <span class="links"><a class="plain" href="#pool">후보</a><a class="plain" href="#stability">안정성</a><a class="btn-primary" href="#sets">조합 7종</a></span>'''
SUBNAV_MODEL = '''  <span class="name">2 · 모델 시험</span>
  <span class="links"><a class="plain" href="#design">방법</a><a class="plain" href="#valid">검증</a><a class="plain" href="#tune">2차 최적화</a><a class="plain" href="#inputs">입력 조합</a>
    <a class="plain" href="#horizon">예측 기간별</a><a class="plain" href="#interval">구간</a><a class="plain" href="#drivers">변수 영향력</a>
    <a class="plain" href="#limits">한계</a><a class="btn-primary" href="#test">평가 결과</a></span>'''
SUBNAV_CV = '''  <span class="name">3 · 여러 구간으로 다시 고르기</span>
  <span class="links"><a class="plain" href="#cv-design">방법</a><a class="plain" href="#cv-folds">구간별 성적</a><a class="plain" href="#cv-tune">2차 최적화</a>
    <a class="plain" href="#cv-compare">고르는 방법 비교</a><a class="plain" href="#cv-limits">한계</a><a class="btn-primary" href="#cv-test">평가 결과</a></span>'''
SUBNAV_MAPE = '''  <span class="name">5 · MAPE 평가</span>
  <span class="links"><a class="plain" href="#mp-design">방법</a><a class="plain" href="#mp-select">다시 고르기</a><a class="plain" href="#mp-compare">기준 비교</a>
    <a class="plain" href="#mp-horizon">예측 기간별</a><a class="plain" href="#mp-folds">다른 시기</a><a class="plain" href="#mp-all">전체 설정</a><a class="plain" href="#mp-limits">한계</a><a class="btn-primary" href="#mp-test">평가 결과</a></span>'''
LEGAL = '<p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'


def li(items: list[str]) -> str:
    return "".join(f"<li>{x}</li>" for x in items if x)


def tile(anchor: str, tone: str, eyebrow: str, title: str, lead: str, inner: str, wide: bool = False) -> str:
    return (f'<section class="tile {tone}" id="{anchor}"><div class="inner{" wide" if wide else ""}"><p class="eyebrow">{eyebrow}</p>'
            f'<h2>{title}</h2><p class="lead">{lead}</p>{inner}</div></section>')


def gain(v: float) -> str:
    """기준선 대비 개선율 글자 (+는 기준선보다 좋음)."""
    return f"{v:+.1f}%".replace("-", "−")


NOT_MODEL = ["naive", "naive_aci", "ensemble"]


def set_name(k: str) -> str:
    return "2차 최적화 조합" if str(k).startswith("tuned_") else SHORT_SET.get(k, k)


def conf(r) -> str:
    if r.family in ("naive", "naive_aci", "vol", "garch"):
        return "입력 변수 없음"
    if r.family == "ensemble":
        return "고른 설정들을 결합"
    return f"{set_name(r.feature_set)} · 입력 {int(r.lookback)}일"


def load() -> dict:
    cfg = load_config(ROOT / "configs" / "experiment_h25_test.yaml")
    labels = {k: s["label"] for k, s in cfg["data"]["features"].items()}
    sets = json.loads((ROOT / "configs" / "h25_feature_sets.json").read_text(encoding="utf-8"))
    sel = pd.DataFrame(json.loads((OUT / "selected.json").read_text(encoding="utf-8"))["experiments"]).rename(columns={"model": "family"})
    d = {"cfg": cfg, "labels": labels, "sets": sets, "sel": sel, "stats": pd.read_csv(OUT / "feature_selection.csv"),
         "vboard": pd.read_csv(VALID / "leaderboard.csv"), "tboard": pd.read_csv(TEST / "leaderboard.csv"),
         "tby": pd.read_csv(TEST / "leaderboard_by_horizon.csv"), "vrun": json.loads((VALID / "run.json").read_text(encoding="utf-8")),
         "trun": json.loads((TEST / "run.json").read_text(encoding="utf-8"))}
    for b in ("vboard", "tboard"):
        naive = d[b][d[b].family == "naive"].iloc[0]
        d[b]["gain"] = (1 - d[b].Pinball / naive.Pinball) * 100          # 기준선 대비 Pinball 개선율(%)
    xai = TEST / "xai_importance.csv"
    d["xai"] = pd.read_csv(xai) if xai.exists() and xai.stat().st_size > 5 else pd.DataFrame()
    tune = OUT / "tune.json"
    d["tune"] = json.loads(tune.read_text(encoding="utf-8")) if tune.exists() else None
    d["cv"] = load_cv(d)
    d["mape"] = load_mape()
    return d


def load_cv(d: dict) -> dict | None:
    """여러 검증 구간 실험(h25_cv.py)의 결과. 아직 실행하지 않았으면 None."""
    if not ((OUT / "cv_selected.json").exists() and (TESTCV / "leaderboard.csv").exists()):
        return None
    from src.graph import nodes

    tb2 = pd.read_csv(TESTCV / "leaderboard.csv")
    tb2["gain"] = (1 - tb2.Pinball / tb2[tb2.family == "naive"].Pinball.iloc[0]) * 100
    c = nodes.context(str(ROOT / "configs" / "experiment_h25_testcv.yaml"), "full")
    plan, r, close, dates = c["plan"], c["mat"].to_numpy()[:, 0], c["close"], c["mat"].index
    a, b = int(plan.test_origins[0]), int(plan.test_origins[-1])
    test_fold = {"first": f"{dates[a]:%Y-%m-%d}", "last": f"{dates[b]:%Y-%m-%d}", "n": int(len(plan.test_origins)),
                 "daily_move": float(np.abs(r[a + 1: b + HORIZON + 1]).mean() * 100), "index_change": float((close[b + HORIZON] / close[a] - 1) * 100)}
    tune = OUT / "cv_tune.json"
    return {"sel": json.loads((OUT / "cv_selected.json").read_text(encoding="utf-8")), "board": pd.read_csv(CVDIR / "cv_board.csv"),
            "folds": json.loads((CVDIR / "folds.json").read_text(encoding="utf-8")), "tboard": tb2, "test_fold": test_fold,
            "scores": pd.read_csv(CVDIR / "fold_scores.csv"),
            "tune": json.loads(tune.read_text(encoding="utf-8")) if tune.exists() else None}


# ---------------------------------------------------------------- 1 입력 변수 선별
def build_select(d: dict) -> tuple[dict, str]:
    stats, sets, labels = d["stats"], d["sets"], d["labels"]
    s = sets["sets"]
    n_eda, n_base = int((stats.group == "deep EDA").sum()), int((stats.group == "기존").sum())
    first, last, n_rows = sets["selection_rows"]
    core = [f for f in s["eda_core"][1:]]
    stable = [f for f in s["stable"][1:]]
    rows_f = list(dict.fromkeys(core + stable + [f for f in s["base_11"][1:]]))
    st = stats.set_index("feature")
    cols = [("cum25_a", "25일 수익률 · 앞 절반"), ("cum25_b", "25일 수익률 · 뒤 절반"), ("size25_a", "25일 움직임 크기 · 앞 절반"), ("size25_b", "25일 움직임 크기 · 뒤 절반")]
    charts = {"h25_stab": {"type": "heat", "negRed": True, "labels": [labels[f] for f in rows_f], "xlabels": [c[1] for c in cols],
                           "z": [vals(st.loc[f, [c[0] for c in cols]], 2) for f in rows_f], "lo": 0.0, "hi": 0.5, "dec": 2,
                           "row": "변수: ", "col": "", "lw": 230}}
    flip_ret = int((np.sign(stats.cum25_a) != np.sign(stats.cum25_b)).sum())
    flip_vol = int((np.sign(stats.size25_a) != np.sign(stats.size25_b)).sum())
    set_rows = [[SET_LABELS[k], f"{len(v) - 1}개", ", ".join(labels[x] for x in v[1:]) or "지수 자신의 과거 수익률만 사용"] for k, v in s.items()]
    all_rows = [[r.label, r.group, f"{r.cum25:+.2f}", f"{r.cum25_a:+.2f} / {r.cum25_b:+.2f}", f"{r.cum25_p:.2f}", f"{r.size25:+.2f}",
                 f"{r.size25_a:+.2f} / {r.size25_b:+.2f}", f"{r.size25_p:.2f}",
                 " · ".join(x for x, ok in (("안정성 선별", r.in_stable), ("EDA 핵심", r.in_eda_core)) if ok) or "–"]
                for r in stats.sort_values("cum25_p").itertuples()]
    credit = stats[stats.label == "미국 신용 스프레드"].iloc[0]
    common = stats[stats.label == "공통 요인의 몫(60일)"].iloc[0]
    hero = ('<section class="tile light hero" id="top"><div class="inner"><h1>KOSPI 25거래일 예측</h1>'
            f'<p class="lead">deep EDA가 만든 변수로 입력 조합을 다시 고르고, 예측 기간을 10일에서 {HORIZON}일로 늘려 모델을 다시 시험했습니다.</p>'
            '<p class="cta"><a class="btn-primary" href="../experiment/kospi_forecast.html">모델 시험 결과</a>'
            '<a class="btn-secondary" href="../uncertainty.html">예측 구간 기법</a></p>'
            f'<div class="stats">{stat(f"{n_base + n_eda}개", f"입력 후보 (지수 자신을 뺀 기존 {n_base} + deep EDA {n_eda})")}'
            f'{stat(f"{len(s)}종", "만든 입력 조합")}{stat(f"{HORIZON}거래일", "예측 기간 (기존 10일)")}'
            f'{stat(f"{n_rows:,}일", f"변수 고르기에 쓴 자료 ({first[:7]} ~ {last[:7]})")}</div></div></section>')
    t_pool = tile("pool", "parchment", "후보", "어떤 변수를 후보로 두었나",
                  "기존 예측에 쓰던 11개에, deep EDA가 지수 구성·밸류체인·원자재·자금 이동에서 뽑아낸 27개를 더했습니다.",
                  '<ul class="findings">' + li([
                      "<strong>기존 11개</strong>는 국내 시장 자료 7종에서 하나씩 고른 변수와 미국 시장 변수 4개입니다. 대부분 하루 단위의 수익률·비율입니다.",
                      "<strong>deep EDA 27개</strong>는 20~60일에 걸친 느린 변수입니다. 업종끼리 닮은 정도, 공통 요인의 몫, 반도체 상대 강도, 신용 스프레드, 유가를 수요와 공급으로 나눈 값 등입니다.",
                      "deep EDA의 결론은 <strong>‘어디로 갈지’보다 ‘얼마나 크게 움직일지’가 더 예측된다</strong>는 것이었습니다. 수익률 방향에서 학습·검증·테스트 모두 유지된 변수는 미국 신용 스프레드 하나였고, 변동성에서는 공통 요인의 몫과 업종끼리 닮은 정도가 유지됐습니다.",
                      "deep EDA 변수는 그날 09:00 이전에 아는 값으로 만들어졌습니다. 예측은 그날 장 마감 뒤에 하므로, 같은 날짜의 값을 써도 미래 정보가 아닙니다.",
                  ]) + "</ul>")
    t_stab = tile("stability", "light", "안정성", "시기가 바뀌어도 관계가 유지되는가",
                  f"고르는 데 쓴 {n_rows:,}일을 앞뒤 절반으로 나눠, 앞으로 {HORIZON}일의 수익률·움직임 크기와의 순위 상관을 따로 구했습니다.",
                  '<ul class="findings">' + li([
                      f"후보 {len(stats)}개 가운데 앞 절반과 뒤 절반에서 <strong>방향이 뒤집힌 변수가 수익률 기준 {flip_ret}개, 움직임 크기 기준 {flip_vol}개</strong>입니다. 한 시기에 통했던 관계가 다음 시기에 반대로 나오는 일이 흔합니다.",
                      f"미국 신용 스프레드는 25일 수익률과의 상관이 앞 절반 {credit.cum25_a:+.2f}, 뒤 절반 {credit.cum25_b:+.2f}로 방향이 같았습니다. "
                      f"공통 요인의 몫은 움직임 크기와의 상관이 {common.size25_a:+.2f}, {common.size25_b:+.2f}였습니다.",
                      "p값은 목표를 통째로 밀어 만든 가짜 300개와 견준 것입니다. 25일 수익률은 이웃한 날끼리 24일이 겹쳐서, 보통의 검정으로는 상관이 실제보다 뚜렷해 보입니다.",
                      f"이 계산에는 검증 구간이 시작되기 전({last})까지의 자료만 썼습니다.",
                  ]) + '</ul><div class="figs">'
                  + fig("h25_stab", "변수별 순위 상관: 앞 절반과 뒤 절반", "파란색 양(+), 빨간색 음(−). 두 칸의 색이 같으면 방향이 유지된 것", wide=True)
                  + table(["변수", "출처", "25일 수익률 상관", "앞 / 뒤 절반", "p", "움직임 크기 상관", "앞 / 뒤 절반", "p", "들어간 조합"], all_rows, {2, 3, 4, 5, 6, 7})
                  + "</div>", wide=True)
    t_sets = tile("sets", "dark", "조합", "입력 조합 7종",
                  "변수 없이 지수만 넣는 것부터 17개를 넣는 것까지, 성격이 다른 조합을 만들어 모델마다 견주었습니다.",
                  '<ul class="findings">' + li([
                      "<strong>변수 없음</strong>은 ‘입력 변수가 정말 도움이 되는가’를 재는 기준입니다. 기존 실험에는 없던 조합입니다.",
                      "<strong>deep EDA 수익률·변동성·핵심</strong>은 deep EDA가 ‘유지된다’고 판정한 변수로 만들었습니다. <strong>안정성 선별</strong>은 위의 앞뒤 절반 검사를 통과한 변수를 전체 후보에서 다시 고른 것입니다.",
                      "조합은 검증 구간보다 앞선 자료로 한 번만 정했고, 검증과 평가에서 똑같이 썼습니다.",
                  ]) + '</ul><div class="figs">' + table(["조합", "변수 수", "들어간 변수"], set_rows, {1}) + "</div>")
    return {"dates": [], "charts": charts}, hero + t_pool + t_stab + t_sets


# ---------------------------------------------------------------- 2 모델 시험
def build_model(d: dict) -> tuple[dict, str]:
    vb, tb, tby, sel, labels = d["vboard"], d["tboard"], d["tby"], d["sel"], d["labels"]
    vrun, trun = d["vrun"], d["trun"]
    charts: dict[str, dict] = {}
    vreal = vb[~vb.family.isin(NOT_MODEL)]
    treal = tb[~tb.family.isin(NOT_MODEL)]
    tnaive, vnaive = tb[tb.family == "naive"].iloc[0], vb[vb.family == "naive"].iloc[0]
    taci, vaci = tb[tb.family == "naive_aci"].iloc[0], vb[vb.family == "naive_aci"].iloc[0]   # 랜덤워크에 같은 구간 보정을 적용한 두 번째 기준선
    first_round = vreal[~vreal.feature_set.astype(str).str.startswith("tuned_")]
    best_v = vreal.sort_values("Pinball").groupby("family", sort=False).head(1)               # 검증에서 모델군마다 가장 좋았던 설정
    champs = best_v.merge(tb, on=KEYS, suffixes=("_v", ""))                                       # 그 설정의 평가 성적
    top = champs.iloc[0]                                                                        # 검증 전체 1위 설정
    ens = tb[tb.family == "ensemble"].iloc[0] if (tb.family == "ensemble").any() else None
    post = treal.sort_values("Pinball").iloc[0]                                                 # 평가에서 사후적으로 가장 좋았던 설정
    n_cand = len(vreal)

    # ---- 검증
    charts["h25_v_family"] = {"type": "hbar", "cats": [FAMILY[f] for f in best_v.family], "v": vals(best_v.gain, 1), "lim": float(max(10, np.ceil(best_v.gain.abs().max() / 5) * 5)),
                              "dec": 1, "vdec": 1, "tdec": 0, "unit": "%", "tip": "기준선 대비 개선율"}
    fams = [f for f in best_v.family if f not in ("vol", "garch")]
    set_order = [k for k in SHORT_SET if k in vreal.feature_set.unique()]
    vreal_all, vreal = vreal, first_round          # 조합·입력 기간별 평균은 1차 후보(미리 정한 조합 7종)로만 냅니다
    pv = vreal.groupby(["family", "feature_set"]).gain.mean().unstack().reindex(index=fams, columns=set_order)
    charts["h25_v_sets"] = {"type": "heat", "negRed": True, "labels": [FAMILY[f] for f in fams], "xlabels": [SHORT_SET[k] for k in set_order],
                            "z": [vals(r, 1) for _, r in pv.iterrows()], "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "모델: ", "col": "입력 조합: ", "lw": 170}
    pl = vreal[vreal.family.isin(fams)].groupby(["family", "lookback"]).gain.mean().unstack().reindex(index=fams)
    charts["h25_v_lb"] = {"type": "heat", "negRed": True, "labels": [FAMILY[f] for f in fams], "xlabels": [f"입력 {int(c)}일" for c in pl.columns],
                          "z": [vals(r, 1) for _, r in pl.iterrows()], "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "모델: ", "col": "", "lw": 170}
    set_mean = vreal.groupby("feature_set").gain.mean().reindex(set_order)
    lb_mean = vreal[vreal.family.isin(fams)].groupby("lookback").gain.mean()
    beat_v = int((vreal.gain > 0).sum())
    n_first = len(first_round)
    vreal = vreal_all

    # ---- 평가: 검증에서 고른 설정의 성적
    rows = []
    for r in champs.itertuples():
        rows.append([FAMILY[r.family], KIND.get(r.family, ""), conf(r), f"{r.Pinball_v / vnaive.Pinball:.3f}", f"{r.Pinball / tnaive.Pinball:.3f}",
                     f"{r.MASE:.3f}", f"{r.MAPE:.2f}%", f"{r.PICP90 * 100:.1f}%", "–" if pd.isna(r.DA) else f"{r.DA * 100:.1f}%"])
    if ens is not None:
        rows.append(["<strong>앙상블</strong>", "결합", f"평가에 올린 {len(treal)}개 설정을 결합", "–", f"<strong>{ens.Pinball / tnaive.Pinball:.3f}</strong>",
                     f"<strong>{ens.MASE:.3f}</strong>", f"{ens.MAPE:.2f}%", f"{ens.PICP90 * 100:.1f}%", f"{ens.DA * 100:.1f}%"])
    rows.append(["기준선 + ACI", "–", "오늘 종가 그대로, 구간만 보정", f"{vaci.Pinball / vnaive.Pinball:.3f}", f"{taci.Pinball / tnaive.Pinball:.3f}", "1.000",
                 f"{taci.MAPE:.2f}%", f"{taci.PICP90 * 100:.1f}%", "–"])
    rows.append(["기준선 (랜덤워크)", "–", "오늘 종가 그대로, 보정 없음", "1.000", "1.000", "1.000", f"{tnaive.MAPE:.2f}%", f"{tnaive.PICP90 * 100:.1f}%", "–"])
    t_table = table(["모델", "종류", "검증에서 고른 설정", "검증 Pinball (기준선 = 1)", "평가 Pinball (기준선 = 1)", "평가 MASE", "평가 MAPE", "90% 구간 적중률", "방향 적중률"], rows, {3, 4, 5, 6, 7, 8})
    order = champs.sort_values("gain", ascending=False)
    cats = [FAMILY[f] for f in order.family] + (["앙상블"] if ens is not None else []) + ["기준선 + ACI"]
    gains = list(order.gain) + ([float(ens.gain)] if ens is not None else []) + [float(taci.gain)]
    charts["h25_t_family"] = {"type": "hbar", "cats": cats, "v": [round(float(x), 1) for x in gains],
                              "lim": float(max(10, np.ceil(max(abs(x) for x in gains) / 5) * 5)), "dec": 1, "vdec": 1, "tdec": 0, "unit": "%", "tip": "기준선 대비 Pinball 개선율"}
    mases = list(order.MASE) + ([float(ens.MASE)] if ens is not None else []) + [float(taci.MASE)]
    charts["h25_t_mase"] = {"type": "hbar", "pos": True, "cats": cats, "v": [round(float(x), 3) for x in mases], "lim": float(np.ceil(max(mases) * 5) / 5),
                            "dec": 3, "vdec": 3, "tdec": 2, "ref": 1.0, "tip": "MASE"}
    n_keep = int((champs.gain > 0).sum())
    n_beat_aci = int((champs.gain > taci.gain).sum())
    best_c = champs.sort_values("gain", ascending=False).iloc[0]
    point = champs[~champs.family.isin(["vol", "garch"])]                                       # 중앙값을 스스로 예측하는 모델
    n_mase = int((point.MASE < 0.9995).sum())
    rank_corr = float(champs.Pinball_v.rank().corr(champs.Pinball.rank()))

    # ---- 입력 조합의 효과 (평가): 같은 모델에서 조합만 바꾼 것
    in_rows, in_z, in_labels = [], [], []
    for r in champs.itertuples():
        if r.family in ("vol", "garch"):
            continue
        mine = tb[tb.family == r.family]

        def ref(name: str) -> float:
            g = mine[mine.feature_set == name]
            if not len(g):
                return np.nan
            same = g[g.lookback == r.lookback]
            return float((same if len(same) else g).gain.iloc[0])

        f1 = first_round[first_round.family == r.family].sort_values("Pinball").iloc[0]            # 미리 정한 조합 7종 가운데 검증 최고
        g1 = mine[(mine.lookback == f1.lookback) & (mine.feature_set == f1.feature_set)]
        g = [ref("target_only"), ref("base_11"), float(g1.gain.iloc[0]) if len(g1) else np.nan, float(r.gain)]
        in_labels.append(FAMILY[r.family])
        in_z.append([None if np.isnan(x) else round(x, 1) for x in g])
        in_rows.append([FAMILY[r.family], set_name(f1.feature_set), set_name(r.feature_set)] + ["–" if np.isnan(x) else gain(x) for x in g])
    charts["h25_t_inputs"] = {"type": "heat", "negRed": True, "labels": in_labels, "xlabels": ["변수 없음", "기존 11개", "미리 정한 조합 중 검증 최고", "최종 (2차 최적화 포함)"],
                              "z": in_z, "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "모델: ", "col": "입력: ", "lw": 190}
    arr = np.array([[np.nan if v is None else v for v in z] for z in in_z], dtype=float)
    vs_base = int(np.nansum(arr[:, 3] > arr[:, 1])), int(np.sum(~np.isnan(arr[:, 1]) & (arr[:, 3] != arr[:, 1])))
    vs_none = int(np.nansum(arr[:, 3] > arr[:, 0])), int(np.sum(~np.isnan(arr[:, 0]) & (arr[:, 3] != arr[:, 0])))
    picked_sets = champs[~champs.family.isin(["vol", "garch"])].feature_set.map(set_name).value_counts()

    # ---- 2차 최적화
    t_tune = ""
    if d.get("tune"):
        tn = d["tune"]
        tune_rows, better_v, better_t, n_t = [], 0, 0, 0
        for res in tn["results"]:
            fam, e = res["family"], res["experiment"]
            mine = tb[tb.family == fam]
            t2 = mine[mine.feature_set == e["feature_set"]]
            t1 = mine[(mine.feature_set == res["first_set"]) & (mine.lookback == res["first_lookback"])]
            hp = e.get("kwargs", {})
            setting = f"입력 {e['lookback']}일 · 표본 {e['max_samples']}" + (f" · 잎 {hp['params']['num_leaves']}, 학습률 {hp['params']['learning_rate']}, 반복 {hp['rounds']}" if hp else "")
            better_v += res["tuned_ratio"] < res["first_ratio"]
            if len(t1) and len(t2):
                n_t += 1
                better_t += float(t2.Pinball.iloc[0]) < float(t1.Pinball.iloc[0])
            tune_rows.append([FAMILY[fam], f"{res['first_ratio']:.3f}", f"{res['tuned_ratio']:.3f}", " → ".join(res["features"]) or "변수 없음", setting,
                              f"{t1.Pinball.iloc[0] / tnaive.Pinball:.3f}" if len(t1) else "–", f"{t2.Pinball.iloc[0] / tnaive.Pinball:.3f}" if len(t2) else "–"])
        n_runs = sum(sum(p["n_tried"] for p in r["path"]) + len(r["lookbacks"]) + len(r["samples"]) + len(r["grid"]) for r in tn["results"])
        t_tune = tile("tune", "parchment", "2차 최적화", "검증 구간에서 더 찾아본 설정",
                      "미리 정한 조합 7종에 머물지 않고, 모델마다 변수를 하나씩 더해 가며 가장 좋은 조합과 설정값을 검증 구간에서 찾았습니다.",
                      '<ul class="findings">' + li([
                          f"지수 수익률만으로 시작해, 후보 37개 가운데 검증 Pinball을 가장 많이 줄이는 변수를 하나씩 더했습니다. 더해도 {tn['min_gain'] * 100:.1f}% 넘게 좋아지지 않으면 멈췄습니다. "
                          f"그다음 입력 기간({', '.join(str(x) for x in tn['lookbacks'])}일), 학습 표본 수, LightGBM 설정값 {tn['grid_size']}가지를 차례로 견주었습니다.",
                          f"모델 {len(tn['results'])}종에 대해 모두 {n_runs:,}번을 실행했습니다. 그래프 신경망·iTransformer·TimesFM은 한 번 실행이 오래 걸려 2차 최적화에서 뺐습니다.",
                          f"<strong>검증 구간에서는 {len(tn['results'])}종 가운데 {better_v}종이 1차보다 좋아졌습니다. 평가 구간에서는 견줄 수 있는 {n_t}종 가운데 {better_t}종이 1차 설정보다 좋았습니다.</strong>",
                          "검증에서 수백 번 견주어 고른 설정은 검증 구간에 맞춰진 것입니다. 검증에서 좋아진 폭이 평가에서 그대로 나오지 않는 것은 이 때문이며, 그래서 성적은 평가 구간에서만 매깁니다.",
                          "표의 숫자는 기준선(랜덤워크, 보정 없음)을 1로 둔 Pinball입니다. 작을수록 좋습니다.",
                      ]) + '</ul><div class="figs">'
                      + table(["모델", "검증: 1차 최고", "검증: 2차", "더한 변수 (더한 순서)", "고른 설정", "평가: 1차 최고", "평가: 2차"], tune_rows, {1, 2, 5, 6}) + "</div>", wide=True)

    # ---- 예측 기간별
    hs = [1, 3, 5, 10, 15, 20, 25]
    nby = tby[tby.family == "naive"].set_index("h")
    hz_rows, hz_labels = [], []
    show = pd.concat([champs[KEYS], tb[tb.family == "ensemble"][KEYS]]) if ens is not None else champs[KEYS]
    for r in show.itertuples():
        g = tby[(tby.family == r.family) & (tby.lookback == r.lookback) & (tby.feature_set == r.feature_set)].set_index("h")
        hz_rows.append(vals((1 - g.Pinball.reindex(hs) / nby.Pinball.reindex(hs)) * 100, 1))
        hz_labels.append(FAMILY[r.family])
    charts["h25_t_h"] = {"type": "heat", "negRed": True, "labels": hz_labels, "xlabels": [f"D+{h}" for h in hs], "z": hz_rows, "lo": 0.0, "hi": 25.0,
                         "dec": 1, "unit": "%", "row": "모델: ", "col": "예측 기간: ", "lw": 170}
    top_h = tby[(tby.family == top.family) & (tby.lookback == top.lookback) & (tby.feature_set == top.feature_set)].set_index("h")
    naive_w = nby.Width90

    # ---- 구간
    pc_labels = [FAMILY[f] for f in champs.family] + (["앙상블"] if ens is not None else []) + ["기준선"]
    pc_vals = list(champs.PICP90 * 100) + ([float(ens.PICP90 * 100)] if ens is not None else []) + [float(tnaive.PICP90 * 100)]
    charts["h25_t_picp"] = {"type": "hbar", "pos": True, "cats": pc_labels, "v": [round(float(x), 1) for x in pc_vals], "lim": 100, "dec": 1, "vdec": 1,
                            "tdec": 0, "ref": 90, "unit": "%", "tip": "90% 구간 적중률"}
    ok_picp = int(((champs.PICP90 >= 0.85) & (champs.PICP90 <= 0.95)).sum())

    # ---- 변수 영향력
    xai = d["xai"]
    t_xai = ""
    if len(xai):
        last_h = f"h{HORIZON}"
        x = xai[xai.horizon == last_h]
        fam_x = [f for f in champs.family if f in set(x.family)]
        piv = x.pivot_table(index="feature", columns="family", values="importance").reindex(columns=fam_x)
        target = d["cfg"]["data"]["target_feature"]
        feats = [f for f in piv.max(axis=1).sort_values(ascending=False).index if f != target][:14]
        charts["h25_xai"] = {"type": "heat", "labels": [labels.get(f, f) for f in feats], "xlabels": [FAMILY[f] for f in fam_x],
                             "z": [vals(piv.loc[f], 2) for f in feats], "lo": 0.0, "hi": float(np.nanmax(piv.loc[feats].to_numpy())), "dec": 2,
                             "row": "변수: ", "col": "모델: ", "lw": 230}
        own = x[x.feature == target].set_index("family").importance.reindex(fam_x)
        t_xai = tile("drivers", "dark", "변수 영향력", f"D+{HORIZON} 예측에서 무엇을 보았나",
                     "검증에서 고른 설정을 평가 구간의 마지막 날까지의 자료로 다시 학습해, 변수별 영향력을 뽑았습니다.",
                     '<ul class="findings">' + li([
                         "영향력은 모델마다 재는 방법이 다릅니다(LightGBM은 SHAP, Ridge는 표준화 계수, VAR은 예측오차 분산분해, 딥러닝은 순열 중요도). 한 모델 안에서 합이 1이 되도록 맞췄으므로, 세로로(한 모델 안에서) 견주어 읽어야 합니다.",
                         "지수 자신의 과거 수익률이 차지한 몫은 " + ", ".join(f"{FAMILY[f]} {v:.2f}" for f, v in own.items() if pd.notna(v)) + "입니다. 그림에는 나머지 변수만 그렸습니다.",
                         "영향력이 크다는 것은 모델이 그 변수에 많이 반응했다는 뜻이지, 그 변수가 예측을 맞게 했다는 뜻은 아닙니다.",
                     ]) + '</ul><div class="figs">'
                     + fig("h25_xai", f"변수 영향력 (D+{HORIZON})", "모델별로 합이 1. 색이 진할수록 그 모델이 많이 본 변수", wide=True) + "</div>", wide=True)

    hero = ('<section class="tile light hero" id="top"><div class="inner"><h1>25거래일 예측 모델 시험</h1>'
            f'<p class="lead">모델 {vreal.family.nunique()}종, 후보 {n_cand}개를 검증 구간에서 견주어 고르고, 고른 설정을 한 번도 보지 않은 평가 구간에서 채점했습니다. '
            f'고른 설정 가운데 ‘랜덤워크에 구간 보정만 더한 것’을 넘은 것은 {"없었습니다" if n_beat_aci == 0 else f"{n_beat_aci}개였습니다"}.</p>'
            '<p class="cta"><a class="btn-primary" href="#test">평가 결과 보기</a><a class="btn-secondary" href="../uncertainty.html">예측 구간 기법</a></p>'
            f'<div class="stats">{stat(f"{n_cand}개", f"검증한 후보 (모델 {vreal.family.nunique()}종 × 입력 기간 × 입력 조합)")}'
            f'{stat(gain(top.gain), f"검증 1위 설정의 평가 성적 (기준선 대비 Pinball 개선율): {FAMILY[top.family]}")}'
            f'{stat(gain(float(best_c.gain)), f"검증에서 고른 {len(champs)}개 가운데 평가 성적이 가장 좋았던 것: {FAMILY[best_c.family]}")}'
            f'{stat(gain(float(taci.gain)), "랜덤워크에 구간 보정(ACI)만 더한 두 번째 기준선의 평가 성적")}</div></div></section>')
    t_design = tile("design", "parchment", "방법", "고르는 구간과 채점하는 구간을 나눴습니다",
                    "평가 구간의 성적을 보고 1위를 고르면 그 성적은 실제보다 좋게 보입니다. 그래서 고르는 일은 그 앞의 250거래일에서만 했습니다.",
                    '<div class="figs">' + table(["단계", "기간", "한 일"], [
                        ["변수 고르기", f"{d['sets']['selection_rows'][0]} ~ {d['sets']['selection_rows'][1]}", "입력 조합 7종을 정함"],
                        ["검증", f"예측 시점 {vrun['test_first']} ~ {vrun['test_last']} (정답은 {vrun['test_last_target']}까지)", f"후보 {n_cand}개를 모두 실행하고, 모델군마다 가장 좋은 설정을 고름"],
                        ["평가", f"예측 시점 {trun['test_first']} ~ {trun['test_last']} (정답은 {trun['test_last_target']}까지)", f"고른 설정과 견줄 설정 {len(treal)}개만 실행하고 성적을 매김. 기존 실험과 같은 평가 기간"],
                        ["실사례", "2026년 11월 이후", "4번 메뉴. 평가에도 쓰지 않은 가장 최근 구간"],
                    ]) + '</div><ul class="findings">' + li([
                        f"예측 대상은 기준일 종가 대비 D+1 ~ D+{HORIZON}의 KOSPI입니다. 모든 예측은 분위수 5개(5·10·50·90·95%)로 냅니다.",
                        "<strong>Pinball</strong>은 분위수 예측 전체의 오차입니다. 중앙값이 얼마나 가까운지와 구간이 알맞은지를 함께 잽니다. <strong>MASE</strong>는 중앙값만 보는 오차입니다. 둘 다 ‘오늘 종가 그대로’(랜덤워크) 대비 비율이고 1보다 작으면 기준선보다 낫습니다.",
                        "고르는 기준은 Pinball입니다. 모든 모델의 구간에는 ACI 보정(빗나가면 넓히고 맞으면 좁히기)을 똑같이 적용했습니다.",
                        "기존 실험의 모델에 세 가지를 더했습니다. 입력 변수 없이 최근 변동성으로 구간만 정하는 EWMA·GARCH 모델, 그리고 과적합을 줄인 LightGBM 규제 강화형입니다.",
                        f"LightGBM은 {HORIZON}개 예측 기간을 모두 따로 학습하지 않고 10개 기준 기간만 학습해 그 사이를 보간했습니다.",
                    ]) + "</ul>")
    t_valid = tile("valid", "light", "검증", "검증 구간에서 무엇이 좋았나",
                   f"미리 정한 후보 {n_first}개 가운데 검증 구간에서 기준선(랜덤워크)보다 Pinball이 좋았던 것은 {beat_v}개입니다.",
                   '<ul class="findings">' + li([
                       f"검증 구간은 조용한 시기였고, 이런 시기에는 ‘오늘 종가 그대로’에 과거 분포를 붙인 기준선이 이기기 어려운 상대였습니다. 기준선 + ACI의 검증 성적은 {gain(float(vaci.gain))}입니다.",
                       f"입력 조합별 평균 개선율은 {', '.join(f'{SHORT_SET[k]} {gain(v)}' for k, v in set_mean.sort_values(ascending=False).items())}입니다.",
                       f"입력 기간별 평균은 {', '.join(f'{int(k)}일 {gain(v)}' for k, v in lb_mean.items())}입니다.",
                       "아래 색 지도는 같은 모델·같은 조합의 입력 기간 3개를 평균한 값입니다. 파란색은 기준선보다 좋았고 빨간색은 나빴습니다.",
                   ]) + '</ul><div class="figs">'
                   + fig("h25_v_family", "모델군별 가장 좋은 설정 (검증)", "기준선 대비 Pinball 개선율. 오른쪽일수록 좋음", wide=True)
                   + fig("h25_v_sets", "모델 × 입력 조합 (검증)", "기준선 대비 Pinball 개선율(%), 입력 기간 평균", wide=True)
                   + fig("h25_v_lb", "모델 × 입력 기간 (검증)", "기준선 대비 Pinball 개선율(%), 입력 조합 평균", wide=True) + "</div>", wide=True)
    t_test = tile("test", "dark", "평가", "고른 설정을 처음 보는 구간에서 채점",
                  f"검증에서 모델군마다 하나씩 고른 {len(champs)}개 설정의 평가 구간 성적입니다.",
                  '<ul class="findings">' + li([
                      f"<strong>검증 1위였던 {FAMILY[top.family]}({conf(top)})의 평가 성적은 Pinball {gain(top.gain)}, MASE {top.MASE:.3f}입니다.</strong>",
                      f"고른 {len(champs)}개 가운데 평가 구간에서 기준선(보정 없는 랜덤워크)보다 Pinball이 좋았던 것은 {n_keep}개입니다. "
                      f"그런데 <strong>랜덤워크에 같은 구간 보정만 적용한 ‘기준선 + ACI’({gain(float(taci.gain))})보다 좋았던 것은 {n_beat_aci}개</strong>입니다. "
                      "개선의 상당 부분이 예측 모델이 아니라 구간 보정에서 나왔다는 뜻입니다.",
                      f"<strong>중앙값 예측(MASE)이 기준선보다 정확했던 모델은 {len(point)}개 가운데 {n_mase}개입니다.</strong> 25일 앞의 지수 수준은 ‘오늘 종가 그대로’보다 잘 맞히지 못했습니다.",
                      f"검증 순위와 평가 순위의 상관계수는 {rank_corr:+.2f}".replace("-", "−") + "입니다. 1에 가까우면 검증의 우열이 평가에서도 이어진 것이고, 0 아래면 뒤집힌 것입니다.",
                      (f"앙상블은 Pinball {gain(float(ens.gain))}, MASE {ens.MASE:.3f}입니다." if ens is not None else ""),
                      ("가운데 선의 오차(MAPE)와 이동평균 기준선으로 다시 채점하고 다시 고른 결과는 5번 메뉴에 있습니다." if d.get("mape") else ""),
                      f"참고로 평가 구간에서 결과를 다 본 뒤에 가장 좋았던 설정은 {FAMILY[post.family]}({conf(post)}, {gain(post.gain)})입니다. 이것은 미리 고를 수 없었던 값이라 성적으로 치지 않습니다.",
                  ]) + '</ul><div class="figs">'
                  + fig("h25_t_family", "평가 구간: 기준선 대비 Pinball 개선율", "검증에서 고른 설정. 오른쪽일수록 좋음")
                  + fig("h25_t_mase", "평가 구간: MASE", "점선은 기준선(1.0). 왼쪽일수록 좋음") + t_table + "</div>", wide=True)
    t_inputs = tile("inputs", "light", "입력 조합", "입력 조합을 바꾼 효과",
                    "같은 모델, 같은 입력 기간에서 조합만 바꿔 평가 구간 성적을 견주었습니다.",
                    '<ul class="findings">' + li([
                        f"검증에서 뽑힌 조합은 {', '.join(f'{k} {v}번' for k, v in picked_sets.items())}입니다.",
                        f"최종 설정이 <strong>기존 11개</strong>보다 좋았던 경우는 {vs_base[1]}개 모델 가운데 {vs_base[0]}개, <strong>변수 없음</strong>보다 좋았던 경우는 {vs_none[1]}개 가운데 {vs_none[0]}개입니다(최종 설정이 그 조합 자신인 경우는 뺐습니다).",
                        "‘변수 없음’ 칸이 가장 진한 모델은, 입력 변수를 넣는 것이 오히려 방해가 된 경우입니다.",
                    ]) + '</ul><div class="figs">'
                    + fig("h25_t_inputs", "모델 × 입력 조합 (평가)", "기준선 대비 Pinball 개선율(%). 같은 줄 안에서 견주어 읽습니다", wide=True)
                    + table(["모델", "미리 정한 조합 중 검증 최고", "최종 설정", "변수 없음", "기존 11개", "미리 정한 조합 중 최고", "최종"], in_rows, {3, 4, 5, 6}) + "</div>", wide=True)
    t_h = tile("horizon", "parchment", "예측 기간별", "가까운 날과 먼 날",
               f"D+1부터 D+{HORIZON}까지, 기준선 대비 Pinball 개선율을 예측 기간별로 나눴습니다.",
               '<ul class="findings">' + li([
                   f"검증 1위 설정의 개선율은 D+1 {gain(float((1 - top_h.Pinball[1] / nby.Pinball[1]) * 100))}, D+10 {gain(float((1 - top_h.Pinball[10] / nby.Pinball[10]) * 100))}, "
                   f"D+{HORIZON} {gain(float((1 - top_h.Pinball[HORIZON] / nby.Pinball[HORIZON]) * 100))}입니다.",
                   f"기준선의 90% 구간 폭은 D+1에 기준일 종가의 {naive_w[1]:.1f}%, D+{HORIZON}에 {naive_w[HORIZON]:.1f}%입니다. 먼 날일수록 불확실성이 커집니다.",
                   "예측 기간이 길어질수록 이웃한 예측끼리 정답 구간이 겹칩니다. 250개 예측이라도 서로 다른 정보는 그보다 훨씬 적습니다.",
               ]) + '</ul><div class="figs">' + fig("h25_t_h", "모델 × 예측 기간 (평가)", "기준선 대비 Pinball 개선율(%)", wide=True) + "</div>", wide=True)
    t_int = tile("interval", "light", "구간", "90% 구간에 실제값이 들어왔나",
                 "90% 구간이면 10번 중 9번은 실제값이 그 안에 들어와야 합니다.",
                 '<ul class="findings">' + li([
                     f"고른 {len(champs)}개 설정 가운데 적중률이 85~95%에 든 것은 {ok_picp}개입니다. 기준선의 적중률은 {tnaive.PICP90 * 100:.1f}%입니다.",
                     "평가 구간은 과거보다 훨씬 크게 출렁인 시기였습니다. 구간 폭을 어떻게 정하느냐가 성적을 크게 갈랐고, 이 주제는 ‘예측 구간 기법’ 페이지에서 따로 다뤘습니다.",
                 ]) + '</ul><div class="figs">' + fig("h25_t_picp", "평가 구간: 90% 구간 적중률", "점선은 목표 90%", wide=True) + "</div>")
    t_limits = tile("limits", "parchment", "한계", "읽을 때 주의할 점", "이 결과가 말해 주는 것과 말해 주지 않는 것입니다.",
                    '<ul class="findings">' + li([
                        "평가 구간은 250거래일, 한 시기입니다. 그 시기의 장세에만 맞는 결론일 수 있습니다."
                        + (" 고르는 구간을 여러 시기로 늘려 다시 고른 결과는 3번 메뉴에 있습니다." if d.get("cv") else ""),
                        "25일 예측은 정답 구간이 24일씩 겹칩니다. 개선율 1~2%의 차이는 우연과 구별하기 어렵습니다.",
                        f"검증에서 {n_cand}개를 견주어 골랐기 때문에, 검증 성적 자체는 실제보다 좋게 보입니다. 그래서 성적은 평가 구간의 것만 인용해야 합니다.",
                        "deep EDA의 변수 판정에는 2024년까지의 자료가 쓰였습니다. 검증 구간(2024년 7월 ~ 2025년 8월)과 일부 겹치지만 평가 구간과는 겹치지 않습니다.",
                        "deep EDA 변수는 2026년 기준으로 고른 업종 묶음으로 만들었습니다. 살아남아 커진 기업이 주로 들어 있어 과거 관계가 실제보다 뚜렷해 보일 수 있습니다.",
                        "사전학습 모델(Chronos-3, TimesFM)이 미리 학습한 자료에 이 기간의 시장 자료가 들어 있었는지는 알 수 없습니다.",
                        "기존 10일 예측 실험과는 예측 기간, 입력 기간(30·60·120일), 모델 구성이 달라서 숫자를 직접 견줄 수 없습니다.",
                    ]) + "</ul>")
    return {"dates": [], "charts": charts}, hero + t_design + t_valid + t_tune + t_test + t_inputs + t_h + t_int + t_xai + t_limits


# ---------------------------------------------------------------- 3 여러 구간으로 다시 고르기
def cv_set(k: str) -> str:
    k = str(k)
    return "여러 구간 2차 조합" if k.startswith("cv_") else "구간 하나 2차 조합" if k.startswith("tuned_") else SHORT_SET.get(k, k)


def cv_conf(r) -> str:
    if r.family in ("naive", "naive_aci", "vol", "garch"):
        return "입력 변수 없음"
    return f"{cv_set(r.feature_set)} · 입력 {int(r.lookback)}일"


def rel_gain(rel: float) -> float:
    """상대 Pinball(기준선 = 1) -> 기준선 대비 개선율(%)."""
    return (1 - float(rel)) * 100


def build_cv(d: dict) -> tuple[dict, str]:
    cv = d["cv"]
    tb, tb2, board, info = d["tboard"], cv["tboard"], cv["board"], cv["sel"]
    folds, tf = cv["folds"]["folds"], cv["test_fold"]
    k_folds = len(folds)
    rel_cols = [f"rel_{k}" for k in range(1, k_folds + 1)]
    charts: dict[str, dict] = {}
    sel = pd.DataFrame(info["experiments"]).rename(columns={"model": "family"})
    tnaive, taci, ens = tb2[tb2.family == "naive"].iloc[0], tb2[tb2.family == "naive_aci"].iloc[0], tb2[tb2.family == "ensemble"].iloc[0]
    champs = sel[sel.role == "모델군 최고"].merge(tb2, on=KEYS).sort_values("cv_mean").reset_index(drop=True)   # 여러 구간으로 고른 설정과 그 평가 성적
    b_aci = board[board.family == "naive_aci"].iloc[0]
    usable = board[(board.source != "구간 하나 2차") & ~board.family.isin(NOT_MODEL)]
    first = usable[usable.source == "1차"]
    n_mean, n_all = int((first.cv_mean < 1).sum()), int((first.wins_naive == k_folds).sum())
    n_aci, n_aci_all = int((first.cv_mean < b_aci.cv_mean).sum()), int((first.wins_aci == k_folds).sum())
    never, most = int((first.wins_naive == 0).sum()), int(first.wins_naive.max())
    sc = cv["scores"]
    hit_naive = [float(x) * 100 for x in sc[sc.family == "naive"].sort_values("fold").PICP90]
    hit_aci = [float(x) * 100 for x in sc[sc.family == "naive_aci"].sort_values("fold").PICP90]
    fin = info["final"]
    frow = tb2[(tb2.family == fin["model"]) & (tb2.lookback == fin["lookback"]) & (tb2.feature_set == fin["feature_set"])].iloc[0]
    fin_name = FAMILY[fin["model"]] + ("" if fin["model"] in ("naive_aci", "vol", "garch") else f" ({cv_conf(frow)})")

    # ---- 구간: 날짜와 성격
    fold_rows = [[f"구간 {f['fold']}", f"{f['first']} ~ {f['last']}", f"{f['n']}일", f"{f['daily_move']:.2f}%", gain(f["index_change"])] for f in folds]
    fold_rows.append(["<strong>평가 구간</strong> (고르는 데 쓰지 않음)", f"{tf['first']} ~ {tf['last']}", f"{tf['n']}일", f"<strong>{tf['daily_move']:.2f}%</strong>", gain(tf["index_change"])])
    calm = max(f["daily_move"] for f in folds)

    # ---- 구간별 성적: 고른 설정, 기준선 + ACI, 앙상블, 검증 구간 하나로 골랐던 1위
    old_sel = d["sel"][d["sel"].role == "모델군 최고"]
    old_top = old_sel.sort_values("valid_Pinball").iloc[0]
    old_top_b = board[(board.family == old_top.family) & (board.lookback == old_top.lookback) & (board.feature_set == old_top.feature_set)]
    labels_f = [FAMILY[f] for f in champs.family] + ["기준선 + ACI", "고른 설정의 앙상블"]
    z = [[round(rel_gain(x), 1) for x in r.rels] + [round(rel_gain(r.cv_mean), 1)] for r in champs.itertuples()]
    z.append([round(rel_gain(b_aci[c]), 1) for c in rel_cols] + [round(rel_gain(b_aci.cv_mean), 1)])
    z.append([round(rel_gain(x), 1) for x in info["ensemble"]["rels"]] + [round(rel_gain(info["ensemble"]["cv_mean"]), 1)])
    if len(old_top_b):
        o = old_top_b.iloc[0]
        labels_f.append(f"검증 구간 하나의 1위 ({FAMILY[o.family]})")
        z.append([round(rel_gain(o[c]), 1) for c in rel_cols] + [round(rel_gain(o.cv_mean), 1)])
    charts["h25_cv_folds"] = {"type": "heat", "negRed": True, "labels": labels_f, "xlabels": [f"구간 {f['fold']} ({f['first'][:4]}~{f['last'][2:4]})" for f in folds] + ["평균"],
                              "z": z, "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "", "col": "", "lw": 230}

    # ---- 평가: 고른 설정의 성적
    order = champs.sort_values("gain", ascending=False)
    cats = [FAMILY[f] for f in order.family] + ["앙상블", "기준선 + ACI"]
    gains = [float(x) for x in order.gain] + [float(ens.gain), float(taci.gain)]
    charts["h25_cv_test"] = {"type": "hbar", "cats": cats, "v": [round(x, 1) for x in gains], "lim": float(max(10, np.ceil(max(abs(x) for x in gains) / 5) * 5)),
                             "dec": 1, "vdec": 1, "tdec": 0, "unit": "%", "tip": "기준선 대비 Pinball 개선율"}
    mases = [float(x) for x in order.MASE] + [float(ens.MASE), float(taci.MASE)]
    charts["h25_cv_mase"] = {"type": "hbar", "pos": True, "cats": cats, "v": [round(x, 3) for x in mases], "lim": float(np.ceil(max(mases) * 5) / 5),
                             "dec": 3, "vdec": 3, "tdec": 2, "ref": 1.0, "tip": "MASE"}
    rows = [[FAMILY[r.family], cv_conf(r), f"{r.cv_mean:.3f}", f"{r.cv_worst:.3f}", f"{int(r.wins_aci)} / {k_folds}", f"{r.Pinball / tnaive.Pinball:.3f}", f"{r.MASE:.3f}",
             f"{r.MAPE:.2f}%", f"{r.PICP90 * 100:.1f}%"] for r in champs.itertuples()]
    rows.append(["<strong>앙상블</strong>", f"평가에 올린 {info['ensemble']['n_experts']}개 설정(기준선 포함)을 결합", f"{info['ensemble']['cv_mean']:.3f}", f"{info['ensemble']['cv_worst']:.3f}", "–",
                 f"<strong>{ens.Pinball / tnaive.Pinball:.3f}</strong>", f"<strong>{ens.MASE:.3f}</strong>", f"{ens.MAPE:.2f}%", f"{ens.PICP90 * 100:.1f}%"])
    rows.append(["기준선 + ACI", "오늘 종가 그대로, 구간만 보정", f"{b_aci.cv_mean:.3f}", f"{b_aci.cv_worst:.3f}", "–", f"{taci.Pinball / tnaive.Pinball:.3f}", "1.000", f"{taci.MAPE:.2f}%", f"{taci.PICP90 * 100:.1f}%"])
    t_table = table(["모델", "여러 구간으로 고른 설정", "구간 평균 Pinball (기준선 = 1)", "가장 나빴던 구간", "기준선 + ACI 를 이긴 구간", "평가 Pinball (기준선 = 1)", "평가 MASE", "평가 MAPE", "90% 구간 적중률"],
                    rows, {2, 3, 4, 5, 6, 7, 8})
    n_keep, n_beat = int((champs.gain > 0).sum()), int((champs.gain > taci.gain).sum())
    point = champs[~champs.family.isin(["vol", "garch"])]
    under = point[point.MASE < 0.9995]
    n_mase = len(under)
    rank_corr = float(champs.cv_mean.rank().corr(champs.Pinball.rank()))
    best_c = order.iloc[0]
    top5 = sel[sel.cv_rank <= sel[~sel.family.isin(NOT_MODEL)].cv_rank.nsmallest(5).max()]
    top5 = top5[~top5.family.isin(NOT_MODEL)].merge(tb2, on=KEYS).sort_values("cv_rank")

    # ---- 고르는 방법 비교: 검증 구간 하나로 고른 설정과 여러 구간으로 고른 설정 (같은 평가 구간)
    old = old_sel.merge(tb, on=KEYS)
    cmp_rows, cmp_z, cmp_labels, better, worse, same, small = [], [], [], 0, 0, 0, 0
    for r in champs.sort_values("gain", ascending=False).itertuples():
        o = old[old.family == r.family]
        if not len(o):
            continue
        o = o.iloc[0]
        is_same = (int(o.lookback) == int(r.lookback)) and (o.feature_set == r.feature_set)
        diff = float(r.gain) - float(o.gain)
        same += is_same
        better += (not is_same) and diff > 0
        worse += (not is_same) and diff < 0
        cmp_labels.append(FAMILY[r.family])
        cmp_z.append([round(float(o.gain), 1), round(float(r.gain), 1)])
        small += (not is_same) and abs(diff) < 1
        cmp_rows.append([FAMILY[r.family], conf(o), gain(float(o.gain)), cv_conf(r), gain(float(r.gain)), "같은 설정" if is_same else gain(diff).replace("%", "%p")])
    charts["h25_cv_compare"] = {"type": "heat", "negRed": True, "labels": cmp_labels, "xlabels": ["검증 구간 하나로 고름", f"구간 {k_folds}개로 고름"], "z": cmp_z,
                                "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "모델: ", "col": "", "lw": 190}
    old_champs = old_sel.merge(tb, on=KEYS)
    old_corr = float(old_champs.valid_Pinball.rank().corr(old_champs.Pinball.rank()))
    old_best, old_first = float(old_champs.gain.max()), float(old_champs.sort_values("valid_Pinball").gain.iloc[0])
    new_first = float(champs.gain.iloc[0])   # 구간 평균이 가장 좋았던 모델군 설정의 평가 성적

    # ---- 2차 최적화
    t_tune = ""
    if cv.get("tune"):
        tn = cv["tune"]
        old_feats = {r["family"]: r["features"] for r in (d["tune"] or {"results": []})["results"]}
        tune_rows, n_better, n_t, better_t, n_plain = [], 0, 0, 0, 0
        steps: list[tuple[str, float]] = []   # 평가 구간에서 1차 최고 -> 2차로 좋아진 폭 (기준선 = 1 인 Pinball)
        new_vars = sum(len(r["features"]) for r in tn["results"])
        old_vars = sum(len(v) for v in old_feats.values())
        overlap = sum(len(set(r["features"]) & set(old_feats.get(r["family"], []))) for r in tn["results"])
        old_t = [(float(o1.gain.iloc[0]), float(o2.gain.iloc[0])) for r in (d["tune"] or {"results": []})["results"]
                 for o1, o2 in [(tb[(tb.family == r["family"]) & (tb.feature_set == r["first_set"]) & (tb.lookback == r["first_lookback"])],
                                 tb[(tb.family == r["family"]) & (tb.feature_set == r["experiment"]["feature_set"])])] if len(o1) and len(o2)]
        old_better = sum(b > a for a, b in old_t)
        for res in tn["results"]:
            fam, e = res["family"], res["experiment"]
            mine = tb2[tb2.family == fam]
            t2 = mine[mine.feature_set == e["feature_set"]]
            t1 = mine[(mine.feature_set == res["first_set"]) & (mine.lookback == res["first_lookback"])]
            hp = e.get("kwargs", {})
            setting = f"입력 {e['lookback']}일" + (f" · 표본 {e['max_samples']}" if e.get("max_samples") else "") + (
                f" · 잎 {hp['params']['num_leaves']}, 학습률 {hp['params']['learning_rate']}, 반복 {hp['rounds']}" if hp else "")
            changed = res["tuned_mean"] < res["first_mean"] - 1e-9
            n_better += changed
            n_plain += not res["features"]
            if not changed:
                t2 = t1   # 2차에서 아무것도 바뀌지 않은 모델: 1차와 같은 설정
            elif len(t1) and len(t2):
                n_t += 1
                better_t += float(t2.Pinball.iloc[0]) < float(t1.Pinball.iloc[0])
                steps.append((FAMILY[fam], float(t1.Pinball.iloc[0] - t2.Pinball.iloc[0]) / float(tnaive.Pinball)))
            tune_rows.append([FAMILY[fam], f"{res['first_mean']:.3f}", f"{res['tuned_mean']:.3f}", " → ".join(res["features"]) or "받아들인 변수 없음",
                              " → ".join(old_feats.get(fam, [])) or "–", setting,
                              f"{t1.Pinball.iloc[0] / tnaive.Pinball:.3f}" if len(t1) else "–",
                              "1차와 같음" if not changed else f"{t2.Pinball.iloc[0] / tnaive.Pinball:.3f}" if len(t2) else "–"])
        n_runs = sum(sum(p["n_tried"] for p in r["path"]) + len(r["lookbacks"]) + len(r["samples"]) + len(r["grid"]) + 1 for r in tn["results"])
        t_tune = tile("cv-tune", "parchment", "2차 최적화", f"변수 더해 가기도 {k_folds}개 구간으로 다시",
                      f"변수를 하나 더하는 것은 구간 평균이 {tn['min_gain'] * 100:.1f}% 넘게 좋아지고, {k_folds}개 구간 가운데 {tn['min_folds']}개 이상에서 좋아질 때만 받아들였습니다.",
                      '<ul class="findings">' + li([
                          f"검증 구간 하나에서 했던 것과 같은 절차(변수 더해 가기 → 입력 기간 → 학습 표본 수 → LightGBM 설정값)를, 점수만 {k_folds}개 구간의 평균으로 바꿔 다시 했습니다. 모델 {len(tn['results'])}종에 모두 {n_runs:,}번을 실행했습니다.",
                          f"계산을 줄이려고 첫 단계에서 성적이 좋았던 변수 {tn['keep_after_first']}개(Chronos-3는 {tn['keep_after_first_by_family'].get('chronos3', tn['keep_after_first'])}개)만 다음 단계의 후보로 남겼습니다.",
                          f"<strong>기준을 넘은 변수는 모델 {len(tn['results'])}종을 통틀어 {new_vars}개뿐입니다.</strong> 검증 구간 하나에서는 {old_vars}개를 받아들였습니다. "
                          f"두 번의 결과에서 겹치는 변수는 {overlap}개입니다." + (" 구간 하나에서 고른 변수는 그 시기에만 통했다는 뜻입니다." if overlap == 0 else "")
                          + (f" {n_plain}종은 어떤 변수도 기준을 넘지 못해 ‘변수 없음’으로 끝났습니다." if n_plain else ""),
                          f"{len(tn['results'])}종 가운데 {n_better}종이 1차 최고 설정보다 구간 평균이 좋아졌습니다."
                          + (f" <strong>평가 구간에서도 그 {n_t}종 " + ("모두" if better_t == n_t else f"가운데 {better_t}종이") + " 1차 설정보다 좋았습니다.</strong>" if n_t else "")
                          + (f" 검증 구간 하나로 했던 2차 최적화는 {len(old_t)}종 가운데 {old_better}종만 평가에서 좋아졌습니다." if old_t else ""),
                          ("평가 구간에서 좋아진 폭은 " + ", ".join(f"{n} {v:.3f}" for n, v in steps) + "입니다. 0.01 안팎의 차이는 우연과 구별하기 어렵습니다." if steps else ""),
                          "표의 숫자는 기준선(랜덤워크, 보정 없음)을 1로 둔 Pinball입니다. 작을수록 좋습니다.",
                      ]) + '</ul><div class="figs">'
                      + table(["모델", "구간 평균: 1차 최고", "구간 평균: 2차", "여러 구간에서 받아들인 변수 (더한 순서)", "검증 구간 하나에서 골랐던 변수", "고른 설정", "평가: 1차 최고", "평가: 2차"],
                              tune_rows, {1, 2, 6, 7}) + "</div>", wide=True)

    hero = ('<section class="tile light hero" id="top"><div class="inner"><h1>여러 검증 구간으로 다시 고르기</h1>'
            f'<p class="lead">검증 구간 하나에서 고른 설정은 평가 구간에서 순위가 뒤집혔습니다. 그래서 고르는 구간을 {k_folds}개 시기로 늘려, 여러 시기에서 고르게 좋았던 설정을 다시 골라 같은 평가 구간에서 채점했습니다. '
            f'고른 설정이 크게 무너지는 일은 없어졌지만, ‘기준선 + ACI’를 넘은 모델은 이번에도 없었습니다.</p>'
            '<p class="cta"><a class="btn-primary" href="#cv-test">평가 결과 보기</a><a class="btn-secondary" href="#cv-compare">고르는 방법 비교</a></p>'
            f'<div class="stats">{stat(f"{k_folds}개 구간", f"고르는 데 쓴 시기 ({folds[0]["first"][:7]} ~ {folds[-1]["last"][:7]}, {sum(f["n"] for f in folds):,}거래일)")}'
            f'{stat(gain(float(frow.gain)), f"최종 선택({FAMILY[fin["model"]]})의 평가 성적. 검증 구간 하나로 골랐을 때는 {gain(old_first)}")}'
            f'{stat(f"{n_beat} / {len(champs)}", "여러 구간으로 고른 모델군 설정 가운데 평가에서 ‘기준선 + ACI’를 넘은 수")}'
            f'{stat(f"{rank_corr:+.2f}".replace("-", "−"), f"구간 평균 순위와 평가 순위의 상관 (검증 구간 하나일 때 {old_corr:+.2f})".replace("-", "−"))}</div></div></section>')
    t_design = tile("cv-design", "parchment", "방법", f"고르는 구간을 {k_folds}개로 늘렸습니다",
                    f"{folds[0]['first']}부터 기존 검증 구간의 끝({folds[-1]['last']})까지의 모든 거래일을 예측 시점으로 삼고, 같은 길이의 {k_folds}개 구간으로 나눠 따로 채점했습니다.",
                    '<div class="figs">' + table(["구간", "예측 시점", "길이", "하루 평균 움직임", "구간 동안의 지수 변화"], fold_rows, {2, 3, 4}) + '</div><ul class="findings">' + li([
                        f"<strong>점수</strong>는 구간마다 구한 상대 Pinball(그 설정의 Pinball ÷ 같은 구간 랜덤워크의 Pinball)의 {k_folds}개 평균입니다. 한 시기의 큰 숫자가 결과를 좌우하지 않도록 구간마다 같은 무게를 줬습니다.",
                        "모델군마다 점수가 가장 좋은 설정을 하나씩 고르고, 전체에서 점수가 가장 좋은 것을 <strong>최종 선택</strong>으로 삼았습니다. 점수의 잣대인 랜덤워크(보정 없음)는 고르는 대상에서 뺐고, ‘기준선 + ACI’는 최종 선택의 후보에 넣었습니다. 이 규칙은 평가 구간을 다시 보기 전에 정했습니다.",
                        "모든 예측은 그 시점까지의 자료로만 학습했습니다. 2020년의 예측에는 2019년까지의 자료만 들어갑니다. 2번 메뉴와 같은 실행기, 같은 구간 보정(ACI)입니다.",
                        f"고르는 구간들의 하루 평균 움직임은 가장 큰 곳이 {calm:.2f}%이고, 평가 구간은 {tf['daily_move']:.2f}%입니다. <strong>평가 구간은 고르는 데 쓴 어느 시기보다도 크게 출렁였습니다.</strong>",
                    ]) + "</ul>")
    t_folds = tile("cv-folds", "light", "구간별 성적", "시기마다 성적이 얼마나 달랐나",
                   f"미리 정한 후보 {len(first)}개 가운데 {k_folds}개 구간의 평균이 기준선(랜덤워크)보다 좋았던 것은 {n_mean}개입니다.",
                   '<ul class="findings">' + li([
                       f"<strong>2020년부터 2025년까지 고르게 기준선을 이긴 후보는 없었습니다.</strong> 후보 {len(first)}개 가운데 {never}개는 어느 구간에서도 기준선을 이기지 못했고, 가장 많이 이긴 후보도 {k_folds}개 구간 가운데 {most}개였습니다. "
                       f"{k_folds}개 구간 모두에서 이긴 것은 {n_all}개입니다.",
                       f"구간 평균으로는 <strong>아무 보정도 하지 않은 랜덤워크가 전체 1위</strong>였습니다. ‘기준선 + ACI’도 평균 {gain(rel_gain(b_aci.cv_mean))}로 그보다 나빴고, 미리 정한 후보 가운데 ‘기준선 + ACI’의 평균을 넘은 것은 {n_aci}개입니다.",
                       "랜덤워크의 90% 구간 적중률은 구간별로 " + ", ".join(f"{x:.0f}%" for x in hit_naive) + "로 들쭉날쭉했고, ACI를 붙이면 " + ", ".join(f"{x:.0f}%" for x in hit_aci)
                       + f"로 고르게 됐습니다. 그런데도 Pinball 평균은 ACI 쪽이 나빴습니다. 평가 구간에서는 정반대였습니다(랜덤워크의 적중률 {tnaive.PICP90 * 100:.0f}%, ‘기준선 + ACI’의 Pinball {gain(float(taci.gain))}).",
                       (f"검증 구간 하나에서 1위였던 {FAMILY[old_top.family]}({conf(old_top)})의 구간별 성적은 "
                        + ", ".join(gain(rel_gain(old_top_b.iloc[0][c])) for c in rel_cols) + f"입니다. 마지막 구간은 그 설정을 찾았던 시기와 거의 겹칩니다." if len(old_top_b) else ""),
                       f"고른 설정들을 결합한 앙상블은 구간 평균 {gain(rel_gain(info['ensemble']['cv_mean']))}로 기준선과 거의 같았습니다. 가장 나빴던 구간도 {gain(rel_gain(info['ensemble']['cv_worst']))}로 낱개 모델보다 덜 흔들렸습니다.",
                       f"미리 정한 규칙대로 기준선(랜덤워크)을 뺀 나머지에서 고른 최종 선택은 <strong>{fin_name}</strong>입니다. 구간 평균 {gain(rel_gain(fin['cv_mean']))}, 가장 나빴던 구간 {gain(rel_gain(fin['cv_worst']))}입니다. "
                       "2차 최적화에서 나온 설정이고, 기준선보다는 여전히 조금 나쁩니다.",
                       "색 지도의 숫자는 기준선 대비 Pinball 개선율입니다. 파란색은 기준선보다 좋았고 빨간색은 나빴습니다. 한 줄 안에서 색이 바뀌면 시기에 따라 우열이 뒤집힌 것입니다.",
                   ]) + '</ul><div class="figs">'
                   + fig("h25_cv_folds", "모델군별로 고른 설정의 구간별 성적", "기준선 대비 Pinball 개선율(%). 맨 오른쪽은 구간 평균", wide=True) + "</div>", wide=True)
    t_test = tile("cv-test", "dark", "평가", "다시 고른 설정을 같은 평가 구간에서 채점",
                  f"{k_folds}개 구간의 평균으로 모델군마다 하나씩 고른 {len(champs)}개 설정의 평가 구간 성적입니다. 평가 구간은 2번 메뉴와 같습니다.",
                  '<ul class="findings">' + li([
                      f"<strong>최종 선택 {fin_name}의 평가 성적은 Pinball {gain(float(frow.gain))}, MASE {frow.MASE:.3f}, 90% 구간 적중률 {frow.PICP90 * 100:.1f}%입니다.</strong>",
                      f"고른 {len(champs)}개 가운데 기준선(보정 없는 랜덤워크)보다 좋았던 것은 {n_keep}개, <strong>‘기준선 + ACI’({gain(float(taci.gain))})보다 좋았던 것은 {n_beat}개</strong>입니다. "
                      f"가장 좋았던 것은 {FAMILY[best_c.family]}({cv_conf(best_c)}, {gain(float(best_c.gain))})입니다.",
                      f"중앙값 예측(MASE)이 기준선보다 정확했던 모델은 {len(point)}개 가운데 {n_mase}개입니다"
                      + (" (" + ", ".join(f"{FAMILY[r.family]} {r.MASE:.3f}" for r in under.itertuples()) + "). 차이가 0.01보다 작아 우연과 구별하기 어렵습니다." if n_mase else "."),
                      f"구간 평균만 보면 1위는 아무 보정 없는 랜덤워크였습니다. 그것을 그대로 골랐다면 평가 구간에서는 90% 구간 적중률이 {tnaive.PICP90 * 100:.0f}%에 그쳤을 것입니다. "
                      f"<strong>검증 구간을 {k_folds}개로 늘려도 평가 구간처럼 크게 출렁이는 장세는 미리 알 수 없었습니다.</strong>",
                      f"구간 평균 순위와 평가 순위의 상관계수는 {rank_corr:+.2f}".replace("-", "−") + f"입니다. 검증 구간 하나로 골랐을 때는 {old_corr:+.2f}".replace("-", "−") + f"이었습니다. 모델군 {len(champs)}개로 구한 값이라 어림으로만 읽어야 합니다.",
                      f"앙상블은 Pinball {gain(float(ens.gain))}, MASE {ens.MASE:.3f}입니다.",
                      ("가운데 선의 오차(MAPE)와 이동평균 기준선으로 다시 채점하고 다시 고른 결과는 5번 메뉴에 있습니다." if d.get("mape") else ""),
                      "고를 수 있는 설정 가운데 구간 평균 상위 5개의 평가 성적은 " + ", ".join(f"{FAMILY[r.family]}({cv_conf(r)}) {gain(float(r.gain))}" for r in top5.itertuples()) + "입니다.",
                  ]) + '</ul><div class="figs">'
                  + fig("h25_cv_test", "평가 구간: 기준선 대비 Pinball 개선율", f"{k_folds}개 구간으로 고른 설정. 오른쪽일수록 좋음")
                  + fig("h25_cv_mase", "평가 구간: MASE", "점선은 기준선(1.0). 왼쪽일수록 좋음") + t_table + "</div>", wide=True)
    t_cmp = tile("cv-compare", "light", "고르는 방법 비교", "구간 하나로 고른 것과 여러 구간으로 고른 것",
                 "같은 모델군에서 두 방법이 고른 설정을 같은 평가 구간에서 견주었습니다.",
                 '<ul class="findings">' + li([
                     f"모델군 {len(cmp_rows)}개 가운데 여러 구간으로 고른 설정이 <strong>더 좋았던 것은 {better}개, 더 나빴던 것은 {worse}개, 두 방법이 같은 설정을 고른 것은 {same}개</strong>입니다."
                     + (f" 다만 {small}개는 차이가 1%p보다 작아 같다고 봐야 합니다." if small else ""),
                     f"각 방법이 1위로 꼽은 설정의 평가 성적은 검증 구간 하나 {gain(old_first)}, 구간 {k_folds}개 {gain(new_first)}입니다.",
                     f"모델군별로 고른 설정들 가운데 가장 좋았던 평가 성적은 검증 구간 하나 {gain(old_best)}, 구간 {k_folds}개 {gain(float(best_c.gain))}입니다. ‘기준선 + ACI’는 {gain(float(taci.gain))}입니다.",
                 ]) + '</ul><div class="figs">'
                 + fig("h25_cv_compare", "모델군 × 고르는 방법 (평가)", "기준선 대비 Pinball 개선율(%). 같은 줄의 두 칸을 견주어 읽습니다", wide=True)
                 + table(["모델", "검증 구간 하나로 고른 설정", "평가", f"구간 {k_folds}개로 고른 설정", "평가", "차이"], cmp_rows, {2, 4, 5}) + "</div>", wide=True)
    t_limits = tile("cv-limits", "parchment", "한계", "읽을 때 주의할 점", "이 메뉴의 결과를 2번 메뉴보다 조심해서 읽어야 하는 이유입니다.",
                    '<ul class="findings">' + li([
                        "<strong>같은 평가 구간을 두 번째로 본 것입니다.</strong> 2번 메뉴의 평가 결과를 본 뒤에 ‘고르는 방법’을 바꿨으므로, 이 메뉴의 평가 성적은 처음 본 성적만큼 깨끗하지 않습니다. 고르는 규칙은 평가 구간을 다시 보기 전에 정했고, 평가 성적으로 설정을 바꾸지는 않았습니다.",
                        "미리 정한 입력 조합(안정성 선별, deep EDA 조합)은 2024년 5월까지의 자료를 보고 만든 것입니다. 구간 1~4에서는 그 조합의 성적이 실제보다 좋게 보일 수 있습니다. 변수를 하나씩 더해 간 2차 최적화의 조합은 이 문제가 없습니다.",
                        f"구간이 {k_folds}개여도 서로 다른 장세는 몇 번뿐입니다. 고르는 구간 어디에도 평가 구간만큼 크게 출렁인 시기는 없었습니다.",
                        "최종 선택에서 아무 보정 없는 랜덤워크를 뺀 것은 실행 전에 정한 규칙입니다. 이 규칙이 없었다면 최종 선택은 랜덤워크였고, 평가 성적은 지금보다 나빴습니다.",
                        "구간 1의 앞부분은 학습 자료가 600일 남짓이라 모델이 덜 학습된 상태입니다.",
                        "25일 예측은 정답 구간이 24일씩 겹칩니다. 개선율 1~2%의 차이는 우연과 구별하기 어렵습니다.",
                    ]) + "</ul>")
    return {"dates": [], "charts": charts}, hero + t_design + t_folds + t_tune + t_test + t_cmp + t_limits


# ---------------------------------------------------------------- 5 MAPE 평가 (기준선: 이동평균)
def load_mape() -> dict | None:
    """MAPE 재채점(h25_mape.py)과 MAPE 로 다시 고르기(h25_cvm.py)의 결과. 아직 실행하지 않았으면 None."""
    if not (MAPE_DIR / "board.csv").exists():
        return None

    def js(path: Path) -> dict | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    folds, board_cv = MAPE_DIR / "folds.csv", CVDIR / "cvm_board.csv"
    return {"board": pd.read_csv(MAPE_DIR / "board.csv"), "by_h": pd.read_csv(MAPE_DIR / "by_h.csv"),
            "folds": pd.read_csv(folds) if folds.exists() else None, "info": js(MAPE_DIR / "info.json"),
            "sel": js(OUT / "cvm_selected.json"), "tune": js(OUT / "cvm_tune.json"), "board_cv": pd.read_csv(board_cv) if board_cv.exists() else None}


def sg(v: float, dec: int = 1, unit: str = "%") -> str:
    """부호를 붙인 숫자 글자."""
    return f"{float(v):+.{dec}f}{unit}".replace("-", "−")


def mp_name(r) -> str:
    if r.family == "ma":
        return f"이동평균 {int(r.lookback)}일"
    if r.family == "ensemble":
        return "앙상블"
    return "랜덤워크" if r.family == "naive" else FAMILY[r.family]


def mp_set(k: str) -> str:
    k = str(k)
    return ("MAPE 2차 조합" if k.startswith("cvm_") else "Pinball 2차 조합(여러 구간)" if k.startswith("cv_")
            else "Pinball 2차 조합(구간 하나)" if k.startswith("tuned_") else SHORT_SET.get(k, k))


def mp_conf(r) -> str:
    if r.family == "ma":
        return f"최근 {int(r.lookback)}거래일 종가의 평균"
    if r.family == "ensemble":
        return str(r.feature_set)
    if r.family in ("naive", "naive_aci"):
        return "오늘 종가 그대로"
    return "오늘 종가 그대로 (구간만 변동성으로)" if r.family in ("vol", "garch") else f"{mp_set(r.feature_set)} · 입력 {int(r.lookback)}일"


def mp_path(r) -> str:
    """그 설정이 어떤 경로로 평가에 올랐는지."""
    if r.family == "ma":
        return "기준선 (이번에 더함)"
    if r.family == "ensemble":
        return "결합"
    if r.family == "naive_aci":
        return "랜덤워크에 구간 보정만 더한 것"
    out = [f"{k} · {v}" for k, v in (("2번 메뉴", r.role_single), ("3번 메뉴", r.role_cv), ("MAPE로 고름", r.role_mape)) if pd.notna(v)]
    return "<br>".join(out) or "–"


def build_mape(d: dict) -> tuple[dict, str]:
    mp = d["mape"]
    b, by, info = mp["board"], mp["by_h"], mp["info"]
    has_cv = d.get("cv") is not None and b.role_cv.notna().any()
    has_m = mp["sel"] is not None and b.role_mape.notna().any()                  # MAPE 로 다시 고른 결과가 있는가
    role, how, ens_key = (("role_mape", "MAPE로 다시", "MAPE") if has_m else ("role_cv", "3번 메뉴에서 Pinball로", "여러") if has_cv
                          else ("role_single", "2번 메뉴에서 Pinball로", "구간 하나"))
    charts: dict[str, dict] = {}
    ma = b[b.family == "ma"].sort_values("lookback")
    ma_best = ma.sort_values("MAPE").iloc[0]
    naive = b[b.family == "naive"].iloc[0]
    same_mid = ["naive_aci", "vol", "garch"]                                    # 가운데 선이 랜덤워크와 같아 MAPE 도 같은 것
    champs = b[(b[role] == "모델군 최고") & ~b.family.isin(same_mid)].sort_values("MAPE")
    e_all = b[b.family == "ensemble"]
    ens = e_all[e_all.feature_set.str.startswith(ens_key)].iloc[0]
    real = b[~b.family.isin(["ma", "naive", "ensemble"] + same_mid)]             # 가운데 선을 스스로 예측하는 모든 설정
    wcols = [f"vs_ma{n}" for n in info["windows"]]
    show = b.loc[list(champs.index) + [ens.name, naive.name] + list(ma.index)].sort_values("MAPE")
    n_cells = int(info["n_test"]) * HORIZON

    def row_of(key: dict):
        g = b[(b.family == key["model"]) & (b.lookback == key["lookback"]) & (b.feature_set == key["feature_set"])]
        return g.iloc[0] if len(g) else None

    def diff(r) -> str:
        return f"{sg(r.MAPE - naive.MAPE, 2, '%p')} ({sg(r.d_naive_lo, 2, '')} ~ {sg(r.d_naive_hi, 2, '')})"

    # ---- 평가 구간: 순위
    charts["h25_mp_rank"] = {"type": "hbar", "pos": True, "cats": [mp_name(r) for r in show.itertuples()], "v": vals(show.MAPE, 2),
                             "lim": float(np.ceil(show.MAPE.max() / 5) * 5), "dec": 2, "vdec": 2, "tdec": 0, "ref": round(float(ma_best.MAPE), 2),
                             "unit": "%", "tip": "MAPE"}
    models = show[show.family != "ma"]
    charts["h25_mp_gain"] = {"type": "heat", "negRed": True, "labels": [mp_name(r) for r in models.itertuples()],
                             "xlabels": [f"{n}일 대비" for n in info["windows"]], "z": [vals(r[wcols], 1) for _, r in models.iterrows()],
                             "lo": 0.0, "hi": 60.0, "dec": 1, "unit": "%", "row": "", "col": "이동평균 ", "lw": 150}
    rows = []
    for _, r in show.iterrows():
        rows.append([mp_name(r) + (" (기준선)" if r.family == "ma" else " (참고)" if r.family == "naive" and not has_m else ""), mp_conf(r), f"{r.MAPE:.2f}%"]
                    + ["–" if (r.family == "ma" and int(r.lookback) == n) else sg(r[f"vs_ma{n}"]) for n in info["windows"]]
                    + ["–" if r.family == "naive" else diff(r)])
    t_table = table(["모델", "설정", "MAPE"] + [f"MA {n}일 대비" for n in info["windows"]] + ["랜덤워크와의 차이 (90% 구간)"], rows, {2, 3, 4, 5, 6})
    n_all3 = int((champs[wcols] > 0).all(axis=1).sum())
    r_all3, r_sig = int((real[wcols] > 0).all(axis=1).sum()), int((real.d_ma30_hi < 0).sum())
    lose = real[~(real[wcols] > 0).all(axis=1)]
    under = champs[champs.MAPE < naive.MAPE - 1e-9]
    under_sig = int((champs.d_naive_hi < 0).sum())
    n_sig_better, n_sig_worse = int((real.d_naive_hi < 0).sum()), int((real.d_naive_lo > 0).sum())
    best = champs.iloc[0]

    # ---- MAPE 로 다시 고르기
    t_sel, t_cmp, fin_row, fin_txt = "", "", None, ""
    if has_m:
        t_sel, t_cmp, fin_row, fin_txt = mape_select(d, charts, row_of, diff, naive, ens, e_all, same_mid, has_cv)
    elif has_cv:
        fr = row_of(d["cv"]["sel"]["final"])
        fin_txt = (f"3번 메뉴에서 Pinball로 고른 최종 선택({FAMILY[fr.family]})의 MAPE는 {fr.MAPE:.2f}%입니다. 이동평균 3종보다는 좋고, 랜덤워크보다는 {abs(fr.MAPE - naive.MAPE):.2f}%p "
                   + ("나쁩니다." if fr.MAPE > naive.MAPE else "좋습니다."))

    # ---- 예측 기간별
    hs = [1, 3, 5, 10, 15, 20, 25]
    h_rows = b.loc[list(ma.index) + [naive.name] + list(champs.index) + [ens.name]]

    def by_h(r) -> pd.Series:
        g = by[(by.family == r.family) & (by.lookback == r.lookback) & (by.feature_set == r.feature_set)].set_index("h")
        return g.MAPE.reindex(hs)

    hz = {mp_name(r): by_h(r) for _, r in h_rows.iterrows()}
    charts["h25_mp_h"] = {"type": "heat", "labels": list(hz), "xlabels": [f"D+{h}" for h in hs], "z": [vals(v, 1) for v in hz.values()],
                          "lo": 0.0, "hi": float(np.ceil(max(v.max() for v in hz.values()))), "dec": 1, "unit": "%", "row": "", "col": "예측 기간: ", "lw": 170}
    nv_h, mb_h, best_h = hz["랜덤워크"], hz[f"이동평균 {int(ma_best.lookback)}일"], hz[mp_name(best)]

    # ---- 여러 검증 구간
    t_folds = ""
    if mp["folds"] is not None and has_cv:
        t_folds = mape_folds(d, charts, ma, naive, champs, wcols, how, has_m)

    # ---- 평가에 올린 모든 설정
    all_rows = [[mp_name(r), mp_conf(r), mp_path(r), f"{r.MAPE:.2f}%", "–" if (r.family == "ma" and int(r.lookback) == info["windows"][0]) else sg(r[wcols[0]]),
                 "–" if r.family in ["naive"] + same_mid else diff(r)] for _, r in b.iterrows()]

    lead = (f'기준선을 이동평균 {"·".join(str(n) for n in info["windows"])}일로 두고, 가운데 예측선의 오차(MAPE)로 '
            + ("설정을 다시 고르고 채점했습니다. " if has_m else "모든 모델을 다시 채점했습니다. ")
            + "거의 모든 모델이 이동평균보다 정확했습니다. 그러나 ‘오늘 종가 그대로’(랜덤워크)는 이동평균보다 훨씬 정확했고, "
            + ("그것을 뚜렷하게 넘은 모델은 없었습니다." if n_sig_better == 0 else f"그것을 뚜렷하게 넘은 설정은 {len(real)}개 가운데 {n_sig_better}개였습니다."))
    stat2 = (stat(f"{fin_row.MAPE:.2f}%", f"MAPE로 고른 최종 선택의 평가 성적: {'랜덤워크' if fin_row.family == 'naive' else FAMILY[fin_row.family]}") if fin_row is not None
             else stat(f"{best.MAPE:.2f}%", f"MAPE가 가장 낮았던 모델: {FAMILY[best.family]}"))
    stat3 = (stat(f"{best.MAPE:.2f}%", f"고른 모델군 설정 가운데 평가 MAPE가 가장 낮았던 것: {FAMILY[best.family]} (랜덤워크 {naive.MAPE:.2f}%)") if has_m
             else stat(f"{naive.MAPE:.2f}%", "참고: 랜덤워크 (오늘 종가 그대로)"))
    hero = ('<section class="tile light hero" id="top"><div class="inner"><h1>' + ("MAPE로 다시 고르고 채점" if has_m else "MAPE로 다시 채점") + '</h1>'
            f'<p class="lead">{lead}</p>'
            '<p class="cta"><a class="btn-primary" href="#mp-test">평가 결과 보기</a><a class="btn-secondary" href="' + ("#mp-select" if has_m else "#mp-design") + '">' + ("다시 고른 방법" if has_m else "채점 방법") + '</a></p>'
            f'<div class="stats">{stat(f"{ma_best.MAPE:.1f}%", "가장 정확했던 기준선: 이동평균 " + f"{int(ma_best.lookback)}일 (" + ", ".join(f"{int(r.lookback)}일 {r.MAPE:.1f}%" for r in ma.itertuples() if r.lookback != ma_best.lookback) + ")")}'
            f'{stat2}{stat3}'
            f'{stat(f"{r_all3} / {len(real)}", "평가에 올린 설정 가운데 이동평균 3종보다 모두 정확했던 수")}</div></div></section>')
    t_design = tile("mp-design", "parchment", "방법", "기준선과 채점 잣대를 바꿨습니다",
                    "2번·3번 메뉴는 예측 범위 전체의 오차(Pinball)로, 랜덤워크를 기준선으로 채점했습니다. 여기서는 가운데 선 하나의 오차로, 이동평균(MA)을 기준선으로 채점합니다.",
                    '<div class="figs">' + table(["기준선", "예측하는 값", "평가 구간 MAPE", "평균 치우침"],
                                                 [[f"이동평균 {int(r.lookback)}일", f"기준일까지 최근 {int(r.lookback)}거래일 종가의 단순 평균. D+1부터 D+{HORIZON}까지 같은 값",
                                                   f"{r.MAPE:.2f}%", sg(r.bias)] for r in ma.itertuples()]
                                                 + [["랜덤워크 (참고)", f"기준일 종가. D+1부터 D+{HORIZON}까지 같은 값", f"{naive.MAPE:.2f}%", sg(naive.bias)]], {2, 3})
                    + '</div><ul class="findings">' + li([
                        f"<strong>MAPE</strong>는 ‘|예측 − 실제| ÷ 실제’의 평균입니다. 가운데 예측선(50% 선)이 실제 지수에서 평균 몇 % 떨어져 있었는지를 뜻하고, 작을수록 좋습니다. "
                        f"평가 구간의 예측 시점 {info['n_test']}개 × D+1 ~ D+{HORIZON} = {n_cells:,}개 예측의 평균입니다.",
                        "<strong>기준선 대비 개선율</strong>은 ‘1 − 모델의 MAPE ÷ 이동평균의 MAPE’입니다. +면 이동평균보다 정확합니다.",
                        (f"두 가지를 했습니다. 먼저 2번·3번 메뉴에서 Pinball로 골라 평가에 올렸던 설정을 그대로 MAPE로 다시 채점했습니다. 이어서 <strong>고르는 기준도 MAPE로 바꿔 설정을 다시 골랐습니다</strong>(다음 칸). "
                         f"아래 성적표의 대표 줄은 MAPE로 다시 고른 설정이고, 맨 아래 ‘전체’ 표에는 평가에 올린 설정 {len(real)}개가 모두 있습니다." if has_m else
                         f"모델은 다시 돌리지도, 다시 고르지도 않았습니다. 2번·3번 메뉴에서 평가에 올린 설정 {len(real)}개의 저장된 예측을 그대로 다시 채점했습니다. <strong>설정을 고른 기준은 여전히 Pinball입니다.</strong>"),
                        "이동평균은 견주는 기준으로만 쓰고 앙상블에는 넣지 않았습니다. 그래서 2번·3번 메뉴의 숫자는 바뀌지 않았습니다.",
                        "랜덤워크를 함께 둔 까닭은, 이동평균을 이긴 것이 모델의 실력인지 단지 ‘오늘 종가에서 출발한 덕’인지를 가르려면 필요하기 때문입니다. "
                        "EWMA·GARCH 변동성 모델과 ‘기준선 + ACI’는 가운데 선이 랜덤워크와 같아서 MAPE도 똑같습니다. MAPE는 예측 범위를 보지 않습니다.",
                        "<strong>평균 치우침</strong>은 부호를 살린 오차의 평균입니다. −면 실제보다 낮게 예측했다는 뜻입니다. 이동평균은 지난 종가의 평균이라, 지수가 오르는 시기에는 늘 실제보다 낮습니다.",
                        f"<strong>랜덤워크와의 차이의 90% 구간</strong>은 연속한 {info['block']}거래일을 통째로 다시 뽑는 방법(블록 부트스트랩)으로 구했습니다. 이 구간이 0을 포함하면 우연과 구별되지 않는 차이입니다.",
                    ]) + "</ul>")
    t_test = tile("mp-test", "dark", "평가", "이동평균 대비 성적",
                  f"{how} 모델군마다 하나씩 고른 설정의 평가 구간 MAPE입니다. 평가 구간은 2번·3번 메뉴와 같습니다.",
                  '<ul class="findings">' + li([
                      "<strong>이동평균 기준선의 MAPE는 " + ", ".join(f"{int(r.lookback)}일 {r.MAPE:.1f}%" for r in ma.itertuples()) + "입니다.</strong> 기간이 길수록 나빴습니다. "
                      "평가 구간은 지수가 크게 오른 시기라, 지난 종가의 평균은 실제보다 평균 " + ", ".join(f"{abs(r.bias):.1f}%" for r in ma.itertuples()) + " 낮았습니다.",
                      f"<strong>고른 {len(champs)}개 설정 가운데 {n_all3}개가 이동평균 3종보다 모두 정확했습니다.</strong> 가장 좋았던 {FAMILY[best.family]}({mp_conf(best)})의 MAPE는 {best.MAPE:.2f}%로, "
                      + ", ".join(f"이동평균 {n}일 대비 {sg(best[f'vs_ma{n}'])}" for n in info["windows"]) + "입니다.",
                      f"<strong>그런데 랜덤워크의 MAPE도 {naive.MAPE:.2f}%입니다.</strong> 이동평균 {int(ma_best.lookback)}일 대비 {sg(naive[f'vs_ma{int(ma_best.lookback)}'])}이고, 모델을 전혀 쓰지 않은 값입니다. "
                      "이동평균을 이긴 폭의 거의 전부는 ‘오늘 종가에서 출발했다’는 데서 나옵니다.",
                      (f"고른 설정 가운데 랜덤워크보다 MAPE가 낮았던 것은 {len(under)}개({', '.join(f'{FAMILY[r.family]} {r.MAPE:.2f}%' for r in under.itertuples())})입니다. "
                       + (f"그 가운데 차이가 우연의 범위를 벗어난 것은 {under_sig}개입니다." if under_sig else
                          f"가장 큰 차이도 {naive.MAPE - under.iloc[0].MAPE:.2f}%p이고 90% 구간({sg(under.iloc[0].d_naive_lo, 2, '')} ~ {sg(under.iloc[0].d_naive_hi, 2, '%p')})이 0을 포함합니다. 우연과 구별되지 않습니다.")
                       if len(under) else "고른 설정 가운데 랜덤워크보다 MAPE가 낮았던 것은 없습니다."),
                      fin_txt,
                      f"앙상블의 MAPE는 {ens.MAPE:.2f}%입니다.",
                      "MAPE 순위는 Pinball 순위와 다릅니다. MAPE는 가운데 선만 보기 때문에, 예측 범위를 잘 잡아서 성적이 좋았던 설정은 여기서 앞서지 못합니다.",
                  ]) + '</ul><div class="figs">'
                  + fig("h25_mp_rank", "평가 구간: MAPE (%)", f"왼쪽일수록 정확. 점선은 가장 정확했던 기준선(이동평균 {int(ma_best.lookback)}일)")
                  + fig("h25_mp_gain", "이동평균 대비 MAPE 개선율", "개선율(%). 파란색은 그 이동평균보다 정확") + t_table + "</div>", wide=True)
    t_h = tile("mp-horizon", "light", "예측 기간별", "가까운 날에서 차이가 가장 큽니다",
               f"D+1부터 D+{HORIZON}까지, 예측 기간별 MAPE입니다.",
               '<ul class="findings">' + li([
                   f"<strong>내일(D+1) 예측에서 랜덤워크의 MAPE는 {nv_h[1]:.1f}%, 이동평균 {int(ma_best.lookback)}일은 {mb_h[1]:.1f}%입니다.</strong> "
                   "이동평균은 예측을 시작하는 순간부터 이미 오늘 종가에서 떨어져 있습니다.",
                   f"D+{HORIZON}에서는 랜덤워크 {nv_h[HORIZON]:.1f}%, 이동평균 {int(ma_best.lookback)}일 {mb_h[HORIZON]:.1f}%입니다. 먼 날일수록 모두 나빠지고 격차는 줄어들지만, 순서는 바뀌지 않았습니다.",
                   f"고른 설정 가운데 MAPE가 가장 낮았던 {FAMILY[best.family]}의 MAPE는 D+1 {best_h[1]:.1f}%, D+10 {best_h[10]:.1f}%, D+{HORIZON} {best_h[HORIZON]:.1f}%로 랜덤워크와 거의 겹칩니다.",
                   "색이 진할수록 오차가 큽니다.",
               ]) + '</ul><div class="figs">' + fig("h25_mp_h", "모델 × 예측 기간: MAPE (%)", "평가 구간. 색이 진할수록 오차가 큼", wide=True) + "</div>", wide=True)
    t_all = tile("mp-all", "light", "전체", "평가에 올린 모든 설정",
                 "2번·3번 메뉴와 이 메뉴에서 평가 구간에 올린 설정 전부와 기준선을 MAPE가 낮은 순서로 늘어놓았습니다.",
                 '<ul class="findings">' + li([
                     f"가운데 선을 스스로 예측하는 설정 {len(real)}개 가운데 <strong>이동평균 3종보다 모두 정확했던 것은 {r_all3}개</strong>입니다."
                     + (f" 그러지 못한 것은 {', '.join(f'{FAMILY[r.family]}({mp_conf(r)}) {r.MAPE:.2f}%' for r in lose.itertuples())}입니다." if len(lose) else ""),
                     f"이동평균 {info['windows'][0]}일과의 차이가 우연의 범위를 벗어난(90% 구간이 0 아래) 설정은 {r_sig}개입니다.",
                     f"<strong>랜덤워크보다 뚜렷하게 정확했던 설정은 {n_sig_better}개, 뚜렷하게 나빴던 설정은 {n_sig_worse}개입니다.</strong> 나머지 {len(real) - n_sig_better - n_sig_worse}개는 우연과 구별되지 않습니다.",
                     "‘뽑힌 경로’는 그 설정이 어느 단계에서 어떤 까닭으로 평가에 올랐는지입니다. ‘견줌’은 고른 설정과 비교하려고 함께 올린 것입니다.",
                 ]) + '</ul><div class="figs">'
                 + table(["모델", "설정", "뽑힌 경로", "MAPE", f"MA {info['windows'][0]}일 대비", "랜덤워크와의 차이 (90% 구간)"], all_rows, {3, 4, 5}) + "</div>", wide=True)
    t_limits = tile("mp-limits", "parchment", "한계", "읽을 때 주의할 점", "MAPE와 이동평균 기준선으로 본 결과를 읽을 때 알아 둘 점입니다.",
                    '<ul class="findings">' + li([
                        "<strong>이동평균은 이기기 쉬운 기준선입니다.</strong> 주가지수처럼 하루하루 쌓여 가는 값은 ‘오늘 값’이 ‘지난 값들의 평균’보다 내일에 더 가깝습니다. 이동평균을 크게 이겼다는 것만으로는 모델에 예측력이 있다고 말할 수 없습니다. 랜덤워크 줄을 함께 봐야 합니다.",
                        "<strong>MAPE는 가운데 선만 봅니다.</strong> 예측 범위가 알맞은지, 실제값이 그 안에 들어왔는지는 전혀 반영하지 않습니다. 이 실험에서 모델들이 기준선보다 나았던 부분은 예측 범위였고, 그것은 2번·3번 메뉴의 Pinball과 구간 적중률에 나타납니다.",
                        ("<strong>평가 구간의 MAPE를 한 번 본 뒤에 고르는 기준을 바꿨습니다.</strong> 그래서 규칙과 문턱은 3번 메뉴와 똑같이 두고 점수만 바꿨고, 평가 성적을 보고 설정을 바꾸지는 않았습니다. 그래도 이 메뉴의 평가 성적은 처음 본 성적만큼 깨끗하지 않습니다." if has_m else
                         "설정은 Pinball로 골랐습니다. MAPE로 골랐다면 다른 설정이 뽑혔을 수 있습니다. 다만 평가 구간의 MAPE를 보고 고르면 그 성적은 실제보다 좋게 보이므로, 다시 고르려면 검증 구간에서 해야 합니다."),
                        ("미리 정한 입력 조합(안정성 선별, deep EDA 조합)은 2024년 5월까지의 자료를 보고 만든 것입니다. 검증 구간 1 ~ 4에서는 그 조합의 성적이 실제보다 좋게 보일 수 있습니다." if has_m
                         else "같은 평가 구간을 세 번째로 본 것입니다. 이번에는 설정을 바꾸지 않고 채점 잣대만 바꿨습니다."),
                        f"평가 구간은 {info['n_test']}거래일, 지수가 크게 오른 한 시기입니다. 이동평균의 성적이 특히 나빴던 것은 이 장세의 영향이 큽니다."
                        + (" 다른 시기의 결과는 위의 ‘다른 시기’ 칸에 있습니다." if t_folds else ""),
                        f"{HORIZON}일 예측은 정답 구간이 {HORIZON - 1}일씩 겹칩니다. {info['n_test']}개 예측이라도 서로 다른 정보는 열 개 남짓입니다. MAPE 0.1 ~ 0.3%p의 차이로 순위를 매기면 안 됩니다.",
                    ]) + "</ul>")
    return {"dates": [], "charts": charts}, hero + t_design + t_sel + t_test + t_cmp + t_h + t_folds + t_all + t_limits


def mape_select(d: dict, charts: dict, row_of, diff, naive, ens, e_all, same_mid: list[str], has_cv: bool) -> tuple[str, str, object, str]:
    """‘MAPE 로 다시 고르기’ 칸과 ‘고르는 기준 비교’ 칸. (다시 고르기 칸, 비교 칸, 최종 선택의 평가 성적 줄, 평가 칸에 넣을 문장)"""
    mp = d["mape"]
    b, sel, bc, tn = mp["board"], mp["sel"], mp["board_cv"], mp["tune"] or {"results": []}
    k_folds = len(sel["naive"]["rels"])
    fin = sel["final"]
    fin_is_rw = fin["model"] == "naive"
    fin_row = naive if fin_is_rw else row_of(fin)
    fin_name = "랜덤워크" if fin_is_rw else f"{FAMILY[fin['model']]}({mp_conf(fin_row)})"
    first = bc[(bc.source == "1차") & ~bc.family.isin(["naive", "vol", "garch"])]       # 미리 정한 후보 가운데 가운데 선을 스스로 예측하는 것
    nv_cv = sel["naive"]["cv_mean"]
    n1_mean, n1_all, n1_ma = int((first.cv_mean < nv_cv - 1e-12).sum()), int((first.wins_naive == k_folds).sum()), int((first.wins_ma == k_folds).sum())
    ma_cv = bc[bc.family == "ma"].sort_values("lookback")
    pin_feats = {r["family"]: r["features"] for r in ((d.get("cv") or {}).get("tune") or {"results": []})["results"]}
    tune_rows, steps, n_changed, n_under_rw, new_vars, overlap = [], [], 0, 0, 0, 0
    for res in tn["results"]:
        fam, e = res["family"], res["experiment"]
        hp = e.get("kwargs", {})
        changed = res["tuned_mean"] < res["first_mean"] - 1e-9
        n_changed += changed
        n_under_rw += changed and res["tuned_mean"] < nv_cv - 1e-12
        new_vars += len(res["features"])
        overlap += len(set(res["features"]) & set(pin_feats.get(fam, [])))
        setting = f"입력 {e['lookback']}일" + (f" · 표본 {e['max_samples']}" if e.get("max_samples") else "") + (
            f"<br>잎 {hp['params']['num_leaves']} · 학습률 {hp['params']['learning_rate']} · 반복 {hp['rounds']}" if hp else "")
        t1 = row_of({"model": fam, "lookback": res["first_lookback"], "feature_set": res["first_set"]})
        t2 = row_of(e) if changed else t1
        if changed and t1 is not None and t2 is not None:
            steps.append((FAMILY[fam], float(t1.MAPE), float(t2.MAPE)))
        m1 = f"{t1.MAPE:.2f}%" if t1 is not None else "–"
        tune_rows.append([FAMILY[fam], f"{res['first_mean']:.3f}" + (f" → {res['tuned_mean']:.3f}" if changed else " (그대로)"), " → ".join(res["features"]) or "받아들인 변수 없음",
                          " → ".join(pin_feats.get(fam, [])) or "–", setting if changed else f"입력 {res['first_lookback']}일",
                          m1 + ((" → " + (f"{t2.MAPE:.2f}%" if t2 is not None else "–")) if changed else " (그대로)")])
    n_runs = sum(sum(p["n_tried"] for p in r["path"]) + len(r["lookbacks"]) + len(r["samples"]) + len(r["grid"]) + 1 for r in tn["results"])
    better_t = sum(b2 < a2 for _, a2, b2 in steps)
    t_sel = tile("mp-select", "light", "다시 고르기", "고르는 기준도 MAPE로 바꿨습니다",
                 f"3번 메뉴와 같은 {k_folds}개 검증 구간(2020 ~ 2025년)에서, 점수만 Pinball에서 MAPE로 바꿔 설정을 다시 골랐습니다.",
                 '<ul class="findings">' + li([
                     f"<strong>점수</strong>는 구간마다 구한 ‘그 설정의 MAPE ÷ 같은 구간 이동평균 30일의 MAPE’의 {k_folds}개 평균입니다. 1보다 작으면 이동평균 30일보다 정확합니다. "
                     "나누는 값은 한 구간 안에서 모든 설정에 똑같아서, 크게 출렁인 구간 하나가 점수를 좌우하지 않게 하는 역할만 합니다.",
                     "모델군마다 점수가 가장 낮은 설정을 하나씩 고르고, 전체에서 가장 낮은 것을 <strong>최종 선택</strong>으로 삼았습니다. 이동평균(기준선)과 앙상블은 고르는 대상에서 뺐습니다. "
                     "랜덤워크는 이제 기준선이 아니므로 고를 수 있는 후보에 넣었습니다. 이 규칙은 평가 구간을 다시 보기 전에 정했습니다.",
                     f"<strong>미리 정한 후보 {len(first)}개 가운데 구간 평균이 랜덤워크보다 좋았던 것은 {n1_mean}개입니다.</strong> {k_folds}개 구간 모두에서 랜덤워크를 이긴 것은 {n1_all}개입니다. "
                     f"이동평균 3종을 {k_folds}개 구간 모두에서 이긴 것은 {n1_ma}개입니다. 점수는 랜덤워크 {nv_cv:.3f}, "
                     + ", ".join(f"이동평균 {int(r.lookback)}일 {r.cv_mean:.3f}" for r in ma_cv.itertuples()) + "입니다.",
                     (f"<strong>2차 최적화</strong>는 3번 메뉴와 같은 절차(변수 더해 가기 → 입력 기간 → 학습 표본 수 → LightGBM 설정값)와 같은 문턱(평균이 {tn['min_gain'] * 100:.1f}% 넘게, "
                      f"{k_folds}개 구간 가운데 {tn['min_folds']}개 이상에서 좋아질 때만 받아들임)을 썼습니다. 모델 {len(tn['results'])}종에 {n_runs:,}가지 설정을 견주었고, "
                      "그중 3번 메뉴에서 이미 돌려 둔 것은 저장된 예측을 다시 썼습니다." if tn["results"] else ""),
                     (f"모델 {len(tn['results'])}종 가운데 {n_changed}종이 1차 최고 설정보다 좋아졌고, 받아들인 변수는 모두 {new_vars}개입니다. "
                      + (f"Pinball로 골랐을 때 받아들인 변수와 겹치는 것은 {overlap}개입니다. " if pin_feats else "")
                      + (f"<strong>2차 최적화 뒤에 구간 평균이 랜덤워크보다 좋아진 모델은 {n_under_rw}종입니다.</strong>" if n_changed else "") if tn["results"] else ""),
                     (f"평가 구간에서는 설정이 바뀐 {len(steps)}종 가운데 {better_t}종의 MAPE가 1차 설정보다 낮았습니다(" + ", ".join(f"{n} {a2:.2f}% → {b2:.2f}%" for n, a2, b2 in steps) + ")." if steps else ""),
                     f"<strong>최종 선택은 {fin_name}입니다.</strong> 구간 평균 점수 {fin['cv_mean']:.3f}(랜덤워크 {nv_cv:.3f}), 구간 평균 MAPE {fin['mape_mean']:.2f}%(랜덤워크 {sel['naive']['mape_mean']:.2f}%)입니다."
                     + (" 검증 구간에서 어떤 모델도 ‘오늘 종가 그대로’보다 낫지 않았다는 뜻입니다." if fin_is_rw else ""),
                     "표의 점수는 이동평균 30일을 1로 둔 MAPE입니다. 작을수록 좋습니다. 화살표 왼쪽이 1차 최고 설정, 오른쪽이 2차 최적화 뒤입니다. ‘더한 변수 (Pinball 기준)’은 3번 메뉴에서 받아들였던 변수로, 견주어 보려고 함께 적었습니다.",
                 ]) + '</ul><div class="figs">'
                 + (table(["모델", "검증 점수", "더한 변수 (MAPE 기준)", "더한 변수 (Pinball 기준)", "고른 설정", "평가 MAPE"],
                          tune_rows, {1, 5}) if tune_rows else "") + "</div>", wide=True)
    fin_txt = (f"<strong>최종 선택 {fin_name}의 평가 구간 MAPE는 {fin_row.MAPE:.2f}%입니다.</strong> "
               + ("" if fin_is_rw else f"랜덤워크({naive.MAPE:.2f}%)와의 차이는 {diff(fin_row)}입니다. "
                  + ("90% 구간이 0을 포함해 우연과 구별되지 않습니다." if fin_row.d_naive_lo < 0 < fin_row.d_naive_hi
                     else "랜덤워크보다 뚜렷하게 정확했습니다." if fin_row.d_naive_hi < 0 else "랜덤워크보다 뚜렷하게 나빴습니다.")))
    t_cmp = ""
    if has_cv:   # 고르는 기준 비교: Pinball 로 고른 설정과 MAPE 로 고른 설정 (같은 평가 구간)
        old = b[b.role_cv == "모델군 최고"]
        cmp_rows, cmp_z, cmp_labels, better, worse, same, gap = [], [], [], 0, 0, 0, None
        cv_of = {(x["model"], int(x["lookback"]), x["feature_set"]): x["mape_mean"] for x in sel["experiments"]}
        for r in b[b.role_mape == "모델군 최고"].sort_values("MAPE").itertuples():
            o = old[old.family == r.family]
            if not len(o) or r.family in same_mid:
                continue
            o = o.iloc[0]
            is_same = (int(o.lookback) == int(r.lookback)) and (o.feature_set == r.feature_set)
            dv = float(r.MAPE - o.MAPE)
            same += is_same
            better += (not is_same) and dv < 0
            worse += (not is_same) and dv > 0
            if not is_same and (gap is None or abs(dv) > abs(gap[1])):
                gap = (r, dv)
            cmp_labels.append(FAMILY[r.family])
            cmp_z.append([round(float(o.vs_naive), 1), round(float(r.vs_naive), 1)])
            cmp_rows.append([FAMILY[r.family], mp_conf(o), f"{o.MAPE:.2f}%", mp_conf(r), f"{r.MAPE:.2f}%", "같은 설정" if is_same else sg(dv, 2, "%p")])
        charts["h25_mp_compare"] = {"type": "heat", "negRed": True, "labels": cmp_labels, "xlabels": ["Pinball로 고름", "MAPE로 고름"], "z": cmp_z,
                                    "lo": 0.0, "hi": 20.0, "dec": 1, "unit": "%", "row": "모델: ", "col": "", "lw": 190}
        e_old = e_all[e_all.feature_set.str.startswith("여러")]
        t_cmp = tile("mp-compare", "parchment", "고르는 기준 비교", "Pinball로 고른 것과 MAPE로 고른 것",
                     "같은 모델군에서 두 기준이 고른 설정을 같은 평가 구간의 MAPE로 견주었습니다.",
                     '<ul class="findings">' + li([
                         f"모델군 {len(cmp_rows)}개 가운데 MAPE로 고른 설정의 평가 MAPE가 <strong>더 낮았던 것은 {better}개, 더 높았던 것은 {worse}개, 두 기준이 같은 설정을 고른 것은 {same}개</strong>입니다.",
                         (f"앙상블의 MAPE는 Pinball로 고른 설정들의 결합 {e_old.iloc[0].MAPE:.2f}%, MAPE로 고른 설정들의 결합 {ens.MAPE:.2f}%입니다." if len(e_old) else ""),
                         (f"차이가 가장 컸던 것은 {FAMILY[gap[0].family]}입니다({sg(gap[1], 2, '%p')}). MAPE로 고른 설정은 검증 구간 평균 MAPE가 "
                          f"{cv_of[(gap[0].family, int(gap[0].lookback), gap[0].feature_set)]:.2f}%(랜덤워크 {sel['naive']['mape_mean']:.2f}%)였는데, 평가 구간에서는 {gap[0].MAPE:.2f}%"
                          f"(랜덤워크 {naive.MAPE:.2f}%)였습니다. 검증 구간에서 좋았던 설정이 다음 시기에도 좋다는 보장은 없습니다."
                          if gap is not None and abs(gap[1]) >= 1.0 and (gap[0].family, int(gap[0].lookback), gap[0].feature_set) in cv_of else ""),
                         "색 지도의 숫자는 랜덤워크 대비 MAPE 개선율입니다. 파란색은 랜덤워크보다 정확했고 빨간색은 나빴습니다.",
                         "0.1 ~ 0.3%p의 차이는 우연과 구별되지 않습니다. 대부분의 모델군에서는 어느 기준으로 골랐는지보다 그 시기의 장세가 MAPE를 훨씬 크게 좌우했습니다.",
                     ]) + '</ul><div class="figs">'
                     + fig("h25_mp_compare", "모델군 × 고르는 기준 (평가)", "랜덤워크 대비 MAPE 개선율(%). 같은 줄의 두 칸을 견주어 읽습니다", wide=True)
                     + table(["모델", "Pinball로 고른 설정 (3번 메뉴)", "평가 MAPE", "MAPE로 고른 설정", "평가 MAPE", "차이"], cmp_rows, {2, 4, 5}) + "</div>", wide=True)
    return t_sel, t_cmp, fin_row, fin_txt


def mape_folds(d: dict, charts: dict, ma, naive, champs, wcols: list[str], how: str, has_m: bool) -> str:
    """‘다른 시기’ 칸: 여러 검증 구간과 평가 구간의 MAPE 를 나란히."""
    mp = d["mape"]
    b, f = mp["board"], mp["folds"]
    k_folds = int(f.fold.max())
    wide = f.pivot_table(index=KEYS, columns="fold", values="MAPE")
    fl = d["cv"]["folds"]["folds"]

    def fold_row(r) -> np.ndarray:
        return wide.loc[(r.family, int(r.lookback), r.feature_set)].to_numpy(float)

    base30, f_naive = fold_row(ma.iloc[0]), fold_row(naive)
    f_rows = b.loc[list(champs.index) + [naive.name] + list(ma.index[1:])]
    z = [[round(float(x), 1) for x in (1 - fold_row(r) / base30) * 100] + [round(float(r[wcols[0]]), 1)] for _, r in f_rows.iterrows()]
    xl = [f"구간 {x['fold']} ({x['first'][:4]}~{x['last'][2:4]})" for x in fl] + ["평가 구간"]
    charts["h25_mp_folds"] = {"type": "heat", "negRed": True, "labels": [mp_name(r) for r in f_rows.itertuples()], "xlabels": xl, "z": z,
                              "lo": 0.0, "hi": 50.0, "dec": 1, "unit": "%", "row": "", "col": "", "lw": 170}
    raw_rows = [[mp_name(r) + (" (기준선)" if r.family == "ma" else "")] + [f"{x:.2f}%" for x in fold_row(r)] + [f"{fold_row(r).mean():.2f}%", f"{r.MAPE:.2f}%"]
                for _, r in b.loc[list(ma.index) + [naive.name] + list(champs.index)].iterrows()]
    ma_folds = np.stack([fold_row(r) for _, r in ma.iterrows()])
    naive_wins = int((f_naive < ma_folds.min(axis=0)).sum())
    c_all = int(sum(bool((fold_row(r) < ma_folds.min(axis=0)).all()) for _, r in champs.iterrows()))
    c_naive = [(mp_name(r), float(f_naive.mean() - fold_row(r).mean()), float(r.MAPE - naive.MAPE)) for _, r in champs.iterrows() if fold_row(r).mean() < f_naive.mean() - 1e-9]
    n_order = int((np.diff(ma_folds, axis=0) > 0).all(axis=0).sum())
    gaps = (1 - f_naive / base30) * 100                                          # 구간별: 랜덤워크가 이동평균 30일보다 정확했던 정도
    k_min = int(np.argmin(gaps))
    return tile("mp-folds", "parchment", "다른 시기", f"2020 ~ 2025년의 {k_folds}개 구간에서는 어땠나",
                ("설정을 고르는 데 쓴 검증 구간과, 고르는 데 쓰지 않은 평가 구간의 MAPE를 나란히 놓았습니다." if has_m
                 else "평가 구간 한 곳의 결과가 우연인지 보려고, 3번 메뉴에서 쓴 검증 구간에서도 같은 방법으로 채점했습니다."),
                '<ul class="findings">' + li([
                    f"<strong>{k_folds}개 구간 가운데 {naive_wins}개에서 랜덤워크가 이동평균 3종보다 모두 정확했습니다.</strong> 구간 평균 MAPE는 랜덤워크 {f_naive.mean():.2f}%, "
                    + ", ".join(f"이동평균 {int(r.lookback)}일 {fold_row(r).mean():.2f}%" for _, r in ma.iterrows()) + "입니다.",
                    f"이동평균끼리는 {k_folds}개 구간 가운데 {n_order}개에서 기간이 짧을수록 정확했습니다. 오래된 종가를 많이 섞을수록 지금 수준에서 멀어지기 때문입니다.",
                    f"{how} 고른 모델군 설정 {len(champs)}개 가운데 {k_folds}개 구간 모두에서 이동평균 3종보다 정확했던 것은 {c_all}개입니다.",
                    (f"<strong>검증 구간의 평균 MAPE가 랜덤워크보다 낮았던 것은 {len(c_naive)}개입니다</strong>(" + ", ".join(f"{n} {g2:.2f}%p" for n, g2, _ in c_naive) + "). "
                     f"그 {len(c_naive)}개 가운데 평가 구간에서도 랜덤워크보다 MAPE가 낮았던 것은 {sum(t2 < 0 for _, _, t2 in c_naive)}개입니다. "
                     "검증 구간의 성적은 바로 그 구간들을 보고 고른 결과라 실제보다 좋게 보입니다." if c_naive
                     else "검증 구간의 평균 MAPE가 랜덤워크보다 낮았던 설정은 없습니다."),
                    f"랜덤워크와 이동평균 30일의 격차는 장세에 따라 달랐습니다. 가장 작았던 구간 {fl[k_min]['fold']}(구간 동안 지수 {gain(fl[k_min]['index_change'])})에서는 {gaps[k_min]:.0f}%였고, "
                    f"평가 구간(지수 {gain(d['cv']['test_fold']['index_change'])})에서는 {naive[wcols[0]]:.0f}%였습니다. 지수가 한쪽으로 크게 움직인 구간일수록 격차가 대체로 컸습니다.",
                    f"MAPE의 크기 자체는 시기에 따라 크게 다릅니다. 조용했던 구간에서는 2 ~ 5%였고, 크게 출렁인 평가 구간에서는 {naive.MAPE:.1f}% 이상입니다. 서로 다른 시기의 MAPE를 직접 견주면 안 됩니다.",
                    "색 지도는 이동평균 30일을 기준으로 한 MAPE 개선율입니다. 파란색은 이동평균 30일보다 정확했고 빨간색은 나빴습니다.",
                ]) + '</ul><div class="figs">'
                + fig("h25_mp_folds", "구간별: 이동평균 30일 대비 MAPE 개선율", "개선율(%). 맨 오른쪽은 평가 구간", wide=True)
                + table(["모델"] + [f"구간 {x['fold']}" for x in fl] + ["구간 평균", "평가 구간"], raw_rows, set(range(1, k_folds + 3))) + "</div>", wide=True)


# ---------------------------------------------------------------- 4 실사례
def build_cases(d: dict) -> tuple[dict, str]:
    # 실사례(11월 이후)는 평가 구간(정답이 10월 30일까지)보다 뒤입니다. 그래서 평가 구간의 성적으로 골라도 미래 정보를 쓰는 것이 아닙니다.
    # 검증 1위 설정은 평가 구간에서 무너졌으므로, 실제로 쓴다면 고를 설정(평가 구간 Pinball 1위)을 씁니다.
    top = d["tboard"][~d["tboard"].family.isin(NOT_MODEL)].sort_values("Pinball").iloc[0]
    data, body = build_case("full", ROOT / "configs" / "experiment_h25_test.yaml", (top.family, int(top.lookback), top.feature_set))
    body = (body.replace("3번 메뉴에서 고른 1위 모델", "2번 메뉴의 평가 구간에서 Pinball이 가장 좋았던 설정").replace("3번 메뉴에서 본 것처럼", "2번 메뉴에서 본 것처럼")
            .replace(f", {top.feature_set})", f", {set_name(top.feature_set)} 조합)"))
    return data, body


CASE_FOOTER = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>2번 메뉴의 평가 구간(정답이 2026-10-30까지)에서 Pinball이 가장 좋았던 설정을 썼습니다. 검증 1위 설정은 평가 구간에서 기준선보다 나빴기 때문입니다. 11월 이후 자료는 모델을 고르는 데 쓰지 않았습니다.</li>
    <li>기준일은 11월 이후 매주 월요일 장 마감 시점입니다. 그날 종가까지의 자료로 D+1부터 D+{HORIZON}까지 한꺼번에 예측했습니다.</li>
    <li>실제 지수는 자료의 마지막 날(2026-12-11)까지만 있습니다. 그 뒤는 예측만 표시했습니다.</li>
  </ul>
  {LEGAL}'''


def footer(extra: str) -> str:
    return f'''  <h3>자료와 방법</h3>
  <ul>
    <li>입력 후보: 기존 11개와 deep EDA 변수 27개 (<code>(자료 폴더)/processed/eda_deep/candidates_daily.csv</code>). 자료는 2026-12-11까지입니다.</li>
    {extra}
    <li>다시 실행: <code>backend/kospi_forecast_agent</code> 에서 <code>python h25_config.py</code>, <code>python h25_run.py valid</code>, <code>select</code>, <code>test</code> 순서. 3번 메뉴는 <code>python h25_cv.py run</code>, <code>tune</code>, <code>select</code>, <code>test</code> 순서.</li>
  </ul>
  {LEGAL}'''
