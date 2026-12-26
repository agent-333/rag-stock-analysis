"""NASDAQ 25거래일 예측의 설정과 입력 변수 조합을 만듭니다 (KOSPI 25일 예측 h25 와 같은 틀).

  python nasdaq_config.py

만드는 것
- DATA_DIR/processed/nasdaq_fc/kr_sameday.csv : 같은 날 낮에 끝난 KOSPI 의 수익률 (미국 거래일 기준)
- configs/experiment_nasdaq_h25.yaml          : 예측 시점 = 준비 40 + 검증 250 + 사이 25 + 평가 250 + 평가 뒤(자료의 끝까지)
- configs/nasdaq_h25_feature_sets.json        : 입력 조합 (검증 구간보다 앞선 자료만으로 정함)
- outputs_nasdaq_h25/feature_selection.csv    : 후보 변수의 선별 통계

KOSPI 와 같은 점: 예측 대상(D+1 ~ D+25 누적 수익률의 분위수), 모델 종류, 재학습 주기, 학습 표본 수, 구간 보정(ACI), 평가 구간(정답이 2026-10-31 까지인 250거래일).
다른 점: 기준일이 미국 거래일입니다. 입력 후보는 미국 시장 변수이고, 여기에 deep EDA 변수와 '같은 날 KOSPI 수익률'을 더했습니다.

미래 정보 차단
- 미국 시장 변수: 기준일 t 의 미국 장 마감 값. 예측은 그 마감 뒤에 합니다.
- deep EDA 변수: 한국 날짜 t 의 09:00(한국 시각) 이전 값. 미국 날짜 t 의 장 마감보다 앞섭니다.
- 같은 날 KOSPI 수익률: 한국 장은 한국 시각 15:30 에 끝나고, 이는 같은 날짜 미국 장이 열리기도 전입니다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import h25_config  # noqa: E402

SOURCE = "processed:nasdaq_daily_2016_2026.csv"
KR_FILE = "processed:nasdaq_fc/kr_sameday.csv"
CONFIG = ROOT / "configs" / "experiment_nasdaq_h25.yaml"
SETS_FILE = ROOT / "configs" / "nasdaq_h25_feature_sets.json"
OUT = ROOT / "outputs_nasdaq_h25"
N_VALID, N_TEST, WARMUP = 250, 250, 40
TARGET = "nasdaq_ret"
# 미국 시장 자료(us_market.py 가 만든 하루 단위 표)에서 쓰는 후보: 이름 -> (원본 열, 설명)
US = {
    "rut_ret": ("rut_ret", "러셀 2000 수익률"), "spx_ret": ("spx_ret", "S&P 500 수익률"), "dji_ret": ("dji_ret", "다우 수익률"),
    "sox_ret": ("sox_ret", "필라델피아 반도체 수익률"), "vix_chg": ("vix_chg", "VIX 변화율"), "vix_dev": ("vix_dev", "VIX (평균 대비)"),
    "dgs10_chg": ("dgs10_chg", "10년 금리 변화"), "dgs2_chg": ("dgs2_chg", "2년 금리 변화"), "baa_chg": ("baa_chg", "Baa 스프레드 변화"),
    "dxy_ret": ("dxy_ret", "달러 인덱스 수익률"), "gold_ret": ("gold_ret", "금 수익률"), "copper_ret": ("copper_ret", "구리 수익률"),
    "wti_ret": ("wti_ret", "유가 수익률"), "rut_rel": ("rut_rel", "러셀 2000 상대 강도"), "sox_rel": ("sox_rel", "반도체 상대 강도"),
    "adv_ratio": ("adv_ratio", "오른 종목 비율"), "t10y2y": ("t10y2y", "장단기 금리차"), "baa10y": ("baa10y", "Baa 스프레드 수준"),
    "t10yie": ("t10yie", "기대인플레이션 수준"), "range": ("range", "하루 변동 폭"), "vol5": ("vol5", "최근 5일 변동성"),
}
BASE7 = [TARGET, "rut_ret", "vix_chg", "dgs10_chg", "baa_chg", "dxy_ret", "gold_ret"]   # 예전 NASDAQ 실험(10거래일)의 입력 7개
SET_LABELS = {"t0": "변수 없음 (지수 수익률만)", "base7": "예전 NASDAQ 실험의 7개", "stable": "안정성 선별 (전체 후보에서)"}


def prepare_kr() -> None:
    """미국 거래일 t 에, 그날까지(같은 날 포함) 끝난 KOSPI 종가의 로그 차이를 붙인 표를 만듭니다."""
    from src.data.loader import processed_file

    us = pd.read_csv(processed_file(SOURCE), usecols=["date"], parse_dates=["date"]).sort_values("date")
    kr = pd.read_csv(processed_file("processed:kospi_daily_2016_2026.csv"), usecols=["date", "close"], parse_dates=["date"]).sort_values("date")
    m = pd.merge_asof(us, kr, on="date")                      # 같은 날짜의 KOSPI 종가까지 씁니다 (한국 장이 먼저 끝남)
    out = pd.DataFrame({"date": m["date"], "kospi_ret_sameday": np.log(m["close"]).diff()})
    path = processed_file(KR_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")


def usable_us() -> dict[str, tuple[str, str]]:
    """자료 중간에 빈칸이 있는 열은 후보에서 뺍니다 (맨 앞의 빈칸은 자료 시작을 늦추는 것으로 해결됨)."""
    from src.data.loader import processed_file

    raw = pd.read_csv(processed_file(SOURCE), parse_dates=["date"]).sort_values("date")
    body = raw[raw.date >= "2017-06-01"]                       # deep EDA 변수가 모두 채워진 뒤
    return {k: v for k, v in US.items() if not body[v[0]].isna().any()}


def make() -> dict:
    cfg = h25_config.make("test")                              # 25일 예측의 공통 설정 (모델, 재학습 주기, ACI 등)
    eda = {k: v for k, v in cfg["data"]["features"].items() if v.get("file") == h25_config.EDA_FILE}
    d = cfg["data"]
    d.update({"source_csv": SOURCE, "path": "data/nasdaq_features_h25.parquet", "target_col": "NASDAQ", "target_feature": TARGET,
              "source_label": "미국 시장 변수, deep EDA 변수, 같은 날 KOSPI 수익률 가운데 고른 입력", "difference": []})
    feats = {TARGET: {"source": "ret", "label": "NASDAQ 수익률", "origin": "NASDAQ 종합지수"}}
    for name, (col, label) in usable_us().items():
        feats[name] = {"source": col, "label": label, "origin": "미국 시장 자료 (기준일 장 마감)"}
    feats["kospi_ret_sameday"] = {"file": KR_FILE, "column": "kospi_ret_sameday", "kind": "same_day", "label": "KOSPI 수익률 (같은 날 낮)", "origin": "한국 시장 (미국 장보다 먼저 끝남)"}
    feats.update(eda)                                          # e01 ~ e27 (한국 날짜 09:00 이전 기준)
    d["features"] = feats
    cfg["rolling"] = {"full": {"n_test": N_VALID + cfg["horizon"] + N_TEST, "warmup": WARMUP, "test_end_target": "2026-10-31"}}
    cfg["ensemble"] = False
    cfg["outputs"] = "outputs_nasdaq_h25"
    cfg["feature_sets_file"] = "configs/nasdaq_h25_feature_sets.json"
    return cfg


def folds(plan) -> dict[str, np.ndarray]:
    """예측 시점(행 번호)을 검증·평가로 나눕니다. 그 사이 25개는 정답이 평가 구간과 겹쳐 어느 쪽에도 넣지 않습니다."""
    t = plan.test_origins
    return {"valid": t[:N_VALID], "test": t[-N_TEST:]}


def main() -> int:
    from src.graph import nodes

    OUT.mkdir(exist_ok=True)
    prepare_kr()
    cfg = make()
    CONFIG.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    c = nodes.context(str(CONFIG), "full")
    mat, plan = c["mat"], c["plan"]
    dates, H = mat.index, cfg["horizon"]
    f = folds(plan)
    if int(mat.isna().sum().sum()):
        raise SystemExit(f"입력 표에 빈칸이 있습니다: {mat.isna().sum()[mat.isna().sum() > 0].to_dict()}")
    print(f"자료: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d} ({len(dates)}행, 후보 변수 {mat.shape[1] - 1}개)")
    print(f"검증: 예측 시점 {dates[f['valid'][0]]:%Y-%m-%d} ~ {dates[f['valid'][-1]]:%Y-%m-%d} ({len(f['valid'])}일)")
    print(f"평가: 예측 시점 {dates[f['test'][0]]:%Y-%m-%d} ~ {dates[f['test'][-1]]:%Y-%m-%d} ({len(f['test'])}일), 정답은 {dates[f['test'][-1] + H]:%Y-%m-%d} 까지")
    print(f"평가 뒤: {plan.n_holdout}개 시점 ({dates[f['test'][-1] + 1]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d})")
    labels = {k: s["label"] for k, s in cfg["data"]["features"].items()}
    train = mat.iloc[: int(plan.origins[0])]                   # 변수 고르기는 첫 예측 시점(준비 구간 포함)보다 앞선 행만
    print(f"변수 고르기에 쓴 자료: {train.index[0]:%Y-%m-%d} ~ {train.index[-1]:%Y-%m-%d} ({len(train)}행)")
    stats = h25_config.stability(train, TARGET, labels)
    sel_ret = h25_config.pick(stats, f"cum{H}", "cum10")
    sel_vol = h25_config.pick(stats, f"size{H}", "size5")
    stable = list(dict.fromkeys(sel_ret + sel_vol))
    if not stable:
        stable = stats.reindex(stats[f"cum{H}"].abs().sort_values(ascending=False).index).feature.head(3).tolist()
    sets = {"t0": [TARGET], "base7": [k for k in BASE7 if k in labels], "stable": [TARGET] + stable}
    SETS_FILE.write_text(json.dumps({"sets": sets, "labels": SET_LABELS, "selected_return": sel_ret, "selected_vol": sel_vol,
                                     "selection_rows": [f"{train.index[0]:%Y-%m-%d}", f"{train.index[-1]:%Y-%m-%d}", len(train)],
                                     "folds": {k: [f"{dates[v[0]]:%Y-%m-%d}", f"{dates[v[-1]]:%Y-%m-%d}", int(len(v))] for k, v in f.items()},
                                     "data": [f"{dates[0]:%Y-%m-%d}", f"{dates[-1]:%Y-%m-%d}", int(len(dates))]}, ensure_ascii=False, indent=1), encoding="utf-8")
    stats["in_stable"] = stats.feature.isin(stable)
    stats.to_csv(OUT / "feature_selection.csv", index=False, encoding="utf-8-sig")
    for name, cols in sets.items():
        print(f"  {name:7s} {len(cols):2d}개: {', '.join(labels[x] for x in cols[1:]) or '-'}")
    pd.set_option("display.width", 220)
    print(stats[stats.in_stable][["label", f"cum{H}", f"cum{H}_a", f"cum{H}_b", f"cum{H}_p", f"size{H}", f"size{H}_a", f"size{H}_b", f"size{H}_p"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
