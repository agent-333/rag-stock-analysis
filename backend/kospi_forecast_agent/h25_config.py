"""25거래일 예측 실험의 설정 2개와 입력 변수 조합을 만듭니다.

  python h25_config.py

만드는 것
- configs/experiment_h25_test.yaml  : 평가 실행. 평가 구간은 기존과 같이 '정답이 2026-10-31 까지'인 250거래일.
- configs/experiment_h25_valid.yaml : 검증 실행. 평가 구간 바로 앞의 250거래일. 여기서 모델·입력 조합·입력 기간을 고릅니다.
- configs/h25_feature_sets.json     : 입력 변수 조합 (검증 실행의 첫 예측 시점보다 앞선 자료만으로 정함)
- outputs_h25/feature_selection.csv : 변수별 안정성 통계 (페이지에 쓰는 표)

입력 후보: 기존 11개(국내 7 + 미국 4) + deep EDA 가 만든 27개(eda_deep/candidates_daily.csv, 그날 09:00 이전에 아는 값).
deep EDA 변수는 t 일 행을 t 일 장 마감 뒤 예측에 쓰므로 미래 정보가 아닙니다.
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

EDA_FILE = "processed:eda_deep/candidates_daily.csv"
EDA_ORIGIN = "deep EDA 변수 (그날 09:00 이전 기준)"
HORIZON = 25
SETS_FILE = ROOT / "configs" / "h25_feature_sets.json"
OUT = ROOT / "outputs_h25"
# deep EDA 가 학습·검증·테스트에서 모두 방향이 유지된다고 판정한 변수 (predict_tests.csv 의 hold / near)
EDA_RETURN = ["미국 신용 스프레드", "미국 반도체 상대 강도(20일)"]
EDA_VOL = ["공통 요인의 몫(60일)", "업종끼리 닮은 정도(60일)", "업종 간 격차(20일)", "오른 묶음의 비율(20일)"]
SET_LABELS = {
    "target_only": "변수 없음 (지수 수익률만)",
    "base_11": "기존 11개 (국내 7 + 미국 4)",
    "eda_ret": "deep EDA 수익률 변수",
    "eda_vol": "deep EDA 변동성 변수",
    "eda_core": "deep EDA 핵심 (수익률 + 변동성)",
    "stable": "안정성 선별 (전체 후보에서)",
    "base_plus_core": "기존 11개 + deep EDA 핵심",
}


def eda_columns() -> list[str]:
    from src.data.loader import processed_file

    return [c for c in pd.read_csv(processed_file(EDA_FILE), nrows=1).columns if c != "date"]


CV_START = "2020-01-02"   # 여러 검증 구간(h25_cv.py)의 첫 예측 시점. 그 앞 자료(약 600행)는 첫 학습에 씁니다
CV_FOLDS = 5              # 이 날부터 기존 검증 구간의 끝까지를 같은 길이로 나눈 구간 수
TEST_STAGES = ("test", "testcv", "testcvm")   # 평가 구간이 같은 실행들 (결과 폴더만 다름)
STRESS = ("2020-01-02", "2020-12-30")   # 과거 급변기 (코로나 급락과 반등). 예측 구간 기법을 조용하지 않은 시기에서도 시험하려고 씁니다


def make(stage: str, valid_end: str | None = None, n_test: int = 250) -> dict:
    """stage: test | testcv | testcvm | valid | stress | cv (valid·stress·cv 는 정답의 마지막 날짜 valid_end 를 줍니다)

    testcv·testcvm 은 test 와 평가 구간이 똑같고 결과 폴더만 다릅니다 (여러 검증 구간으로 고른 설정, 그것을 MAPE 로 다시 고른 설정을 따로 채점하려고 둡니다).
    """
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    d = cfg["data"]
    d["path"] = "data/kospi_features_h25.parquet"
    d["source_label"] = "기존 11개와 deep EDA 변수 27개 가운데 고른 입력"
    d["difference"] = ["short_r"]  # 기존 실험과 같이 공매도 비중만 차분. deep EDA 변수는 이미 변화량·상대값으로 만든 것이라 그대로 씁니다
    for i, col in enumerate(eda_columns(), 1):
        d["features"][f"e{i:02d}"] = {"file": EDA_FILE, "column": col, "kind": "same_day", "label": col, "origin": EDA_ORIGIN}
    cfg["horizon"] = HORIZON
    cfg["lookbacks"] = [30, 60, 120]
    cfg["extra_models"] = True
    anchors = [1, 2, 3, 5, 7, 10, 13, 16, 20, 25]
    cfg["model_kwargs"] = {"lgbm": {"anchor_horizons": anchors, "num_threads": 2}, "lgbm_reg": {"anchor_horizons": anchors, "num_threads": 2}}
    cfg["retrain_every"] = {"naive": 1, "var": 1, "ridge": 5, "lgbm": 10, "lgbm_reg": 10, "vol": 5, "garch": 20, "deep": 20, "gnn": 20,
                            "chronos3": 20, "timesfm": 20}
    cfg["max_abs_log_return"] = 1.5  # 25일 누적 로그수익률 예측이 ±1.5 를 넘으면 발산으로 보고 자릅니다
    cfg["feature_sets_file"] = "configs/h25_feature_sets.json"
    end = "2026-10-31" if stage in TEST_STAGES else valid_end
    cfg["rolling"] = {"full": {"n_test": n_test, "warmup": 40, "test_end_target": end},
                      "smoke": {"n_test": 12, "warmup": 6, "test_end_target": end, "max_holdout": 3}}
    if stage not in TEST_STAGES:
        cfg["rolling"]["full"]["max_holdout"] = 0  # 검증·급변기 실행은 그 구간까지만 예측합니다
    cfg["showcase"] = {"start": "2026-11-01", "weekday": 0}
    cfg["outputs"] = f"outputs_h25_{stage}"
    return cfg


def write(stage: str, cfg: dict) -> Path:
    path = ROOT / "configs" / f"experiment_h25_{stage}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def write_stress(dates: pd.DatetimeIndex) -> Path:
    """급변기(STRESS)의 모든 거래일을 예측 시점으로 하는 설정. 검증에서 고른 설정을 그 시기에 그대로 돌려 보려고 만듭니다."""
    inside = np.flatnonzero((dates >= STRESS[0]) & (dates <= STRESS[1]))
    end = f"{dates[int(inside[-1]) + HORIZON]:%Y-%m-%d}"   # 마지막 예측 시점의 D+25
    return write("stress", make("stress", end, n_test=len(inside)))


def write_cv(dates: pd.DatetimeIndex, valid_end: str) -> Path:
    """CV_START 부터 기존 검증 구간의 마지막 예측 시점까지 모든 거래일을 예측 시점으로 하는 설정 (h25_cv.py 가 구간으로 나눠 채점)."""
    last = int(np.searchsorted(dates, pd.Timestamp(valid_end), side="right")) - 1 - HORIZON
    first = int(np.flatnonzero(dates >= CV_START)[0])
    return write("cv", make("cv", valid_end, n_test=last - first + 1))


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """순위 상관 (이미 순위로 바꾼 두 배열의 Pearson 상관)."""
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def stability(train: pd.DataFrame, target: str, labels: dict[str, str], n_null: int = 300) -> pd.DataFrame:
    """변수별로 '앞으로 h일 수익률'·'앞으로 h일 움직임 크기'와의 순위 상관을 전체·앞 절반·뒤 절반에서 구합니다.

    p 값은 목표를 통째로 밀어 만든 가짜(원형 이동)와 견준 것입니다. 며칠 치 합은 날짜가 겹쳐 상관이 우연히 커지기 쉽기 때문입니다.
    """
    r = train[target]
    targets = {f"cum{h}": r.rolling(h).sum().shift(-h) for h in (5, 10, HORIZON)}
    targets.update({f"size{h}": r.abs().rolling(h).mean().shift(-h) for h in (5, HORIZON)})
    rng = np.random.default_rng(7)
    rows = []
    for col in train.columns:
        if col == target:
            continue
        row = {"feature": col, "label": labels.get(col, col), "group": "deep EDA" if col.startswith("e") and col[1:].isdigit() else "기존"}
        for name, y in targets.items():
            ok = y.notna().to_numpy()
            x_r = train[col][ok].rank().to_numpy()
            y_r = y[ok].rank().to_numpy()
            n = len(x_r)
            half = n // 2
            row[name] = rank_corr(x_r, y_r)
            row[name + "_a"] = rank_corr(pd.Series(x_r[:half]).rank().to_numpy(), pd.Series(y_r[:half]).rank().to_numpy())
            row[name + "_b"] = rank_corr(pd.Series(x_r[half:]).rank().to_numpy(), pd.Series(y_r[half:]).rank().to_numpy())
            null = np.array([abs(rank_corr(x_r, np.roll(y_r, int(k)))) for k in rng.integers(60, n - 60, n_null)])
            row[name + "_p"] = float((1 + (null >= abs(row[name])).sum()) / (1 + n_null))
        rows.append(row)
    return pd.DataFrame(rows)


def pick(stats: pd.DataFrame, main: str, side: str, top: int = 5) -> list[str]:
    """main(예: cum25) 과 side(예: cum10) 에서 앞·뒤 절반의 방향이 같고, 가짜보다 뚜렷한(p < 0.10) 변수를 고릅니다."""
    same = (np.sign(stats[main + "_a"]) == np.sign(stats[main + "_b"])) & (np.sign(stats[side + "_a"]) == np.sign(stats[side + "_b"]))
    ok = stats[same & (stats[main + "_p"] < 0.10)].copy()
    ok["floor"] = ok[[main + "_a", main + "_b"]].abs().min(axis=1)
    return ok.sort_values("floor", ascending=False).feature.head(top).tolist()


def main() -> int:
    from src.graph import nodes

    OUT.mkdir(exist_ok=True)
    test_path = write("test", make("test"))
    c = nodes.context(str(test_path), "full")
    dates, plan = c["mat"].index, c["plan"]
    first_test = int(plan.test_origins[0])
    valid_end = f"{dates[first_test - 1]:%Y-%m-%d}"   # 검증에 쓰는 정답은 평가 구간의 첫 예측 시점 전날까지
    valid_path = write("valid", make("valid", valid_end))
    v = nodes.context(str(valid_path), "full")
    vplan = v["plan"]
    print(f"자료: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d} ({len(dates)}행, 변수 {c['mat'].shape[1]}개)")
    print(f"검증 구간: 예측 시점 {dates[vplan.test_origins[0]]:%Y-%m-%d} ~ {dates[vplan.test_origins[-1]]:%Y-%m-%d}, 정답은 {valid_end} 까지")
    print(f"평가 구간: 예측 시점 {dates[first_test]:%Y-%m-%d} ~ {dates[plan.test_origins[-1]]:%Y-%m-%d}, 정답은 {dates[plan.test_origins[-1] + HORIZON]:%Y-%m-%d} 까지")
    print(f"평가 이후(실사례): {plan.n_holdout}개 시점, {dates[plan.test_origins[-1] + 1]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}")
    splan = nodes.context(str(write_stress(dates)), "full")["plan"]
    print(f"급변기 구간: 예측 시점 {dates[splan.test_origins[0]]:%Y-%m-%d} ~ {dates[splan.test_origins[-1]]:%Y-%m-%d} ({len(splan.test_origins)}일)")
    write("testcv", make("testcv"))
    write("testcvm", make("testcvm"))
    cplan = nodes.context(str(write_cv(dates, valid_end)), "full")["plan"]
    for k, part in enumerate(np.array_split(cplan.test_origins, CV_FOLDS), 1):
        print(f"여러 검증 구간 {k}: 예측 시점 {dates[part[0]]:%Y-%m-%d} ~ {dates[part[-1]]:%Y-%m-%d} ({len(part)}일)")

    # ---- 입력 조합: 검증 실행의 첫 예측 시점(준비 구간 포함)보다 앞선 행만 씁니다
    cfg = c["cfg"]
    target = c["target"]
    labels = {k: s["label"] for k, s in cfg["data"]["features"].items()}
    train = v["mat"].iloc[: int(vplan.origins[0])]
    print(f"변수 고르기에 쓴 자료: {train.index[0]:%Y-%m-%d} ~ {train.index[-1]:%Y-%m-%d} ({len(train)}행)")
    stats = stability(train, target, labels)
    key_of = {v_: k for k, v_ in labels.items()}
    base = [k for k in labels if not (k.startswith("e") and k[1:].isdigit()) and k != target]
    eda_ret = [key_of[n] for n in EDA_RETURN]
    eda_vol = [key_of[n] for n in EDA_VOL]
    sel_ret, sel_vol = pick(stats, f"cum{HORIZON}", "cum10"), pick(stats, f"size{HORIZON}", "size5")
    stable = list(dict.fromkeys(sel_ret + sel_vol))
    if not stable:
        stable = stats.reindex(stats[f"cum{HORIZON}"].abs().sort_values(ascending=False).index).feature.head(3).tolist()
    core = list(dict.fromkeys(eda_ret + eda_vol))
    sets = {"target_only": [target], "base_11": [target] + base, "eda_ret": [target] + eda_ret, "eda_vol": [target] + eda_vol,
            "eda_core": [target] + core, "stable": [target] + stable, "base_plus_core": [target] + base + core}
    SETS_FILE.write_text(json.dumps({"sets": sets, "labels": SET_LABELS, "selected_return": sel_ret, "selected_vol": sel_vol,
                                     "selection_rows": [f"{train.index[0]:%Y-%m-%d}", f"{train.index[-1]:%Y-%m-%d}", len(train)]},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    stats["in_stable"] = stats.feature.isin(stable)
    stats["in_eda_core"] = stats.feature.isin(core)
    stats.to_csv(OUT / "feature_selection.csv", index=False, encoding="utf-8-sig")
    for name, cols in sets.items():
        print(f"  {name:15s} {len(cols):2d}개: {', '.join(labels[x] for x in cols[1:]) or '-'}")
    show = stats[stats.in_stable | stats.in_eda_core][["label", "cum25", "cum25_a", "cum25_b", "cum25_p", "size25", "size25_a", "size25_b", "size25_p"]]
    pd.set_option("display.width", 220)
    print(show.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
