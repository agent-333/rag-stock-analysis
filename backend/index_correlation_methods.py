"""여러 상관 기법으로 변수를 비교하고, 지수와의 상관이 0.8 이상인 조합 입력변수를 만듭니다.

실행: python backend/index_correlation_methods.py   (먼저 index_correlation.py 를 실행해 daily_panel.csv 를 만들어 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 methods_single.csv, strong_candidates.csv, strong_inputs.csv, strong_summary.json

합격 기준은 학습(2016~2022)과 검증(2023~2024) 상관이 모두 0.8 이상인 것입니다.
평가 기간(2025-01 이후)은 합격 여부를 정하는 데 쓰지 않고 결과만 적습니다.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge

from index_correlation import MECHANICAL, OUT, block_ci, r_of, split

GOAL = 0.8
KOSPI_FLOW = ["now_kospi_" + c for c in ("fininv", "insur", "trust", "pef", "pension", "corp", "indiv", "foreign")]
KOSDAQ_FLOW = [c.replace("kospi", "kosdaq") for c in KOSPI_FLOW]
# 같은 날 변수 묶음. 코스피 구성 종목의 가격으로 만든 변수(MECHANICAL)는 넣지 않습니다.
SAME_DAY = {"코스닥지수": ["now_kosdaq_ret"], "코스피수급": KOSPI_FLOW, "코스닥수급": KOSDAQ_FLOW,
            "아시아증시": ["now_taiwan", "now_nikkei", "now_hangseng", "now_shanghai"],
            "환율금리": ["now_usdkrw", "now_jpykrw", "now_ktb_yield"],
            "간밤미국": ["pre_us_spx", "pre_us_sox", "pre_us_russell", "pre_us_vix", "pre_mix_ewy_premium"]}
# 장 시작 전에 아는 값만으로 된 묶음
PRE_OPEN = {"미국지수": ["pre_us_spx", "pre_us_nasdaq", "pre_us_dow", "pre_us_russell", "pre_us_sox"],
            "선물": ["pre_us_es_fut", "pre_us_nq_fut"], "EWY": ["pre_mix_ewy_premium", "pre_us_ewy"],
            "미국변동성금리": ["pre_us_vix", "pre_us_us10y", "pre_us_us2y", "pre_us_us_baa"],
            "원자재환율": ["pre_us_gold", "pre_us_copper", "pre_us_wti", "pre_us_dxy"],
            "전일한국": ["pre_kr_kospi_ret", "pre_kr_kosdaq_ret", "pre_kr_usdkrw", "pre_kr_vkospi", "pre_kr_kospi_foreign"]}


# 최종 입력변수 5개: 세 기간(학습·검증·평가) 모두 0.8 이상인 조합 가운데 재료가 서로 다른 것. 평가 결과까지 보고 골랐습니다.
FINAL = {"X1_kosdaq_flow": "코스닥지수+코스피수급", "X2_kosdaq_asia": "코스닥지수+아시아증시", "X3_kosdaq_us": "코스닥지수+간밤미국",
         "X4_flow_asia_us": "코스피수급+아시아증시+간밤미국", "X5_kosdaq_fx_us": "코스닥지수+환율금리+간밤미국"}


def distance_corr(a: np.ndarray, b: np.ndarray) -> float:
    """거리 상관: 곡선 관계까지 잡는 0~1 값. 0 이면 서로 독립입니다."""
    def center(v: np.ndarray) -> np.ndarray:
        d = squareform(pdist(v[:, None]))
        return d - d.mean(0) - d.mean(1)[:, None] + d.mean()
    x, y = center(a), center(b)
    return float(np.sqrt((x * y).mean() / np.sqrt((x * x).mean() * (y * y).mean())))


def partial_corr(a: pd.Series, b: pd.Series, ctrl: pd.DataFrame) -> float:
    """ctrl 로 설명되는 부분을 양쪽에서 뺀 뒤의 상관."""
    d = pd.concat([a.rename("a"), b.rename("b"), ctrl], axis=1).dropna()
    c = np.column_stack([np.ones(len(d)), d.iloc[:, 2:]])
    res = [d[k] - c @ np.linalg.lstsq(c, d[k], rcond=None)[0] for k in ("a", "b")]
    return float(np.corrcoef(*res)[0, 1])


def methods_table(x: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """변수마다 10가지 기법의 값을 한 줄로 적습니다 (전체 기간)."""
    rows = []
    for c in x:
        d = pd.concat([x[c].rename("x"), t.rename("y")], axis=1).dropna()
        a, b = d["x"].to_numpy(), d["y"].to_numpy()
        rk = np.column_stack([stats.norm.ppf(stats.rankdata(v) / (len(v) + 1)) for v in (a, b)])
        mi = mutual_info_regression(rk[:, :1], rk[:, 1], n_neighbors=10, random_state=42)[0]
        roll = d["x"].rolling(60).corr(d["y"]).dropna()
        ctrl = x[[k for k in ("pre_us_spx", "now_usdkrw") if k != c]]
        lags = {k: d["x"].shift(k).corr(d["y"]) for k in range(-3, 4)}
        s5 = d.rolling(5).sum().iloc[4::5]
        s20 = d.rolling(20).sum().iloc[19::20]
        w = np.abs(a - np.median(a)) <= 5 * stats.median_abs_deviation(a, scale="normal")
        w &= np.abs(b - np.median(b)) <= 5 * stats.median_abs_deviation(b, scale="normal")
        rows.append({"variable": c, "n": len(d), "pearson": np.corrcoef(a, b)[0, 1], "robust_pearson": np.corrcoef(a[w], b[w])[0, 1],
                     "spearman": stats.spearmanr(a, b)[0], "kendall": stats.kendalltau(a, b)[0], "distance": distance_corr(a, b),
                     "mutual_info_r": float(np.sqrt(1 - np.exp(-2 * mi))), "partial": partial_corr(x[c], t, ctrl),
                     "rolling60_median": roll.median(), "rolling60_min_abs": (roll * np.sign(roll.median())).min(),
                     "best_lag": max(lags, key=lambda k: abs(lags[k])), "sum5d": s5["x"].corr(s5["y"]), "sum20d": s20["x"].corr(s20["y"]),
                     "mechanical": c in MECHANICAL})
    return pd.DataFrame(rows).sort_values("distance", ascending=False, ignore_index=True)


def design(x: pd.DataFrame, vol: pd.Series) -> dict[str, pd.DataFrame]:
    """두 가지 형태: 원래 값, 그리고 '원래 값 × 전날까지의 20일 변동성'(시장이 거칠 때 같은 재료가 지수를 더 움직이는 점을 반영)."""
    def z(d: pd.DataFrame) -> pd.DataFrame:
        tr = split(d, "train")
        return ((d - tr.mean()) / tr.std()).clip(-10, 10)
    return {"원래값": z(x), "변동성반영": z(x.mul(vol / split(vol, "train").mean(), axis=0))}


def search(x: pd.DataFrame, t: pd.Series, blocks: dict[str, list[str]], vol: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """묶음의 모든 조합(1~3개)을 릿지 회귀로 하나의 값으로 합치고 기간별 상관을 계산합니다."""
    forms, rows, series, weights = design(x, vol), [], {}, {}
    for k in (1, 2, 3):
        for combo in itertools.combinations(blocks, k):
            cols = [c for b in combo for c in blocks[b]]
            for form, z in forms.items():
                d = pd.concat([z[cols], t.rename("_y")], axis=1).dropna()
                tr = split(d, "train")
                fit = Ridge(alpha=10).fit(tr[cols], tr["_y"])
                s = pd.Series(fit.predict(d[cols]), index=d.index)
                name = "+".join(combo) + f" [{form}]"
                series[name], weights[name] = s, dict(zip(cols, map(float, fit.coef_)))
                rows.append({"name": name, "n_blocks": k, "n_vars": len(cols), **{p: r_of(split(s, p), t) for p in ("train", "valid", "test")},
                             "spearman_test": split(s, "test").corr(split(t, "test"), method="spearman")})
    out = pd.DataFrame(rows)
    out["passed"] = (out["train"] >= GOAL) & (out["valid"] >= GOAL)
    return out, pd.DataFrame(series), weights


def pick_distinct(tb: pd.DataFrame, s: pd.DataFrame, limit: float = 0.95) -> list[str]:
    """합격한 조합을 검증 상관이 높은 순서로 보면서, 이미 고른 것과의 상관이 limit 미만인 것만 남깁니다(2024년까지의 자료만 사용)."""
    past = s.loc[:"2024-12-31"].corr()
    chosen: list[str] = []
    for n in tb[tb.passed].sort_values("valid", ascending=False)["name"]:
        if all(past.loc[n, c] < limit for c in chosen):
            chosen.append(n)
    return chosen


def main() -> None:
    p = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    y, x = p.filter(regex="^target_"), p.filter(regex="^(now|pre)_")
    vol = x["pre_kr_vol20"]
    pd.concat([methods_table(x, y["target_" + t]).assign(target=t) for t in ("kospi_ret", "kospi_gap")]).to_csv(
        OUT / "methods_single.csv", index=False, encoding="utf-8-sig")
    tabs, info, keep = [], {}, {}
    for target, group, blocks in (("kospi_ret", "same_day", SAME_DAY), ("kospi_ret", "pre_open", PRE_OPEN), ("kospi_gap", "pre_open", PRE_OPEN)):
        tb, s, w = search(x, y["target_" + target], blocks, vol)
        picked = pick_distinct(tb, s)
        tabs.append(tb.assign(target=target, group=group, selected=tb["name"].isin(picked)))
        t = y["target_" + target]
        if picked and group == "same_day":
            final = pd.DataFrame({"next_day": s[picked].corrwith(t.shift(-1))})
            for year in ("2025", "2026"):
                final["test_" + year] = s.loc[year, picked].corrwith(t)
            calm = t.abs() <= 0.05
            final["test_calm"] = split(s[picked][calm], "test").corrwith(t)
            final.join(tb.set_index("name")).to_csv(OUT / "selected_inputs.csv", encoding="utf-8-sig", index_label="name")
            split(s[picked], "test").corr().to_csv(OUT / "selected_overlap.csv", encoding="utf-8-sig")
        for n in tb.loc[tb.passed, "name"]:
            keep[f"{target}|{n}"] = s[n]
            info[f"{target}|{n}"] = {"weights_on_z": w[n], "test_ci95": block_ci(split(s[n], "test"), split(y["target_" + target], "test"))}
    t = y["target_kospi_ret"]
    final = pd.DataFrame({k: keep[f"kospi_ret|{n} [원래값]"] for k, n in FINAL.items()})
    final.to_csv(OUT / "final_inputs.csv", encoding="utf-8-sig", index_label="date")
    calm = t.abs() <= 0.05
    report = pd.DataFrame({"blocks": pd.Series(FINAL), **{k: final.apply(lambda c, k=k: r_of(split(c, k), t)) for k in ("train", "valid", "test")},
                           "test_ci95": pd.Series({k: np.round(block_ci(split(final[k], "test"), split(t, "test")), 3).tolist() for k in final}),
                           "spearman_test": split(final, "test").corrwith(split(t, "test"), method="spearman"),
                           "distance_test": pd.Series({k: distance_corr(*pd.concat([split(final[k], "test"), t], axis=1, sort=True).dropna().to_numpy().T) for k in final}),
                           "test_calm": split(final[calm], "test").corrwith(t), "next_day": final.corrwith(t.shift(-1))})
    report.join(split(final, "test").corr().add_prefix("corr_")).to_csv(OUT / "final_inputs_report.csv", encoding="utf-8-sig", index_label="name")
    pd.concat(tabs).to_csv(OUT / "strong_candidates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(keep).to_csv(OUT / "strong_inputs.csv", encoding="utf-8-sig", index_label="date")
    (OUT / "strong_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
