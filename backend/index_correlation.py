"""원천 데이터를 하루 단위 표로 전처리하고, 지수(KOSPI·KOSDAQ)와 상관이 높은 변수와 조합 변수를 찾습니다.

실행: python backend/index_correlation.py
입력: (DATA_DIR)/raw 의 krx, krx_web, 4팀 미국데이터(추가분 포함), processed 의 KOSPI 일별 표·비정형 피처 (읽기만 합니다)
결과: (DATA_DIR)/processed/index_corr/ 아래 CSV 와 summary.json

변수 이름의 앞부분이 '언제 알 수 있는 값인지'를 뜻합니다.
- now_  : 지수와 같은 날 장중·마감에 정해지는 값 (설명용. 예측에 쓰면 안 됩니다)
- pre_  : 그날 한국 장이 열리기 전에 이미 정해진 값 (간밤 미국 시장, 전 거래일 한국 시장)

기간 나누기: 학습 2016~2022, 검증 2023~2024, 평가 2025-01 ~ 2026-12-11.
변수 고르기·부호·가중치는 학습(개수는 검증)에서만 정하고, 평가 기간은 마지막에 한 번만 봅니다.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from data_paths import PROCESSED_DIR
from market_features import INVESTOR_COLS, index_series, read_krx_csv, read_web_daily, to_num
from us_market import read_fred, read_market

START, END = "20160101", "20261211"
TRAIN_END, VALID_END = "2022-12-31", "2024-12-31"
OUT = PROCESSED_DIR / "index_corr"
MIN_OBS = 100

US_PRICES = {"spx": "_GSPC.json", "nasdaq": "_IXIC.json", "dow": "_DJI.json", "sox": "_SOX.json", "russell": "_RUT.json",
             "ewy": "EWY.json", "es_fut": "ES_F.json", "nq_fut": "NQ_F.json", "gold": "GC_F.json", "copper": "HG_F.json",
             "dxy": "DX-Y.NYB.json"}
ASIA_PRICES = {"nikkei": "_N225.json", "taiwan": "_TWII.json", "hangseng": "_HSI.json", "shanghai": "000001.SS.json"}
FRED_LOG = {"vix": "VIXCLS", "wti": "DCOILWTICO"}
FRED_DIFF = {"us10y": "DGS10", "us2y": "DGS2", "us_curve": "T10Y2Y", "us_bei": "T10YIE", "us_baa": "BAA10Y"}
INVESTOR_EN = {"금융투자": "fininv", "보험": "insur", "투신": "trust", "사모": "pef", "은행": "bank", "기타금융": "othfin",
               "연기금 등": "pension", "기타법인": "corp", "개인": "indiv", "외국인": "foreign", "기타외국인": "othfor"}
# 같은 날 값 가운데 지수와 같은 종목의 가격으로 계산되어 상관이 높을 수밖에 없는 변수
MECHANICAL = {"now_adv_ratio", "now_top10_chg", "now_foreign_hold_chg", "now_per_chg", "now_pbr_chg", "now_vkospi",
              "now_kospi_range", "now_dispersion"}


def asof_change(s: pd.Series, days: pd.DatetimeIndex, strict: bool, log: bool) -> pd.Series:
    """해외 가격을 한국 거래일에 맞춘 뒤 변화량을 구합니다.

    strict=True 면 날짜가 한국 거래일보다 '앞선' 값만 씁니다(간밤 미국 장). 한국 휴장 중의 변화는 다음 거래일에 합쳐집니다.
    자료가 끝난 뒤의 날은 0 이 아니라 빈 값으로 둡니다.
    """
    s = s.dropna()
    if log:
        s = np.log(s.where(s > 0)).dropna()
    level = asof_level(s, days, strict)
    return level.diff()


def asof_level(s: pd.Series, days: pd.DatetimeIndex, strict: bool) -> pd.Series:
    """날짜가 days 이전(strict) 또는 이하인 마지막 값. 자료 끝을 지난 날은 빈 값."""
    pos = s.index.searchsorted(days, side="left" if strict else "right") - 1
    out = pd.Series(np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan), index=days)
    last_ok = s.index[-1] + pd.offsets.BDay(1) if strict else s.index[-1]
    out[days > last_ok] = np.nan
    return out


def named_close(name: str, col: str, index_name: str, value_col: str) -> pd.Series:
    df = read_krx_csv(name, START, END)
    df = df[df[col].str.strip() == index_name].drop_duplicates("BAS_DD")
    return pd.Series(to_num(df[value_col]).to_numpy(), index=pd.to_datetime(df["BAS_DD"])).sort_index()


def fix_vkospi(s: pd.Series) -> tuple[pd.Series, list[str]]:
    """하루만 크게 튀었다가 다음 날 되돌아온 값은 기록 오류로 보고 비웁니다(analysis/config.py 와 같은 규칙)."""
    lg = np.log(s)
    bad = (lg.diff().abs() > 0.6) & ((lg.shift(-1) - lg.shift(1)).abs() < 0.1)
    return s.mask(bad), [f"{d:%Y-%m-%d}" for d in s.index[bad]]


def flows(market: str, value: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """투자자별 순매수를 그날 시장 거래대금으로 나눈 비율."""
    raw = read_web_daily(f"investor_daily_{market}_net_value", START, END)
    raw.index = pd.to_datetime(raw.index)
    out = pd.DataFrame({f"{market}_{INVESTOR_EN[k]}": raw[c] / value for c, k in INVESTOR_COLS.items()})
    inst = [c for c, k in INVESTOR_COLS.items() if k in ("금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금 등")]
    out[f"{market}_inst"] = raw[inst].sum(axis=1) / value
    return out.reindex(days)


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(변수 표, 목표 표, 점검 기록)을 만듭니다."""
    k = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    raw_k = index_series("kospi_idx", "코스피", START, END)
    raw_k.index = pd.to_datetime(raw_k.index)
    assert raw_k.index.equals(k.index) and np.allclose(raw_k["close"], k["close"]), "가공 표와 원본 종가가 다릅니다"
    q = index_series("kosdaq_idx", "코스닥", START, END)
    q.index = pd.to_datetime(q.index)
    q = q.reindex(k.index)
    days = k.index
    log: dict = {"days": len(days), "start": f"{days[0]:%Y-%m-%d}", "end": f"{days[-1]:%Y-%m-%d}"}

    lk, lq = np.log(k["close"]), np.log(q["close"])
    y = pd.DataFrame({"kospi_ret": lk.diff(), "kospi_gap": np.log(k["open"]) - lk.shift(1),
                      "kospi_intraday": lk - np.log(k["open"]), "kosdaq_ret": lq.diff()})
    y["kospi_abs"] = y["kospi_ret"].abs()

    # ---- 한국 시장: 그날 마감 뒤 확정 ----
    kr = pd.DataFrame(index=days)
    kr["kosdaq_ret"] = y["kosdaq_ret"]
    kr = kr.join(flows("kospi", k["value"], days)).join(flows("kosdaq", q["value"], days))
    for c in ("adv_ratio", "dispersion", "short_r", "top10_chg", "foreign_hold_chg", "value_chg"):
        kr[c] = k[c]
    kr["kospi_range"] = k["range"]
    kr["per_chg"], kr["pbr_chg"] = np.log(k["per"]).diff(), np.log(k["pbr"]).diff()
    vk, bad = fix_vkospi(named_close("drv_idx", "IDX_NM", "코스피 200 변동성지수", "CLSPRC_IDX"))
    log["vkospi_removed"] = bad
    vk = vk.reindex(days)
    kr["vkospi"] = np.log(vk).diff()
    usd = named_close("drv_idx", "IDX_NM", "미국달러선물지수", "CLSPRC_IDX").reindex(days)
    jpy = named_close("drv_idx", "IDX_NM", "엔선물지수", "CLSPRC_IDX").reindex(days)
    kr["usdkrw"], kr["jpykrw"] = np.log(usd).diff(), np.log(jpy).diff()
    kr["ktb_yield"] = named_close("bond_idx", "BND_IDX_GRP_NM", "KTB 지수", "BND_IDX_AVG_YD").reindex(days).diff()

    now = kr.copy()
    for key, f in ASIA_PRICES.items():
        now[key] = asof_change(read_market(f)["close"], days, strict=False, log=True)
    now = now.add_prefix("now_")

    # ---- 장 시작 전에 아는 값 ----
    pre = kr.shift(1).add_prefix("kr_")
    pre["kr_kospi_ret"], pre["kr_kospi_ret5"] = y["kospi_ret"].shift(1), lk.diff(5).shift(1)
    pre["kr_vkospi_level"] = np.log(vk).shift(1)
    pre["kr_vol20"] = y["kospi_ret"].rolling(20).std().shift(1)
    for key, f in US_PRICES.items():
        pre["us_" + key] = asof_change(read_market(f)["adj_close"], days, strict=True, log=True)
    for key, f in FRED_LOG.items():
        pre["us_" + key] = asof_change(read_fred(f), days, strict=True, log=True)
    for key, f in FRED_DIFF.items():
        series = read_fred(f).dropna()
        if key == "us_baa":  # 회사채 금리는 시장에서 바로 볼 수 없고 다음 날 공표되므로 하루 더 늦춥니다.
            series = series.shift(1).dropna()
        pre["us_" + key] = asof_change(series, days, strict=True, log=False)
    pre["us_vix_level"] = np.log(asof_level(read_fred("VIXCLS").dropna(), days, strict=True))
    # 조합 ①: 간밤 뉴욕에서 거래된 한국 ETF(EWY)가 전일 KOSPI 종가를 달러로 환산한 값보다 얼마나 비싼가.
    # 배당·롤오버로 생기는 느린 차이는 '직전 20일 평균'을 빼서 없앱니다.
    ewy = np.log(asof_level(read_market("EWY.json")["adj_close"].dropna(), days, strict=True))
    prem = ewy - (lk - np.log(usd)).shift(1)
    pre["mix_ewy_premium"] = prem - prem.shift(1).rolling(20).mean()
    pre["mix_sox_minus_spx"] = pre["us_sox"] - pre["us_spx"]
    pre["mix_kosdaq_minus_kospi"] = (y["kosdaq_ret"] - y["kospi_ret"]).shift(1)
    pre = pre.add_prefix("pre_")
    x = pd.concat([now, pre], axis=1).replace([np.inf, -np.inf], np.nan)
    log["missing"] = {c: int(v) for c, v in x.isna().sum().items() if v > 25}
    return x, y, log


def corr_table(x: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """변수별 상관: 전체·기간별 피어슨, 스피어만, 연도별 부호 일치, 여러 번 검정한 것을 보정한 p 값."""
    rows = []
    for c in x:
        d = pd.concat([x[c], t], axis=1, keys=["x", "y"]).dropna()
        if len(d) < MIN_OBS or d["x"].std() == 0:
            continue
        r, p = stats.pearsonr(d["x"], d["y"])
        by_year = d.groupby(d.index.year).apply(lambda g: g["x"].corr(g["y"]) if len(g) > 30 else np.nan).dropna()
        rows.append({"variable": c, "n": len(d), "pearson": r, "spearman": stats.spearmanr(d["x"], d["y"])[0], "p": p,
                     "train": part(d, "train"), "valid": part(d, "valid"), "test": part(d, "test"),
                     "year_min": by_year.min(), "year_max": by_year.max(),
                     "same_sign_years": f"{int((np.sign(by_year) == np.sign(r)).sum())}/{len(by_year)}"})
    out = pd.DataFrame(rows)
    out["p_fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    return out.sort_values("pearson", key=np.abs, ascending=False, ignore_index=True)


def split(d, which: str):
    if which == "train":
        return d.loc[:TRAIN_END]
    if which == "valid":
        return d.loc[pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1):VALID_END]
    return d.loc[pd.Timestamp(VALID_END) + pd.Timedelta(days=1):]


def part(d: pd.DataFrame, which: str) -> float:
    g = split(d, which)
    return g["x"].corr(g["y"]) if len(g) > 30 else np.nan


def r_of(a: pd.Series, b: pd.Series) -> float:
    d = pd.concat([a, b], axis=1, sort=True).dropna()
    return d.iloc[:, 0].corr(d.iloc[:, 1])


def block_ci(a: pd.Series, b: pd.Series, n: int = 2000, block: int = 10) -> list[float]:
    """연속한 10일을 묶어 다시 뽑는 방법으로 구한 상관의 95% 범위."""
    d = pd.concat([a, b], axis=1, sort=True).dropna().to_numpy()
    rng = np.random.default_rng(42)
    m = len(d)
    starts = rng.integers(0, m - block + 1, size=(n, int(np.ceil(m / block))))
    rs = [np.corrcoef(d[(s[:, None] + np.arange(block)).ravel()[:m]].T)[0, 1] for s in starts]
    return [float(v) for v in np.percentile(rs, [2.5, 97.5])]


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    """학습 기간의 평균·표준편차로만 표준화하고 ±5 에서 자릅니다."""
    tr = split(x, "train")
    return ((x - tr.mean()) / tr.std()).clip(-5, 5)


def pair_search(z: pd.DataFrame, t: pd.Series, top: int = 25) -> pd.DataFrame:
    """학습 기간 상관 상위 변수끼리 두 개씩 묶습니다(부호를 맞춘 합, 곱). 순위도 학습 기간으로만 매깁니다."""
    tr = split(z, "train").corrwith(split(t, "train"))
    names = tr.abs().sort_values(ascending=False).index[:top]
    rows = []
    for a, b in itertools.combinations(names, 2):
        best = max(abs(tr[a]), abs(tr[b]))
        for op, s in (("합", np.sign(tr[a]) * z[a] + np.sign(tr[b]) * z[b]), ("곱", z[a] * z[b])):
            rows.append({"a": a, "b": b, "op": op, "train": r_of(split(s, "train"), t), "valid": r_of(split(s, "valid"), t),
                         "test": r_of(split(s, "test"), t), "train_gain": abs(r_of(split(s, "train"), t)) - best})
    return pd.DataFrame(rows).sort_values("train", key=np.abs, ascending=False, ignore_index=True)


def ols(z: pd.DataFrame, t: pd.Series) -> np.ndarray:
    a = np.column_stack([np.ones(len(z)), z.to_numpy()])
    return np.linalg.lstsq(a, t.to_numpy(), rcond=None)[0]


def greedy(z: pd.DataFrame, t: pd.Series, max_k: int = 8) -> tuple[list[str], np.ndarray, list[dict]]:
    """학습 기간 상관을 가장 많이 올리는 변수를 하나씩 더하고, 검증 상관이 0.005 넘게 오를 때까지만 늘립니다."""
    d = pd.concat([z, t.rename("_y")], axis=1).dropna()
    tr, va = split(d, "train"), split(d, "valid")
    chosen: list[str] = []
    path, best_valid, best_k = [], -1.0, 0
    for _ in range(min(max_k, z.shape[1])):
        score = {}
        for c in z.columns.difference(chosen):
            cols = chosen + [c]
            w = ols(tr[cols], tr["_y"])
            score[c] = np.corrcoef(tr[cols].to_numpy() @ w[1:], tr["_y"])[0, 1]
        pick = max(score, key=score.get)
        chosen.append(pick)
        w = ols(tr[chosen], tr["_y"])
        v = float(np.corrcoef(va[chosen].to_numpy() @ w[1:], va["_y"])[0, 1])
        path.append({"added": pick, "train": float(score[pick]), "valid": v})
        if v > best_valid + 0.005:
            best_valid, best_k = v, len(chosen)
    chosen = chosen[:best_k]
    return chosen, ols(tr[chosen], tr["_y"]), path


def walk_forward(x: pd.DataFrame, t: pd.Series, cols: list[str]) -> pd.Series:
    """해마다 그 전 해까지의 자료로만 가중치를 다시 구해 만든 값 (2019년부터)."""
    d = pd.concat([x[cols], t.rename("_y")], axis=1).dropna()
    out = []
    for year in range(2019, 2027):
        tr, te = d[d.index.year < year], d[d.index.year == year]
        mu, sd = tr[cols].mean(), tr[cols].std()
        w = ols(((tr[cols] - mu) / sd).clip(-5, 5), tr["_y"])
        out.append(((te[cols] - mu) / sd).clip(-5, 5) @ w[1:])
    return pd.concat(out)


def evaluate(name: str, s: pd.Series, t: pd.Series) -> dict:
    te, ty = split(s, "test"), split(t, "test")
    d = pd.concat([te, ty], axis=1, sort=True).dropna()
    return {"name": name, "train": r_of(split(s, "train"), t), "valid": r_of(split(s, "valid"), t), "test": r_of(te, ty),
            "test_ci95": block_ci(te, ty), "test_spearman": float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]),
            "test_n": len(d), "test_2025": r_of(te.loc["2025"], ty), "test_2026": r_of(te.loc["2026"], ty)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, log = build_panel()
    pd.concat([y.add_prefix("target_"), x], axis=1).to_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_label="date")
    pre = x.filter(regex="^pre_")
    now_free = x.filter(regex="^now_").drop(columns=list(MECHANICAL), errors="ignore")
    result: dict = {"log": log, "composites": {}}

    tables = []
    for target in ("kospi_ret", "kospi_gap", "kospi_intraday", "kospi_abs", "kosdaq_ret"):
        for group, cols in (("same_day", x.filter(regex="^now_")), ("pre_open", pre)):
            use = cols.drop(columns=["now_kosdaq_ret"], errors="ignore") if target == "kosdaq_ret" else cols
            tb = corr_table(use, y[target])
            tb.insert(0, "group", group)
            tb.insert(0, "target", target)
            tb["mechanical"] = tb["variable"].isin(MECHANICAL)
            tables.append(tb)
    single = pd.concat(tables, ignore_index=True)
    single.to_csv(OUT / "single_correlations.csv", index=False, encoding="utf-8-sig")

    composite = pd.DataFrame(index=x.index)
    pairs_all = []
    jobs = [("kospi_ret", "same_day", now_free), ("kospi_ret", "pre_open", pre), ("kospi_gap", "pre_open", pre),
            ("kospi_intraday", "pre_open", pre), ("kospi_abs", "pre_open", pre),
            ("kosdaq_ret", "same_day", now_free.drop(columns="now_kosdaq_ret")), ("kosdaq_ret", "pre_open", pre)]
    for target, group, cand in jobs:
        # 학습 기간에 값이 90% 이상 있는 변수만 조합에 씁니다.
        cand = cand.loc[:, split(cand, "train").notna().mean() > 0.9]
        t, z = y[target], zscore(cand)
        pairs = pair_search(z, t)
        pairs.insert(0, "group", group)
        pairs.insert(0, "target", target)
        pairs_all.append(pairs.head(50))
        cols, w, path = greedy(z, t)
        s = z[cols] @ w[1:]
        s[z[cols].isna().any(axis=1)] = np.nan
        key = f"{target}__{group}"
        composite[key] = s
        tr = split(cand, "train")
        best = split(z, "train").corrwith(split(t, "train")).abs().idxmax()
        wf = walk_forward(cand, t, cols)
        result["composites"][key] = {
            "weights": {c: {"weight_on_z": float(v), "train_mean": float(tr[c].mean()), "train_std": float(tr[c].std())}
                        for c, v in zip(cols, w[1:])},
            "intercept": float(w[0]), "path": path,
            "best_single": evaluate(best, z[best], t), "best_pair": pairs.iloc[0].drop(["target", "group"]).to_dict(),
            "composite": evaluate(key, s, t),
            "walk_forward": {"all": r_of(wf, t), "by_year": {int(yr): r_of(g, t) for yr, g in wf.groupby(wf.index.year)}},
        }
    composite.to_csv(OUT / "composite_variables.csv", encoding="utf-8-sig", index_label="date")
    pd.concat(pairs_all).to_csv(OUT / "pair_combinations.csv", index=False, encoding="utf-8-sig")

    # 비정형 피처(리포트·공시에서 뽑은 값): 2026년 자료만 있어 따로 봅니다. 모두 09:00 이전 정보입니다.
    files = list(PROCESSED_DIR.glob("KOSPI_비정형피처*/daily_kospi_unstructured.csv"))
    if files:
        u = pd.read_csv(files[0], parse_dates=["date"]).set_index("date").select_dtypes("number")
        u = u.loc[:, ~u.columns.str.endswith("_ok")].reindex(y.index)
        tabs = [corr_table(u, y[t]).assign(target=t) for t in ("kospi_ret", "kospi_gap", "kospi_abs")]
        pd.concat(tabs).drop(columns=["train", "valid", "test", "year_min", "year_max", "same_sign_years"]).to_csv(
            OUT / "text_correlations_2026.csv", index=False, encoding="utf-8-sig")

    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
