"""1~10일 앞 예측에 쓸 '천천히 움직이는' 입력변수를 만들고, 기간이 길어질수록 어떤 요소가 중요한지 검증합니다.

실행: python backend/index_long_inputs.py   (먼저 index_correlation.py, index_prediction_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 long_inputs.csv, long_single.csv, long_groups.csv, long_daily.csv

- 모든 변수는 그날 한국 장이 열리기 전에 아는 값입니다(한국 자료는 전 거래일까지, 미국 자료는 전날 밤까지).
- 변수 고르기는 학습(2016~2022)과 검증(2023~2024)에서만 하고 테스트(2025-01 이후)는 결과만 적습니다.
- 목표: cum = 1~h일 수익률 합, after = 2~h일 합, size = 1~h일 하루 움직임(절대값) 평균, low = h일 안에 종가가 가장 많이 내려간 폭
- 며칠 치 합은 날짜가 겹쳐 상관이 우연히 커지기 쉬우므로, 목표를 통째로 밀어 만든 가짜와 비교해 p 값을 구합니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_paths import PROCESSED_DIR
from index_correlation import END, OUT, asof_level, block_ci, fix_vkospi, named_close, r_of, split
from index_horizon_correlation import BLOCK, H, period, targets
from index_prediction_inputs import DIRECTION
from market_features import read_krx_csv, to_num
from us_market import read_fred, read_market

GROUPS = {"단기(간밤 미국)": "P", "추세·과열": "T", "가치": "V", "누적 수급": "F", "시장 내부": "B", "위험 심리": "R", "해외·금리·환율 흐름": "G"}


def stock_table(field: str) -> pd.DataFrame:
    """코스피 종목별 값(날짜 × 종목). 가공 표가 끝난 뒤의 날은 KRX 원본에서 이어 붙입니다."""
    s = pd.read_parquet(PROCESSED_DIR / "stock_daily.parquet", columns=["date", "code", field], filters=[("market", "=", "KOSPI")])
    s["code"] = s["code"].astype(str)
    start = s["date"].max() + pd.Timedelta(days=1)
    if f"{start:%Y%m%d}" <= END:
        r = read_krx_csv("kospi_stk", f"{start:%Y%m%d}", END)
        s = pd.concat([s, pd.DataFrame({"date": pd.to_datetime(r["BAS_DD"]), "code": r["ISU_CD"],
                                        field: to_num(r[{"chg_rate": "FLUC_RT", "mktcap": "MKTCAP"}[field]])})])
    return s.pivot_table(index="date", columns="code", values=field)


def above_ma20(days: pd.DatetimeIndex) -> pd.Series:
    """코스피 종목 가운데 20일 평균보다 비싼 종목의 비율 (수정주가 대신 등락률을 이어 붙인 값 사용)."""
    w = stock_table("chg_rate").reindex(days)
    lv = np.log1p((w / 100).clip(-.9, 10)).cumsum().where(w.notna())
    ma = lv.rolling(20).mean()
    return (lv > ma).astype(float).where(ma.notna()).mean(axis=1)


def make_features() -> tuple[pd.DataFrame, pd.Series]:
    """(변수 표, 하루 수익률). 이름 첫 글자가 묶음입니다(GROUPS)."""
    k = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    days, lk = k.index, np.log(k["close"])
    ret = lk.diff()
    f: dict[str, pd.Series] = {}
    for n in (5, 20, 60, 120):
        f[f"T_ret{n}"] = lk.diff(n)
        f[f"T_gap{n}"] = lk - np.log(k["close"].rolling(n).mean())
    up, dn = ret.clip(lower=0).rolling(14).mean(), (-ret.clip(upper=0)).rolling(14).mean()
    f["T_rsi14"] = up / (up + dn)
    f["T_drawdown250"] = lk - lk.rolling(250, min_periods=60).max()

    ktb = named_close("bond_idx", "BND_IDX_GRP_NM", "KTB 지수", "BND_IDX_AVG_YD").reindex(days)
    lpbr = np.log(k["pbr"])
    f["V_pbr"], f["V_per"], f["V_div"] = lpbr, np.log(k["per"]), k["div_yield"]
    f["V_pbr_z250"] = (lpbr - lpbr.rolling(250, min_periods=120).mean()) / lpbr.rolling(250, min_periods=120).std()
    f["V_earn_minus_bond"] = 100 / k["per"] - ktb

    for who in ("foreign", "inst", "indiv", "pension"):
        for n in (5, 20, 60):
            f[f"F_{who}{n}"] = k[f"{who}_net"].rolling(n).sum() / k["value"].rolling(n).sum()
    f["F_hold_chg20"], f["F_hold_chg60"] = k["foreign_hold"].diff(20), k["foreign_hold"].diff(60)
    f["F_short20"] = k["short_r"].rolling(20, min_periods=15).mean()
    f["F_short_vs120"] = k["short_r"].rolling(10, min_periods=8).mean() - k["short_r"].rolling(120, min_periods=60).mean()

    lq = k["kosdaq_ret"].cumsum()
    f["B_above_ma20"] = above_ma20(days)
    f["B_adv10"], f["B_dispersion20"] = k["adv_ratio"].rolling(10).mean(), k["dispersion"].rolling(20).mean()
    f["B_top10_chg20"] = k["top10_share"].diff(20)
    f["B_kosdaq_rel20"], f["B_kosdaq_rel60"] = lq.diff(20) - lk.diff(20), lq.diff(60) - lk.diff(60)
    turn = np.log(k["value"] / k["mktcap"])
    f["B_turnover"], f["B_turnover_vs120"] = turn.rolling(5).mean(), turn.rolling(5).mean() - turn.rolling(120, min_periods=60).mean()

    vk = fix_vkospi(named_close("drv_idx", "IDX_NM", "코스피 200 변동성지수", "CLSPRC_IDX"))[0].reindex(days).ffill(limit=2)
    lvk, ann = np.log(vk), np.sqrt(252) * 100
    f["R_vkospi"], f["R_vkospi_chg5"], f["R_vkospi_vs60"] = lvk, lvk.diff(5), lvk - lvk.rolling(60).mean()
    for n in (5, 20, 60):
        f[f"R_vol{n}"] = np.log(ret.rolling(n).std() * ann)
    f["R_range10"] = np.log(k["range"].rolling(10).mean())
    f["R_fear_premium"] = lvk - f["R_vol20"]

    usd = np.log(named_close("drv_idx", "IDX_NM", "미국달러선물지수", "CLSPRC_IDX").reindex(days))
    f["G_usdkrw20"], f["G_usdkrw60"], f["G_ktb20"], f["G_ktb60"] = usd.diff(20), usd.diff(60), ktb.diff(20), ktb.diff(60)
    out = pd.DataFrame(f, index=days).shift(1)      # 한국 자료는 전 거래일까지

    def us(s: pd.Series) -> pd.Series:
        return asof_level(s.dropna(), days, strict=True)

    px = {n: np.log(us(read_market(v)["adj_close"])) for n, v in
          {"spx": "_GSPC.json", "sox": "_SOX.json", "ewy": "EWY.json", "dxy": "DX-Y.NYB.json", "copper": "HG_F.json", "gold": "GC_F.json"}.items()}
    for n in ("spx", "sox", "dxy"):
        for d in (5, 20, 60):
            out[f"G_{n}{d}"] = px[n].diff(d)
    cg = px["copper"] - px["gold"]
    out["G_copper_gold20"], out["G_copper_gold60"] = cg.diff(20), cg.diff(60)
    out["G_kr_vs_us20"], out["G_kr_vs_us60"] = [lk.diff(d).shift(1) - px["spx"].diff(d) for d in (20, 60)]
    y10, curve = us(read_fred("DGS10")), us(read_fred("T10Y2Y"))
    out["G_us10y20"], out["G_us10y60"], out["G_curve"] = y10.diff(20), y10.diff(60), curve
    vix, baa = np.log(us(read_fred("VIXCLS"))), us(read_fred("BAA10Y").dropna().shift(1))
    out["R_vix"], out["R_vix_chg5"], out["R_vix_vs60"] = vix, vix.diff(5), vix - vix.rolling(60).mean()
    out["R_credit"], out["R_credit20"] = baa, baa.diff(20)
    p = pd.read_csv(OUT / "predict_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    out = out.join(p[DIRECTION[:5]])
    return out.replace([np.inf, -np.inf], np.nan), ret


def all_targets(ret: pd.Series) -> dict[tuple[str, int], pd.Series]:
    tg = targets(ret)
    lead = pd.DataFrame({h: ret.shift(1 - h) for h in H})
    for h in H:
        tg["low", h] = lead.loc[:, 1:h].cumsum(axis=1, skipna=False).min(axis=1, skipna=False).clip(upper=0)
    return tg


def rank_z(a: np.ndarray) -> np.ndarray:
    r = pd.DataFrame(a).rank().to_numpy()
    r = r - np.nanmean(r, axis=0)
    r = np.nan_to_num(r)
    return r / np.sqrt((r ** 2).sum(axis=0))


def shift_test(x: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """순위 상관과 p 값. 목표를 60일 이상 원형으로 민 모든 경우와 비교합니다. p_all 은 변수를 여러 개 본 것까지 보정한 값."""
    ok = t.notna()
    a, b = rank_z(x[ok].to_numpy()), rank_z(t[ok].to_numpy()[:, None])[:, 0]
    n = len(b)
    obs = a.T @ b
    fake = np.abs(np.stack([np.roll(b, s) for s in range(60, n - 60)]) @ a)
    return pd.DataFrame({"r": obs, "p": (1 + (fake >= np.abs(obs)).sum(0)) / (len(fake) + 1),
                         "p_all": (1 + (fake.max(1)[:, None] >= np.abs(obs)).sum(0)) / (len(fake) + 1)}, index=x.columns)


def walk(x: pd.DataFrame, t: pd.Series, h: int, kind: str = "ridge") -> pd.DataFrame:
    """2023년부터 매달 다시 학습. 정답이 그 달 전에 모두 나온 날만 학습에 씁니다."""
    d = x.join(t.rename("_y"))
    d = d[x.notna().all(axis=1)]
    cols, out = list(x.columns), []
    for m, te in d.loc["2023":].groupby(d.loc["2023":].index.to_period("M")):
        tr = d[d.index < m.start_time]
        tr = (tr.iloc[: 1 - h] if h > 1 else tr).dropna()
        fit = (make_pipeline(StandardScaler(), Ridge(alpha=100)) if kind == "ridge" else
               LGBMRegressor(n_estimators=120, learning_rate=.03, num_leaves=7, min_child_samples=80, colsample_bytree=.6, subsample=.7,
                             subsample_freq=1, reg_lambda=10, random_state=42, n_jobs=1, verbose=-1)).fit(tr[cols], tr["_y"])
        out.append(pd.DataFrame({"pred": fit.predict(te[cols]), "base": tr["_y"].mean(), "y": te["_y"]}, index=te.index))
    return pd.concat(out).dropna()


def grade(w: pd.DataFrame, h: int) -> dict:
    """예측표의 기간별 성적."""
    r: dict = {}
    for q in ("valid", "test"):
        g = period(w, q, h)
        r |= {q: g.pred.corr(g.y), f"{q}_hit": (np.sign(g.pred) == np.sign(g.y)).mean(), f"{q}_up": (g.y > 0).mean(),
              f"{q}_r2": 1 - ((g.y - g.pred) ** 2).sum() / ((g.y - g.base) ** 2).sum()}
    te = split(w, "test")
    r |= dict(zip(("lo", "hi"), block_ci(te.pred, te.y, block=BLOCK)))
    return r | {"t2025": r_of(te.pred.loc["2025"], te.y), "t2026": r_of(te.pred.loc["2026"], te.y)}


def job(x: pd.DataFrame, t: pd.Series, kind: str, h: int, name: str, model: str) -> tuple[dict, pd.Series]:
    w = walk(x, t, h, model)
    return {"target": kind, "h": h, "name": name, "model": model, "k": x.shape[1], **grade(w, h)}, w["pred"].rename(f"{kind}|{h}|{name}|{model}")


def main() -> None:
    x, ret = make_features()
    x.to_csv(OUT / "long_inputs.csv", encoding="utf-8-sig", index_label="date")
    tg = all_targets(ret)
    kinds = ("cum", "after", "size", "low")

    # 1) 변수 하나씩: 학습 기간에 검정하고 검증·테스트에서 부호가 이어지는지
    def single(kind: str, h: int) -> pd.DataFrame:
        t = tg[kind, h]
        r = shift_test(split(x, "train"), period(t, "train", h).reindex(split(x, "train").index)).add_prefix("train_")
        for q in ("valid", "test"):
            g = period(x.join(t.rename("_y")), q, h)
            r[q] = [g[c].corr(g["_y"], method="spearman") for c in x]
        return r.rename_axis("variable").reset_index().assign(target=kind, h=h)

    keys = [(k, h) for k in kinds for h in H if (k, h) in tg]
    one = pd.concat(Parallel(n_jobs=4)(delayed(single)(*k) for k in keys))
    one["group"] = one.variable.str[0].map({v: k for k, v in GROUPS.items()})
    one.to_csv(OUT / "long_single.csv", index=False, encoding="utf-8-sig")

    # 2) 묶음별·조합별 예측. '골라 쓴 조합'은 학습과 검증에서 부호가 같고 둘 다 0.05 를 넘는 변수만 씁니다.
    jobs = []
    for kind, h in keys:
        t = tg[kind, h]
        sets = {g: x.filter(regex=f"^{p}") for g, p in GROUPS.items()}
        s = one[(one.target == kind) & (one.h == h)].set_index("variable")
        good = s.index[(np.sign(s.train_r) == np.sign(s.valid)) & (s.train_r.abs() > .05) & (s.valid.abs() > .05)]
        if len(good):
            sets["골라 쓴 조합"] = x[list(good)]
        sets["전체"] = x
        sets["느린 변수 전체"] = x.filter(regex="^[^P]")
        jobs += [(v, t, kind, h, n, "ridge") for n, v in sets.items()]
        jobs += [(x, t, kind, h, "전체", "lgbm")]
    res = Parallel(n_jobs=4)(delayed(job)(*j) for j in jobs)
    g = pd.DataFrame([r[0] for r in res])
    g.to_csv(OUT / "long_groups.csv", index=False, encoding="utf-8-sig")
    pd.concat([r[1] for r in res], axis=1).to_csv(OUT / "long_daily.csv", encoding="utf-8-sig", index_label="date")
    print(f"저장: {OUT} (변수 {x.shape[1]}개)")


if __name__ == "__main__":
    main()
