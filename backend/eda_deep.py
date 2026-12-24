"""지수 예측과 자금 이동을 위한 깊이 있는 EDA.

실행: python backend/eda_deep.py [단계 이름...]   (단계를 적지 않으면 모두 실행. 먼저 eda_deep_data.py, sector_daily.py, index_long_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/eda_deep/ 의 result_*.json 과 CSV. docs/analysis/deep_eda.html 이 있으면 그 안의 자료도 바꿉니다.

분석 순서
 1. why     코스피와의 상관이 왜 높은가 (지수 구성, 공통 요인, 기간, 변동성, 수준값 착시)
 2. chain   세부 묶음끼리의 관계와 밸류체인
 3. macro   원자재·환율·금리를 쪼개 본 묶음별 민감도, 만든 변수(마진)
 4. korea   한국 물가·고용·수출과 주가의 앞뒤 관계, 미국 지표 발표일
 5. flow    자금 이동
 6. predict 앞의 결과로 만든 변수가 실제로 앞날을 설명하는가

기간: 학습 2016~2022, 검증 2023~2024, 테스트 2025-01~2026-12-11. 여러 번 검정한 것은 FDR(잘못된 발견 비율)로 보정합니다.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests

from data_paths import PROCESSED_DIR
from eda_deep_data import FACTORS, GROUPS, MONTHLY, OUT
from index_correlation import asof_level, block_ci, r_of, split

PERIODS = ("train", "valid", "test")
KR_DAILY = {"usdkrw", "jpykrw", "eurkrw", "ktb", "nikkei", "taiwan", "hangseng", "shanghai", "vkospi"}   # 한국 장과 같은 날 움직이는 값
NAMES = list(GROUPS)


def load() -> dict[str, pd.DataFrame]:
    k = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    d = {n: pd.read_parquet(OUT / f"group_{n}.parquet").reindex(k.index) for n in ("ret", "gap", "value", "cap")}
    d |= {"k": k, "lv": pd.read_parquet(OUT / "factors_daily.parquet"),
          "panel": pd.read_csv(PROCESSED_DIR / "index_corr" / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True),
          "month": pd.read_csv(OUT / "korea_monthly.csv", encoding="utf-8-sig", index_col=0, parse_dates=True),
          "ff": pd.read_csv(OUT / "foreign_flow.csv", encoding="utf-8-sig", index_col=0, parse_dates=True),
          "sec": pd.read_csv(PROCESSED_DIR / "sector_daily" / "sector_daily.csv", encoding="utf-8-sig", parse_dates=["date"])}
    return d


def aligned(d: dict) -> pd.DataFrame:
    """변수의 수준값을 한국 거래일에 맞춘 표. 해외 값은 그날 아침 한국 장이 열리기 전에 끝난 마지막 값입니다."""
    days = d["k"].index
    return pd.DataFrame({c: asof_level(d["lv"][c].dropna(), days, c not in KR_DAILY) for c in d["lv"]})


def split_factors(f: pd.DataFrame) -> pd.DataFrame:
    """변화량 표에서 큰 변수를 잘게 쪼갭니다. 기간(학습·검증·테스트)마다 따로 회귀해 나눕니다."""
    out = {"real10y": f.us10y - f.us_bei, "krwcny": f.usdkrw - f.usdcny}
    won, sup = [], []
    for q in PERIODS:
        g = split(f, q)
        won.append(resid(g.usdkrw, g[["dxy"]]))
        sup.append(resid(g.wti, g[["copper", "us10y", "dxy", "spx"]]))
    out["won_own"], out["oil_supply"] = pd.concat(won), pd.concat(sup)
    out["usd_part"], out["oil_demand"] = f.usdkrw - out["won_own"], f.wti - out["oil_supply"]
    return f.join(pd.DataFrame(out))


SPLIT_LABEL = {"real10y": ("미국 실질금리", "금리·신용"), "krwcny": ("원/위안", "환율"), "won_own": ("원화만의 약세", "환율"), "usd_part": ("달러 전체의 강세", "환율"),
               "oil_demand": ("유가: 경기(수요) 때문", "에너지"), "oil_supply": ("유가: 공급 때문", "에너지")}


def weekly(d: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(묶음 주간 수익률, 변수 주간 변화, 코스피 주간 수익률). 금요일 기준입니다."""
    g = d["ret"].resample("W-FRI").sum(min_count=1)
    f = split_factors(aligned(d).resample("W-FRI").last().diff())
    return g, f.reindex(g.index), d["k"]["ret"].resample("W-FRI").sum(min_count=1)


def resid(y: pd.Series, x: pd.DataFrame | pd.Series) -> pd.Series:
    """y 에서 x 로 설명되는 부분을 뺀 나머지."""
    x = x.to_frame() if isinstance(x, pd.Series) else x
    j = pd.concat([y.rename("_y"), x], axis=1).dropna()
    a = np.column_stack([np.ones(len(j)), j.iloc[:, 1:].to_numpy()])
    b = np.linalg.lstsq(a, j["_y"].to_numpy(), rcond=None)[0]
    return pd.Series(j["_y"].to_numpy() - a @ b, index=j.index, name=y.name)


def excess(g: pd.DataFrame) -> pd.DataFrame:
    """다른 묶음들의 평균 움직임을 뺀 '그 묶음만의 움직임'. 학습·검증·테스트 기간마다 따로 구합니다."""
    out = {}
    for c in g:
        rest = g.drop(columns=c).mean(axis=1)
        out[c] = pd.concat([resid(split(g[c], p), split(rest, p)) for p in PERIODS])
    return pd.DataFrame(out).reindex(g.index)


def r2(y: np.ndarray, x: np.ndarray) -> float:
    a = np.column_stack([np.ones(len(x)), x])
    e = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    return 1 - e.var() / y.var()


def shapley(y: pd.Series, blocks: dict[str, pd.DataFrame]) -> dict[str, float]:
    """설명력(R2)을 변수 묶음들에 공평하게 나눕니다. 넣는 순서를 모두 바꿔 가며 늘어난 설명력을 평균합니다."""
    j = pd.concat([y.rename("_y"), *blocks.values()], axis=1).dropna()
    yy, n = j["_y"].to_numpy(), len(blocks)
    val = {frozenset(): 0.0}
    for m in range(1, n + 1):
        for s in itertools.combinations(blocks, m):
            val[frozenset(s)] = r2(yy, j[[c for b in s for c in blocks[b]]].to_numpy())
    out = {}
    for b in blocks:
        rest = [x for x in blocks if x != b]
        out[b] = sum(math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n) * (val[frozenset((*s, b))] - val[frozenset(s)])
                     for m in range(n) for s in itertools.combinations(rest, m))
    return out | {"_n": len(j), "_r2": val[frozenset(blocks)]}


# ---------------------------------------------------------------- 1. 상관이 높은 이유
def why(d: dict) -> dict:
    k, p, out = d["k"], d["panel"], {}
    ret = k["ret"]
    # (1) 지수 구성: 해마다 코스피 변동의 몇 %를 누가 만들었나 (전일 비중 × 수익률과 코스피의 공분산)
    from index_long_inputs import stock_table
    cap, chg = stock_table("mktcap").reindex(k.index), stock_table("chg_rate").reindex(k.index) / 100
    simple = np.expm1(ret)
    con = pd.DataFrame({n: cap[c].shift(1) / k["mktcap"].shift(1) * chg[c] for n, c in (("삼성전자", "005930"), ("SK하이닉스", "000660"))})
    s = d["sec"][~d["sec"].sector.isin(["증권", "보험"])]
    close, sc = (s.pivot(index="date", columns="sector", values=v) for v in ("close", "mktcap"))
    sec = (sc.div(k["mktcap"], axis=0)).shift(1) * close.pct_change(fill_method=None)
    con["전기전자의 나머지"] = sec["전기전자"] - con.sum(axis=1)
    for n in ("금융", "운송장비·부품", "화학", "제약"):
        con[n] = sec[n]
    con = con.assign(나머지=simple - con.sum(axis=1)).iloc[1:]
    yr = {str(y): {c: float(g[c].cov(simple) / simple[g.index].var()) for c in con} for y, g in con.groupby(con.index.year)}
    wt = {str(y): float((cap.loc[g.index, ["005930", "000660"]].sum(axis=1) / k["mktcap"]).mean()) for y, g in k.groupby(k.index.year)}
    out["who"] = {"names": list(con.columns), "years": yr, "top2_weight": wt}

    # (2) 어떤 정보가 코스피를 설명하나 (하루)
    night = d["lv"][["gold", "copper", "wti", "natgas"]].apply(lambda v: asof_level(v.dropna(), k.index, True)).diff()
    blocks = {"간밤 미국 증시": p[["pre_us_spx", "pre_us_sox", "pre_us_russell", "pre_us_vix"]], "같은 날 아시아 증시": p[["now_nikkei", "now_taiwan", "now_hangseng", "now_shanghai"]],
              "환율·금리": p[["now_usdkrw", "now_jpykrw", "now_ktb_yield", "pre_us_us10y"]], "간밤 원자재": night, "그날의 외국인·기관 수급": p[["now_kospi_foreign", "now_kospi_inst"]]}
    out["blocks"] = {q: shapley(split(ret, q), {n: split(b, q) for n, b in blocks.items()}) for q in PERIODS}
    out["blocks_year"] = {str(y): shapley(g, {n: b.reindex(g.index) for n, b in blocks.items()}) for y, g in ret.groupby(ret.index.year)}

    # (3) 며칠 치로 보느냐에 따라 달라지는 상관
    lv = pd.DataFrame({c: asof_level(d["lv"][c].dropna(), k.index, c not in KR_DAILY) for c in
                       ("spx", "nikkei", "taiwan", "usdkrw", "copper", "wti", "gold", "ktb", "natgas")})
    lk = np.log(k["close"])
    rows = []
    for h in (1, 5, 20, 60):
        for c in lv:
            j = pd.concat([lv[c].diff(h), lk.diff(h)], axis=1).dropna()
            lo, hi = block_ci(j.iloc[:, 0], j.iloc[:, 1], n=600, block=max(10, 2 * h))
            rows.append([c, h, float(j.corr().iloc[0, 1]), lo, hi])
    out["horizon"] = rows

    # (4) 수준값 착시: 같은 자료를 수준으로 볼 때와 변화로 볼 때 (월별)
    mk = lk.resample("ME").last()
    lvm = pd.DataFrame({MONTHLY[c][0]: (d["month"][c] if MONTHLY[c][5] == "diff12" else np.log(d["month"][c])) for c in ("cpi", "cpi_dining", "cpi_elec", "emp", "unemp", "export", "retail")})
    fm = d["lv"].ffill(limit=5).resample("ME").last()
    for c in ("gold", "copper", "wti", "usdkrw", "spx"):
        lvm[FACTORS[c][0]] = fm[c]
    mk, lvm = mk.loc[:"2026-11"], lvm.reindex(mk.index).loc[:"2026-11"]
    out["level"] = []
    for c in lvm:
        j = pd.concat([lvm[c], mk], axis=1).dropna()
        dj = j.diff().dropna()
        pv = stats.pearsonr(dj.iloc[:, 0], dj.iloc[:, 1])[1]
        out["level"].append([c, float(j.corr().iloc[0, 1]), float(dj.corr().iloc[0, 1]), len(dj), float(pv)])
    rng = np.random.default_rng(7)                # 서로 아무 관계 없는 무작위 걸음 두 개의 수준 상관
    a, b = (rng.normal(size=(5000, len(mk))).cumsum(axis=1) for _ in range(2))
    za, zb = ((v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True) for v in (a, b))
    fake = np.abs((za * zb).mean(1))
    out["random_level"] = {"median": float(np.median(fake)), "over05": float((fake > .5).mean()), "over08": float((fake > .8).mean())}

    # (5) 시장이 흔들릴 때 함께 움직인다
    g = d["ret"][[c for c in NAMES]]
    roll = {}
    for i in range(len(g), 60, -5):
        w = g.iloc[i - 60:i].dropna(axis=1)
        cc = np.corrcoef(w.to_numpy().T)
        ev = np.linalg.eigvalsh(cc)
        roll[g.index[i - 1]] = (cc[np.triu_indices(len(cc), 1)].mean(), ev[-1] / ev.sum(), ret.iloc[i - 60:i].std() * np.sqrt(252) * 100)
    roll = pd.DataFrame(roll, index=["corr", "pc1", "vol"]).T.sort_index()
    roll.to_csv(OUT / "rolling_comovement.csv", encoding="utf-8-sig", index_label="date")
    out["roll"] = {"d": [f"{x:%Y%m%d}" for x in roll.index], **{c: roll[c].round(3).tolist() for c in roll}}
    out["roll_corr_vol"] = float(roll["corr"].corr(roll["vol"], method="spearman"))
    # 움직임이 큰 날을 빼면: 절대 수익률 상위 5% 제외
    big = ret.abs() >= ret.abs().quantile(.95)
    out["no_big"] = []
    for n, c in (("간밤 S&P 500", "pre_us_spx"), ("간밤 미국 반도체지수", "pre_us_sox"), ("같은 날 닛케이", "now_nikkei"), ("같은 날 대만", "now_taiwan"), ("같은 날 원/달러", "now_usdkrw"), ("외국인 순매수", "now_kospi_foreign")):
        out["no_big"].append([n, r_of(p[c], ret), r_of(p[c][~big], ret)])
    # 오늘 외국인 순매수와 앞뒤 날의 코스피
    out["lead_lag"] = {n: [[int(h), r_of(p[c], ret.shift(-h))] for h in range(-5, 6)] for n, c in (("외국인", "now_kospi_foreign"), ("기관", "now_kospi_inst"), ("개인", "now_kospi_indiv"))}
    return out


# ---------------------------------------------------------------- 2. 묶음 관계와 밸류체인
# 한국 묶음끼리: (앞단, 뒷단, 연결 이유). 업계 구조에 대한 일반 지식으로 정했고, 숫자를 보기 전에 정한 뒤 바꾸지 않았습니다.
LINKS = [
    ("반도체 장비", "메모리", "메모리 회사가 공장을 늘리면 장비를 산다"), ("반도체 소재", "메모리", "생산량이 늘면 소재를 더 쓴다"),
    ("메모리", "파운드리·후공정", "만든 칩을 자르고 포장하는 일을 맡긴다"), ("전자부품·기판", "메모리", "칩을 꽂는 기판이 필요하다"), ("전자부품·기판", "가전·디스플레이", "전자제품에 부품이 들어간다"),
    ("석유화학", "배터리 소재", "배터리 재료의 원료가 화학제품이다"), ("비철금속", "배터리 소재", "니켈·코발트·동박이 들어간다"), ("배터리 소재", "배터리 셀", "양극재가 셀 원가의 큰 부분이다"),
    ("배터리 셀", "완성차", "전기차에 배터리가 들어간다"), ("자동차 부품", "완성차", "부품을 모아 차를 만든다"), ("타이어", "완성차", "새 차에 타이어가 들어간다"), ("철강", "완성차", "차체를 강판으로 만든다"),
    ("정유", "석유화학", "나프타가 화학의 원료다"), ("석유화학", "타이어", "합성고무가 원료다"), ("석유화학", "시멘트·건자재", "창호·바닥재의 원료다"),
    ("철강", "조선", "배를 후판으로 만든다"), ("조선 기자재", "조선", "엔진·단열재·밸브를 납품한다"), ("조선", "해운", "해운사가 배를 주문한다"),
    ("철강", "건설", "철근·형강을 쓴다"), ("시멘트·건자재", "건설", "시멘트·창호를 쓴다"), ("건설기계", "건설", "굴착기를 쓴다"), ("은행", "건설", "부동산 대출로 묶여 있다"),
    ("비철금속", "전력기기·전선", "구리로 전선·변압기를 만든다"), ("전력기기·전선", "한국전력", "한전이 전력망 설비를 산다"), ("원전", "한국전력", "발전소를 짓고 정비한다"), ("가스", "한국전력", "가스로 전기를 만든다"),
    ("비철금속", "방산", "탄약에 구리 합금을 쓴다"), ("정유", "항공", "연료비가 비용의 큰 부분이다"), ("정유", "해운", "배 연료를 쓴다"),
    ("항공", "면세·여행·카지노", "여행객을 나른다"), ("화장품", "면세·여행·카지노", "면세점의 주력 상품이다"), ("음식료", "유통", "마트·편의점에서 판다"), ("의류", "유통", "백화점에서 판다"),
    ("인터넷", "게임", "플랫폼에서 게임을 유통한다"), ("인터넷", "엔터", "콘텐츠를 유통한다"), ("증권", "은행", "금융지주로 묶여 있다"), ("보험", "은행", "금리와 배당 정책을 함께 탄다"), ("제약", "바이오", "신약 개발 흐름을 함께 탄다"),
]


def chain(d: dict) -> dict:
    gw, _, _ = weekly(d)
    g, out = gw[NAMES], {}
    ex = excess(g)
    ex.to_csv(OUT / "group_excess_weekly.csv", encoding="utf-8-sig", index_label="week")
    raw, e = g.corr(), ex.corr()
    order = [e.columns[i] for i in leaves_list(linkage(squareform((1 - e).clip(lower=0).to_numpy(), checks=False), "average", optimal_ordering=True))]
    out["order"], out["raw"], out["ex"] = order, raw.loc[order, order].round(2).to_numpy().tolist(), e.loc[order, order].round(2).to_numpy().tolist()
    iu = np.triu_indices(len(NAMES), 1)
    out["raw_mean"], out["ex_mean"] = float(raw.to_numpy()[iu].mean()), float(e.to_numpy()[iu].mean())
    ev = np.linalg.eigvalsh(g.dropna().corr())[::-1]
    out["pca"] = (ev / ev.sum())[:6].round(4).tolist()
    # 연결 고리마다: 같은 주 상관, 세 기간, 하루 시차
    dx = excess(d["ret"][NAMES])
    rows = []
    for a, b, why_ in LINKS:
        same = {q: r_of(split(ex[a], q), split(ex[b], q)) for q in PERIODS}
        # 하루 먼저 움직인 쪽: 앞단(t-1)->뒷단(t) 과 그 반대
        lead_ab, lead_ba = r_of(dx[a].shift(1), dx[b]), r_of(dx[b].shift(1), dx[a])
        rows.append({"up": a, "down": b, "why": why_, "all": float(e.loc[a, b]), **same, "raw": float(raw.loc[a, b]), "lead_up": lead_ab, "lead_down": lead_ba})
    L = pd.DataFrame(rows)
    n = len(ex.dropna())
    L["p"] = 2 * stats.norm.sf(np.abs(np.arctanh(L["all"])) * np.sqrt(n - 3))
    L["p_fdr"] = multipletests(L["p"], method="fdr_bh")[1]
    L["hold"] = (L[list(PERIODS)] > .05).all(axis=1) & (L.p_fdr < .05)
    L.to_csv(OUT / "value_chain_links.csv", index=False, encoding="utf-8-sig")
    out["links"] = L.round(4).to_dict("records")
    # 밸류체인으로 이은 쌍이 아무 쌍보다 정말 더 함께 움직이나: 묶음 이름을 섞어 비교
    em = e.to_numpy()
    ix = {c: i for i, c in enumerate(NAMES)}
    pa, pb = np.array([ix[a] for a, *_ in LINKS]), np.array([ix[b] for _, b, _ in LINKS])
    obs = em[pa, pb].mean()
    rng = np.random.default_rng(3)
    null = np.array([em[q[pa], q[pb]].mean() for q in (rng.permutation(len(NAMES)) for _ in range(5000))])
    mask = np.ones_like(em, bool)
    mask[pa, pb] = mask[pb, pa] = False
    np.fill_diagonal(mask, False)
    out["perm"] = {"linked": float(obs), "others": float(em[mask].mean()), "p": float((1 + (null >= obs).sum()) / 5001), "null95": float(np.quantile(null, .95))}
    # 이 목록에 없는데도 많이 함께 움직이는 쌍
    linked = {frozenset((a, b)) for a, b, _ in LINKS}
    pairs = [(a, b, float(e.loc[a, b]), min(r_of(split(ex[a], q), split(ex[b], q)) for q in PERIODS)) for a, b in itertools.combinations(NAMES, 2) if frozenset((a, b)) not in linked]
    out["other_top"] = sorted(pairs, key=lambda v: -v[2])[:12]
    out["other_low"] = sorted([(a, b, r, max(r_of(split(ex[a], q), split(ex[b], q)) for q in PERIODS)) for a, b, r, _ in pairs], key=lambda v: v[2])[:8]
    # 하루 시차 전체 훑기
    pre, now = dx.shift(1).iloc[1:], dx.iloc[1:]
    rs = [(a, b, *(r_of(split(pre[a], q), split(now[b], q)) for q in PERIODS), r_of(pre[a], now[b])) for a in NAMES for b in NAMES if a != b]
    ld = pd.DataFrame(rs, columns=["lead", "lag", *PERIODS, "all"])
    ld["p_fdr"] = multipletests(2 * stats.norm.sf(ld["all"].abs() * np.sqrt(len(now))), method="fdr_bh")[1]
    ld["hold"] = (ld.p_fdr < .05) & (np.sign(ld.train) == np.sign(ld.valid)) & (np.sign(ld.train) == np.sign(ld.test)) & (ld[list(PERIODS)].abs() > .03).all(axis=1)
    ld.to_csv(OUT / "group_lead_lag.csv", index=False, encoding="utf-8-sig")
    out["lead_hold"], out["lead_n"] = ld[ld.hold].sort_values("all", key=np.abs, ascending=False).head(25).round(3).to_dict("records"), int(ld.hold.sum())
    return out


# ---------------------------------------------------------------- 3. 원자재·환율·금리
def mix(f: pd.DataFrame, w: dict[str, float]) -> pd.Series:
    """변동 크기를 맞춘 뒤(학습 기간 표준편차) 가중치로 더합니다."""
    sd = split(f, "train").std()
    return sum(f[c] / sd[c] * v for c, v in w.items())


# (묶음, 변수 이름, 예상 부호, 만드는 법, 예상한 이유). 숫자를 보기 전에 정했습니다.
BELIEFS = [
    ("정유", "유가(WTI)", 1, {"wti": 1}, "재고로 가진 기름값이 오른다"), ("정유", "정제마진(경유+휘발유−원유)", 1, "crack", "제품값과 원료값의 차이가 이익이다"),
    ("석유화학", "유가(WTI)", -1, {"wti": 1}, "원료비가 오른다"), ("항공", "유가+원/달러 부담", -1, {"wti": 1, "usdkrw": 1}, "연료비와 달러 빚 부담"),
    ("해운", "건화물 운임", 1, {"bdry": 1}, "운임이 매출이다"), ("한국전력", "연료비(LNG+석탄+원/달러)", -1, {"jkm": 1, "coal": 1, "usdkrw": 1}, "전기를 만드는 비용이다"),
    ("가스", "아시아 LNG", 1, {"jkm": 1}, "사 오는 가스값이 오른다"), ("원전", "우라늄 ETF", 1, {"ura": 1}, "세계 원전 기대를 함께 탄다"),
    ("전력기기·전선", "전력망 ETF+구리", 1, {"grid": 1, "copper": 1}, "전력망 투자와 구리값 전가"), ("비철금속", "금속 4종(구리·알루미늄·은·금)", 1, {"copper": 1, "alum": 1, "silver": 1, "gold": 1}, "파는 금속값이 오른다"),
    ("철강", "철광석", 1, {"iron": 1}, "철강 값이 함께 오른다"), ("철강", "미국 철강 ETF", 1, {"slx": 1}, "세계 철강 업황"),
    ("메모리", "마이크론", 1, {"mu": 1}, "같은 제품을 판다"), ("반도체 장비", "해외 장비사(ASML·AMAT)", 1, {"chip_equip": 1}, "같은 투자 주기를 탄다"),
    ("배터리 소재", "리튬 ETF+테슬라", 1, {"lit": 1, "tsla": 1}, "전기차 수요"), ("배터리 셀", "테슬라", 1, {"tsla": 1}, "큰 고객이자 전기차 대표주"),
    ("완성차", "원/달러", 1, {"usdkrw": 1}, "수출 대금의 원화 값이 커진다"), ("조선", "원/달러", 1, {"usdkrw": 1}, "배값을 달러로 받는다"), ("조선", "유가(WTI)", 1, {"wti": 1}, "해양 설비와 유조선 주문"),
    ("방산", "미국 방산 ETF", 1, {"ita": 1}, "군비 확대 기대"), ("은행", "한국 국고채 금리", 1, {"ktb": 1}, "예대 마진이 넓어진다"), ("보험", "한국 국고채 금리", 1, {"ktb": 1}, "운용 이익이 는다"),
    ("건설", "한국 국고채 금리", -1, {"ktb": 1}, "대출 이자 부담"), ("바이오", "미국 실질금리", -1, {"real10y": 1}, "먼 미래 이익의 값이 깎인다"), ("인터넷", "미국 실질금리", -1, {"real10y": 1}, "먼 미래 이익의 값이 깎인다"),
    ("음식료", "곡물+원/달러 부담", -1, {"wheat": 1, "corn": 1, "soy": 1, "usdkrw": 1}, "수입 원료비"), ("타이어", "유가+원/달러", -1, {"wti": 1, "usdkrw": -1}, "고무 원료비에서 수출 이득을 뺀 값"),
    ("화장품", "원/위안", 1, {"krwcny": 1}, "중국 손님의 구매력"), ("화장품", "중국 상하이 증시", 1, {"shanghai": 1}, "중국 소비 기대"), ("의류", "면화", -1, {"cotton": 1}, "원료비"),
]
# 해외 값이 한국 주가의 '시가'에 얼마나 이미 들어가 있나
OVERNIGHT = [("mu", "메모리"), ("chip_equip", "반도체 장비"), ("tsla", "배터리 셀"), ("lit", "배터리 소재"), ("ita", "방산"), ("grid", "전력기기·전선"), ("ura", "원전"), ("wti", "정유"), ("copper", "비철금속"), ("slx", "철강"), ("natgas", "가스")]


def sens(ex: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """묶음별 초과 움직임과 변수 변화의 상관(전체·세 기간)과 FDR 보정 p 값."""
    rows = []
    for c in f:
        for g in ex:
            j = pd.concat([f[c], ex[g]], axis=1).dropna()
            r = j.corr().iloc[0, 1]
            rows.append((g, c, r, len(j), *(r_of(split(f[c], q), split(ex[g], q)) for q in PERIODS)))
    s = pd.DataFrame(rows, columns=["group", "factor", "all", "n", *PERIODS])
    s["p"] = 2 * stats.norm.sf(np.abs(np.arctanh(s["all"])) * np.sqrt(s.n - 3))
    s["p_fdr"] = multipletests(s.p, method="fdr_bh")[1]
    sg = np.sign(s[list(PERIODS)].fillna(0))
    s["hold"] = (s.p_fdr < .05) & (sg.eq(sg.train, axis=0)).all(axis=1) & (s[list(PERIODS)].abs() > .05).all(axis=1)
    return s


def macro(d: dict) -> dict:
    gw, f, kw = weekly(d)
    ex, out = excess(gw[NAMES]), {}
    cols = [c for c in FACTORS] + list(SPLIT_LABEL)
    lab = {c: (FACTORS[c][0], FACTORS[c][1]) if c in FACTORS else SPLIT_LABEL[c] for c in cols}
    s = sens(ex, f[cols])
    s["label"] = s.factor.map(lambda c: lab[c][0])
    s.to_csv(OUT / "macro_sensitivity.csv", index=False, encoding="utf-8-sig")
    piv = s.pivot(index="factor", columns="group", values="all").loc[cols]
    out["factors"] = [[c, *lab[c]] for c in cols]
    out["heat"] = piv[NAMES].round(3).to_numpy().tolist()
    out["hold"] = s.pivot(index="factor", columns="group", values="hold").loc[cols, NAMES].astype(int).to_numpy().tolist()
    out["n_hold"], out["n_all"] = int(s.hold.sum()), len(s)
    out["kospi"] = [[c, r_of(f[c], kw), *(r_of(split(f[c], q), split(kw, q)) for q in PERIODS)] for c in cols]
    out["top"] = s[s.hold].assign(a=lambda v: v["all"].abs()).sort_values("a", ascending=False).head(40)[["group", "factor", "label", "all", *PERIODS]].round(3).to_dict("records")
    # 아무 관계가 없는 자료로도 이만큼 나오나: 변수의 시간을 통째로 밀어 다시 세어 봅니다
    rng = np.random.default_rng(1)
    cnt = []
    for sh in rng.integers(30, len(f) - 30, size=20):
        q = pd.DataFrame({c: np.roll(f[c].to_numpy(), int(sh)) for c in cols}, index=f.index)
        cnt.append(int(sens(ex, q).hold.sum()))
    out["n_hold_shift"] = [float(np.mean(cnt)), int(max(cnt))]
    # 상식 점검
    f["crack"] = (f.diesel + f.gasoline) / 2 - f.wti
    rows = []
    for g, name, sign, w, reason in BELIEFS:
        x = f["crack"] if w == "crack" else mix(f, w)
        j = pd.concat([x, ex[g]], axis=1).dropna()
        r = float(j.corr().iloc[0, 1])
        rows.append({"group": g, "name": name, "sign": sign, "why": reason, "all": r, **{q: r_of(split(x, q), split(ex[g], q)) for q in PERIODS},
                     "p": float(2 * stats.norm.sf(abs(np.arctanh(r)) * np.sqrt(len(j) - 3))), "next": r_of(x.shift(1), ex[g])})
    B = pd.DataFrame(rows)
    B["p_fdr"] = multipletests(B.p, method="fdr_bh")[1]
    same = np.sign(B[list(PERIODS)]).eq(B["sign"], axis=0).all(axis=1)
    opp = np.sign(B[list(PERIODS)]).eq(-B["sign"], axis=0).all(axis=1)
    B["verdict"] = np.where((B.p_fdr < .05) & same, "맞음", np.where((B.p_fdr < .05) & opp, "반대", np.where(B.p_fdr < .05, "시기마다 다름", "뚜렷하지 않음")))
    B.to_csv(OUT / "beliefs.csv", index=False, encoding="utf-8-sig")
    out["beliefs"] = B.to_dict("records")
    # 시가에 이미 들어가 있나 (하루). 다른 묶음 평균을 빼고 봅니다
    al = aligned(d).diff()
    gap, intr = d["gap"][NAMES], (d["ret"] - d["gap"])[NAMES]
    rel = lambda t_, c: t_[c] - t_.drop(columns=c).mean(axis=1)
    out["open"] = [{"f": lab[a_][0], "g": b_, **{f"{m}_{q}": r_of(split(al[a_], q), split(rel(t_, b_), q)) for m, t_ in (("gap", gap), ("intra", intr)) for q in PERIODS},
                    "gap": r_of(al[a_], rel(gap, b_)), "intra": r_of(al[a_], rel(intr, b_))} for a_, b_ in OVERNIGHT]
    # 관계는 고정되어 있지 않다: 1년 굴린 상관
    roll = {}
    for a_, b_ in (("mu", "메모리"), ("usdkrw", "완성차"), ("wti", "정유"), ("ktb", "은행"), ("tsla", "배터리 셀"), ("copper", "비철금속")):
        roll[f"{lab[a_][0]} → {b_}"] = f[a_].rolling(52, min_periods=45).corr(ex[b_]).round(3)
    r = pd.DataFrame(roll).dropna(how="all").iloc[::-2].iloc[::-1]
    out["roll"] = {"d": [f"{x:%Y%m%d}" for x in r.index], **{c: [None if np.isnan(v) else v for v in r[c]] for c in r}}
    # 쪼개면 달라지는 것: 유가·환율·금리를 나누기 전과 후 (코스피와 큰 갈래)
    big = sorted({b_ for b_, _ in GROUPS.values()}, key=[b_ for b_, _ in GROUPS.values()].index)
    bg = pd.DataFrame({b_: ex[[g for g in NAMES if GROUPS[g][0] == b_]].mean(axis=1) for b_ in big})
    parts = ["wti", "oil_demand", "oil_supply", "usdkrw", "usd_part", "won_own", "us10y", "real10y", "us_bei"]
    out["parts"] = {"rows": [lab[c][0] for c in parts], "cols": ["코스피", *big], "v": [[round(r_of(f[c], kw), 3), *(round(r_of(f[c], bg[b_]), 3) for b_ in big)] for c in parts]}
    # 한국전력: 연료비와 이익
    fin = pd.read_csv(PROCESSED_DIR.parent / "raw" / "dart" / "financials_pit.csv", dtype={"stock_code": str, "period_end": str}, encoding="utf-8-sig")
    e = fin[fin.stock_code.str.zfill(6) == "015760"].sort_values("rcept_dt").drop_duplicates("period_end", keep="last").set_index("period_end")["ni_ttm"].dropna() / 1e12
    e.index = pd.to_datetime(e.index)
    lv = aligned(d)
    won = lv.usdkrw.to_numpy()
    cost = pd.DataFrame({c: lv[c] + won for c in ("jkm", "brent", "coal")}).ffill(limit=10)
    cost = np.exp(cost - cost.iloc[0]).mean(axis=1, skipna=False).rolling(250).mean().resample("QE").last()
    j = pd.concat([e.rename("ni"), *(cost.shift(i).rename(f"L{i}") for i in range(5))], axis=1).dropna(subset=["ni"])
    out["kepco"] = {"q": [f"{x:%Y-%m}" for x in j.index], "ni": j.ni.round(2).tolist(), "cost": [None if np.isnan(v) else round(v, 3) for v in j.L0], "corr": {i: r_of(j.ni, j[f"L{i}"]) for i in range(5)}, "n": int(j.L0.notna().sum())}
    return out


# ---------------------------------------------------------------- 4. 한국 월별 지표와 미국 발표일
def korea_change(d: dict) -> pd.DataFrame:
    """월별 지표의 전년 같은 달 대비 변화(%, 비율 지표는 차이)."""
    m = d["month"]
    return pd.DataFrame({c: m[c].diff(12) if MONTHLY[c][5] == "diff12" else (m[c] / m[c].shift(12) - 1) * 100 for c in m})


def shift_p(a: pd.Series, b: pd.Series, lags: range = range(1)) -> float:
    """한쪽을 원형으로 밀어 만든 상관들보다 실제 상관이 큰 정도(p 값). 천천히 움직이는 자료의 가짜 상관을 걸러 냅니다.

    lags 는 실제로 훑어 본 시차들입니다. 그중 가장 큰 값을 골랐으므로, 비교 대상도 같은 폭에서 가장 큰 값으로 맞춥니다.
    """
    j = pd.concat([a, b], axis=1).dropna().to_numpy()
    z = (j - j.mean(0)) / j.std(0)
    n = len(z)
    c = np.array([abs((z[:, 0] * np.roll(z[:, 1], s)).mean()) for s in range(n)])
    best = max(abs(r_of(a, b.shift(-h))) for h in lags)
    wide = max(abs(h) for h in lags)
    fake = [max(c[(s - h) % n] for h in lags) for s in range(wide + 6, n - wide - 6)]
    return float((1 + sum(f >= best for f in fake)) / (len(fake) + 1))


# 원자재가 물가로 번지는 길: (원자재, 물가, 설명). 원자재는 원화로 바꿔 봅니다.
PASS = [("wti", "cpi_fuel", "원유 → 차량 연료비"), ("jkm", "cpi_elec", "LNG → 전기·가스 요금"), ("brent", "cpi_elec", "원유 → 전기·가스 요금"),
        ("wheat", "cpi_food", "밀 → 식료품"), ("corn", "cpi_food", "옥수수 → 식료품"), ("wheat", "cpi_dining", "밀 → 외식"), ("usdkrw", "cpi", "원/달러 → 전체 물가"), ("wti", "cpi", "원유 → 전체 물가")]
US_EVENTS = {"CPIAUCSL": ("소비자물가", "pct"), "CPILFESL": ("근원 소비자물가", "pct"), "PCEPILFE": ("근원 PCE 물가", "pct"), "PAYEMS": ("비농업 취업자", "diff"),
             "UNRATE": ("실업률", "diff"), "ICSA": ("신규 실업수당", "pct"), "INDPRO": ("산업생산", "pct"), "UMCSENT": ("소비심리", "diff")}


def us_surprise(code: str, mode: str) -> pd.DataFrame:
    """발표일별 '처음 발표된 변화 − 그때까지 알려진 직전 3번 변화의 평균'. 발표 당시의 숫자만 씁니다."""
    p = next((PROCESSED_DIR.parent / "raw").rglob(f"fred/{code}.json"))
    o = pd.DataFrame(json.loads(p.read_text(encoding="utf-8"))["observations"])
    o["value"] = pd.to_numeric(o["value"], errors="coerce")
    o = o.dropna(subset=["value"]).sort_values(["realtime_start", "date"])
    first = o.groupby("date").realtime_start.min()
    first = first[first >= "2015-12-01"]
    rows = []
    for day in sorted(first.unique()):
        known = o[(o.realtime_start <= day) & (o.realtime_end >= day)].set_index("date")["value"].sort_index()
        c = known.pct_change() * 100 if mode == "pct" else known.diff()
        new = first.index[first == day].max()
        if new != known.index[-1] or len(c.dropna()) < 5:
            continue
        rows.append((pd.Timestamp(day), c.iloc[-1], c.iloc[-1] - c.iloc[-4:-1].mean()))
    return pd.DataFrame(rows, columns=["release", "change", "surprise"]).set_index("release")


def korea(d: dict) -> dict:
    k, out = d["k"], {}
    y = korea_change(d).loc["2016":"2026-11"]
    mret = d["ret"][NAMES].resample("ME").sum(min_count=1)
    mret = mret.loc[:"2026-11"]
    mk = np.log(k["close"]).resample("ME").last().loc[:"2026-11"]
    out["yoy"] = {"d": [f"{x:%Y%m}" for x in y.index], **{c: [None if np.isnan(v) else round(v, 2) for v in y[c]] for c in y}}
    out["yoy"]["kospi"] = [None if np.isnan(v) else round(v, 1) for v in ((np.exp(mk - mk.shift(12)) - 1) * 100).reindex(y.index)]
    out["labels"] = {c: [MONTHLY[c][0], MONTHLY[c][1], f"{d['month'][c].last_valid_index():%Y-%m}"] for c in y}
    # (1) 주가와 지표, 누가 먼저인가: 코스피 1년 수익률과 지표의 1년 변화를 달마다 밀어 비교
    ky = (mk - mk.shift(12)) * 100
    cc = {}
    for c in y:
        r = [(h, r_of(ky, y[c].shift(-h))) for h in range(-12, 13)]          # h>0: 주가가 h달 먼저
        best = max(r, key=lambda v: abs(v[1]))
        cc[c] = {"r": [round(v, 3) for _, v in r], "best": best[0], "best_r": best[1], "p": shift_p(ky, y[c], range(-12, 13))}
    out["cross"] = cc
    # (2) 발표된 뒤에 사면 늦나: 발표일까지 알려진 지표 변화 -> 다음 20거래일 묶음 수익률(다른 묶음 평균을 뺌)과 코스피
    ex20 = d["ret"][NAMES].rolling(20).sum().shift(-20)
    k20 = k["ret"].rolling(20).sum().shift(-20)
    rel = ex20.sub(ex20.mean(axis=1), axis=0)
    ex_m = mret.sub(mret.mean(axis=1), axis=0)
    rows, same = [], []
    for c in y:
        chg = y[c].diff(3).dropna()
        when = [x + pd.offsets.MonthBegin(1) + pd.Timedelta(days=MONTHLY[c][6] - 1) for x in chg.index]
        pos = k.index.searchsorted(when)
        ok = pos < len(k.index)
        at = k.index[pos[ok]]
        v = pd.Series(chg.to_numpy()[ok], index=at)
        v = v[~v.index.duplicated(keep="last")]
        for g in [*NAMES, "코스피"]:
            t_ = (k20 if g == "코스피" else rel[g]).reindex(v.index)
            r, n = r_of(v, t_), int((v.notna() & t_.notna()).sum())
            rows.append((c, g, r, n, r_of(v.loc[:"2021"], t_), r_of(v.loc["2022":], t_)))
        z = y[c].diff()
        for g in NAMES:
            same.append((c, g, r_of(z, ex_m[g]), int(pd.concat([z, ex_m[g]], axis=1).dropna().shape[0]), r_of(z.loc[:"2021"], ex_m[g]), r_of(z.loc["2022":], ex_m[g])))
    for nm, rr in (("after", rows), ("same", same)):
        s = pd.DataFrame(rr, columns=["ind", "group", "r", "n", "h1", "h2"])
        s["p"] = 2 * stats.norm.sf(np.abs(np.arctanh(s.r)) * np.sqrt(s.n - 3))
        s["p_fdr"] = multipletests(s.p, method="fdr_bh")[1]
        s["hold"] = (s.p_fdr < .1) & (np.sign(s.h1) == np.sign(s.h2))
        s.to_csv(OUT / f"korea_{nm}.csv", index=False, encoding="utf-8-sig")
        out[nm] = {"n_all": len(s), "n_p05": int((s.p < .05).sum()), "n_hold": int(s.hold.sum()), "top": s.reindex(s.r.abs().sort_values(ascending=False).index).head(15).round(3).to_dict("records")}
    sm = pd.DataFrame(same, columns=["ind", "group", "r", "n", "h1", "h2"])
    out["same_heat"] = {"rows": list(y), "v": sm.pivot(index="ind", columns="group", values="r").loc[list(y), NAMES].round(2).to_numpy().tolist()}
    # (3) 원자재가 물가로 번지는 데 걸리는 시간
    al = aligned(d)
    fm = pd.DataFrame({c: al[c] + (0 if c == "usdkrw" else al.usdkrw) for c in ("wti", "brent", "jkm", "wheat", "corn", "usdkrw")}).resample("ME").mean()
    fy = (np.exp(fm - fm.shift(12)) - 1) * 100
    fy = fy.reindex(y.index)
    ps = []
    for a_, b_, nm in PASS:
        r = [(h, r_of(fy[a_].shift(h), y[b_])) for h in range(0, 19)]
        best = max(r, key=lambda v: v[1])
        x = fy[a_].shift(best[0])
        j = pd.concat([x, y[b_]], axis=1).dropna()
        ps.append({"name": nm, "a": a_, "b": b_, "r": [round(v, 3) for _, v in r], "lag": best[0], "best": best[1], "p": shift_p(fy[a_], y[b_], range(0, 19)), "slope": float(np.polyfit(j.iloc[:, 0], j.iloc[:, 1], 1)[0]), "n": len(j)})
    out["pass"] = ps
    out["comm"] = {c: [None if np.isnan(v) else round(v, 1) for v in fy[c]] for c in fy}
    # (4) 경기 × 물가 국면: 그때 이미 발표된 수출과 물가의 3개월 방향
    g3, c3 = y["export"].diff(3).shift(2), y["cpi"].diff(3).shift(2)
    lab = pd.Series(np.select([(g3 > 0) & (c3 <= 0), (g3 > 0) & (c3 > 0), (g3 <= 0) & (c3 > 0)], ["경기↑ 물가↓", "경기↑ 물가↑", "경기↓ 물가↑"], "경기↓ 물가↓"), index=y.index).where(g3.notna() & c3.notna())
    mkr = mk.diff() * 100
    reg = []
    for n in ("경기↑ 물가↓", "경기↑ 물가↑", "경기↓ 물가↑", "경기↓ 물가↓"):
        i = lab.index[lab == n].intersection(ex_m.index)
        m_, s_ = ex_m.loc[i].mean() * 100, ex_m.loc[i].std() / np.sqrt(len(i)) * 100
        t_ = (m_ / s_).sort_values()
        half = [ex_m.loc[[x for x in i if (x.year < 2022) == b_]].mean() * 100 for b_ in (True, False)]
        pick = lambda q: [[g, round(m_[g], 2), round(t_[g], 2), round(half[0][g], 2), round(half[1][g], 2)] for g in q]
        reg.append({"name": n, "months": len(i), "kospi": float(mkr.reindex(i).mean()), "kospi_up": float((mkr.reindex(i) > 0).mean()), "top": pick(t_.index[::-1][:5]), "bottom": pick(t_.index[:5]), "all": m_.round(2).reindex(NAMES).tolist()})
    out["regime"] = reg
    # 국면 이름표를 시간 방향으로 밀어도 |t|>2 인 묶음이 이만큼 나오나
    ok = lab.dropna().index.intersection(ex_m.index)
    lv_, em_ = lab[ok].to_numpy(), ex_m.loc[ok].to_numpy()
    def count(v: np.ndarray) -> int:
        return sum(int((np.abs(em_[v == n].mean(0) / (em_[v == n].std(0, ddof=1) / np.sqrt((v == n).sum()))) > 2).sum()) for n in set(lv_))
    fk = [count(np.roll(lv_, s)) for s in range(3, len(lv_) - 3)]
    out["regime_test"] = {"n": count(lv_), "fake": float(np.mean(fk)), "p": float((1 + sum(f >= count(lv_) for f in fk)) / (len(fk) + 1)), "cells": 4 * len(NAMES)}
    out["regime_path"] = [[f"{x:%Y%m}", None if pd.isna(v) else v] for x, v in lab.items()]
    # (5) 미국 발표 다음 날의 한국 증시
    ret, gap = k["ret"] * 100, np.log(k["open"] / k["close"].shift(1)) * 100
    ev, used = [], set()
    for c, (nm, mode) in US_EVENTS.items():
        s = us_surprise(c, mode)
        pos = k.index.searchsorted(s.index, side="right")
        s = s[pos < len(k)]
        day = k.index[pos[pos < len(k)]]
        used |= set(day) if c != "ICSA" else set()
        x = pd.Series(s.surprise.to_numpy(), index=day)
        x = x[~x.index.duplicated(keep="last")]
        x = x.clip(*x.quantile([.02, .98]))
        hi, lo = x >= x.quantile(.67), x <= x.quantile(.33)
        base = ret.abs().rolling(41, center=True, min_periods=20).mean()
        ev.append({"name": nm, "n": len(x), "r_gap": r_of(x, gap), "r_ret": r_of(x, ret), "p": float(stats.spearmanr(x, ret.reindex(x.index), nan_policy="omit")[1]),
                   "hi": float(ret.reindex(x.index)[hi].mean()), "lo": float(ret.reindex(x.index)[lo].mean()), "size": float((ret.abs() / base).reindex(x.index).mean()), "r22": r_of(x.loc["2022":], ret), "p22": float(stats.spearmanr(x.loc["2022":], ret.reindex(x.loc["2022":].index), nan_policy="omit")[1]),
                   "size_n": len(x), "size_p": float(stats.ttest_1samp((ret.abs() / base).reindex(x.index).dropna(), 1)[1])})
    out["events"] = ev
    return out


# ---------------------------------------------------------------- 5. 자금 이동
BIGS = list(dict.fromkeys(b for b, _ in GROUPS.values()))


def by_big(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({b: t[[g for g in NAMES if GROUPS[g][0] == b]].sum(axis=1, min_count=1) for b in BIGS})


def ic_table(sig: pd.DataFrame, fut: pd.DataFrame, step: int) -> dict:
    """날마다 '신호가 큰 묶음이 앞으로 더 올랐나'를 순위 상관으로 재고, 겹치지 않는 날만 골라 평균과 t 값을 냅니다."""
    a = sig.rank(axis=1).to_numpy(), fut.where(sig.notna()).rank(axis=1).to_numpy()
    z = [(v - np.nanmean(v, axis=1, keepdims=True)) / np.nanstd(v, axis=1, keepdims=True) for v in a]
    ic = pd.Series(np.nanmean(z[0] * z[1], axis=1), index=sig.index).dropna().iloc[::step]
    out = {}
    for q in ("all", *PERIODS):
        v = ic if q == "all" else split(ic, q)
        out |= {q: float(v.mean()), f"{q}_t": float(v.mean() / v.std() * np.sqrt(len(v)))}
    return out


def flow(d: dict) -> dict:
    k, out = d["k"], {}
    val, cap, ret = d["value"][NAMES], d["cap"][NAMES], d["ret"][NAMES]
    kv = k["value"]
    bv, bc = by_big(val), by_big(cap)
    sv, sc = bv.div(bv.sum(axis=1), axis=0) * 100, bc.div(bc.sum(axis=1), axis=0) * 100
    wv, wc = (x.resample("ME").mean() for x in (sv, sc))
    out["bigs"] = BIGS
    out["month"] = {"d": [f"{x:%Y%m}" for x in wv.index], "value": wv.round(2).to_numpy().tolist(), "cap": wc.round(2).to_numpy().tolist()}
    h = ((val.div(val.sum(axis=1), axis=0)) ** 2).sum(axis=1).rolling(20).mean()
    out["hhi"] = {"d": [f"{x:%Y%m%d}" for x in h.dropna().index[::5]], "v": (1 / h.dropna()).iloc[::5].round(2).tolist()}
    # 거래대금이 한쪽으로 갈 때 어디서 빠지나: 주간 몫 변화의 기울기
    dv = sv.resample("W-FRI").mean().diff().dropna()
    out["from"] = {b: {c: float(dv[c].cov(dv[b]) / dv[b].var()) for c in BIGS if c != b} for b in BIGS}
    out["from_period"] = {q: {c: float(split(dv, q)[c].cov(split(dv, q)["반도체·전자"]) / split(dv, q)["반도체·전자"].var()) for c in BIGS if c != "반도체·전자"} for q in PERIODS}
    # 외국인 추정 순매수
    ff = d["ff"][NAMES] / 1e12
    tot = ff.sum(axis=1, min_count=1)
    off = pd.Series({b: k["foreign_net"].loc[a + pd.Timedelta(days=1):b].sum() / 1e12 for a, b in zip(ff.index[:-1], ff.index[1:])})
    out["check"] = {"r": r_of(tot, off), "sum_est": float(tot.iloc[1:].sum()), "sum_off": float(off.sum()), "n": len(off), "same_sign": float((np.sign(tot.reindex(off.index)) == np.sign(off)).mean())}
    yy = ff.iloc[1:].groupby(ff.index[1:].year).sum(min_count=1)
    out["foreign_year"] = {"years": [str(v) for v in yy.index], "names": NAMES, "v": yy.round(2).to_numpy().tolist(), "big": by_big(yy).round(2).to_numpy().tolist()}
    mm = by_big(ff).loc["2026"]
    out["foreign_2026"] = {"d": [f"{x:%m-%d}" for x in mm.index], "v": mm.round(2).to_numpy().tolist()}
    # 자금과 수익률, 누가 먼저인가 (구간 단위, 묶음 42개 순위 상관의 평균)
    pr = pd.DataFrame({b: ret.loc[a + pd.Timedelta(days=1):b].sum() for a, b in zip(ff.index[:-1], ff.index[1:])}).T
    fr = (ff * 1e12 / cap.reindex(ff.index, method="ffill")).iloc[1:]
    ll = []
    for s in (-2, -1, 0, 1, 2):
        v = pd.Series([stats.spearmanr(fr.iloc[i], pr.iloc[i + s], nan_policy="omit")[0] for i in range(len(fr)) if 0 <= i + s < len(pr)])
        ll.append([s, float(v.mean()), float(v.mean() / v.std() * np.sqrt(len(v))), len(v)])
    out["foreign_lead"] = ll
    persist = pd.Series([stats.spearmanr(fr.iloc[i], fr.iloc[i + 1], nan_policy="omit")[0] for i in range(len(fr) - 1)])
    out["foreign_persist"] = [float(persist.mean()), float(persist.mean() / persist.std() * np.sqrt(len(persist)))]
    # 묶음끼리 순위를 매겨 앞으로의 성적을 맞히나
    vs = val.div(val.sum(axis=1), axis=0)
    sigs = {"지난 5일 수익률": ret.rolling(5).sum(), "지난 20일 수익률": ret.rolling(20).sum(), "지난 60일 수익률": ret.rolling(60).sum(), "지난 250일 수익률(최근 20일 제외)": ret.shift(20).rolling(230).sum(),
            "거래대금 몫 증가(5일/60일)": np.log(vs.rolling(5).mean() / vs.rolling(60).mean()), "거래대금 몫 증가(20일/120일)": np.log(vs.rolling(20).mean() / vs.rolling(120).mean()),
            "회전율(거래대금/시총) 20일": (val / cap).rolling(20).mean(), "변동성 60일": ret.rolling(60).std()}
    rows = []
    for n, s in sigs.items():
        for hh in (5, 20):
            rows.append({"name": n, "h": hh, **ic_table(s, ret.rolling(hh).sum().shift(-hh), hh)})
    out["ic"] = rows
    # 거래가 가장 몰린 8개 묶음과 가장 식은 8개 묶음의 다음 20일 성적
    s_, f_ = sigs["거래대금 몫 증가(5일/60일)"], ret.rolling(20).sum().shift(-20)
    f_ = f_.sub(f_.mean(axis=1), axis=0) * 100
    rk_ = s_.rank(axis=1, pct=True)
    q5 = pd.DataFrame({i: f_.where((rk_ > i / 5) & (rk_ <= (i + 1) / 5)).mean(axis=1) for i in range(5)}).dropna().iloc[::20]
    out["crowd"] = {q: (q5 if q == "all" else split(q5, q)).mean().round(3).tolist() for q in ("all", *PERIODS)}
    # 20일마다 하나씩 고르는 시작일을 0~19일로 바꿔 가며 평균 (시작일에 따라 결과가 달라지지 않게)
    day_ = (f_.where(rk_ > .8).mean(axis=1) - f_.where(rk_ <= .2).mean(axis=1)).dropna()
    out["crowd_offsets"] = {q: (lambda o: [float(np.mean([a for a, _ in o])), float(np.mean([b for _, b in o])), float(min(b for _, b in o)), float(max(b for _, b in o))])(
        [(v.mean(), v.mean() / v.std() * np.sqrt(len(v))) for i in range(20) for v in [(day_ if q == "all" else split(day_, q)).iloc[i::20]]]) for q in ("all", *PERIODS)}
    out["crowd_year"] = {str(a): float(b) for a, b in day_.groupby(day_.index.year).mean().items()}
    gap_ = q5[4] - q5[0]
    out["crowd_gap"] = {q: [float(v.mean()), float(v.mean() / v.std() * np.sqrt(len(v))), len(v)] for q, v in (("all", gap_), *((q, split(gap_, q)) for q in PERIODS))}
    out["ic_same"] = ic_table(sigs["거래대금 몫 증가(20일/120일)"], ret.rolling(20).sum(), 20)
    # 충격이 온 주에 어디가 버티고 어디서 빠졌나
    _, f, kw = weekly(d)
    wr = ret.resample("W-FRI").sum(min_count=1)
    wr = wr.sub(wr.mean(axis=1), axis=0) * 100
    wb = pd.DataFrame({b: wr[[g for g in NAMES if GROUPS[g][0] == b]].mean(axis=1) for b in BIGS})
    shocks = [("원/달러 급등", "usdkrw", 1), ("유가 급등", "wti", 1), ("공포지수(VIX) 급등", "vix", 1), ("미국 금리 급등", "us10y", 1), ("미국 금리 급락", "us10y", -1), ("미국 반도체 강세", "sox", 1), ("미국 반도체 약세", "sox", -1), ("구리 급등", "copper", 1)]
    sh = []
    for n, c, sg in shocks:
        i = (f[c] * sg).dropna()
        i = i[i >= i.quantile(.9)].index
        m_ = wb.loc[i]
        sh.append({"name": n, "n": len(i), "kospi": float(kw.reindex(i).mean() * 100), "ret": m_.mean().round(2).tolist(), "t": (m_.mean() / m_.std() * np.sqrt(len(i))).round(2).tolist(),
                   "value": dv.reindex(i).mean().round(2).tolist()})
    out["shock"] = sh
    # 상대강도 회전 그래프: 금요일(마지막은 12-11) 기준 최근 14주
    br = pd.DataFrame({b: (d["cap"][[g for g in NAMES if GROUPS[g][0] == b]].shift(1) * ret[[g for g in NAMES if GROUPS[g][0] == b]]).sum(axis=1) / d["cap"][[g for g in NAMES if GROUPS[g][0] == b]].shift(1).sum(axis=1) for b in BIGS})
    rs = br.sub(k["ret"], axis=0).cumsum()
    x = (rs - rs.rolling(60).mean()) * 100
    yv = x - x.shift(10)
    wk = pd.DatetimeIndex([g.index[-1] for _, g in k["ret"].groupby(pd.Grouper(freq="W-FRI")) if len(g)])[-14:]
    out["rrg"] = {"d": [f"{v:%m-%d}" for v in wk], **{b: [[round(x[b][v], 2), round(yv[b][v], 2)] for v in wk] for b in BIGS}}
    # 업종 순환: 이번 달 1등 묶음은 다음 달에도 1등인가
    mr = ret.resample("ME").sum(min_count=1).loc[:"2026-11"]
    rk = mr.rank(axis=1, pct=True)
    q = np.ceil(rk * 5).clip(1, 5)
    tr = np.zeros((5, 5))
    for i in range(len(q) - 1):
        for g in NAMES:
            if not (np.isnan(q.iloc[i][g]) or np.isnan(q.iloc[i + 1][g])):
                tr[int(q.iloc[i][g]) - 1, int(q.iloc[i + 1][g]) - 1] += 1
    out["rotate"] = (tr / tr.sum(1, keepdims=True)).round(3).tolist()
    return out


# ---------------------------------------------------------------- 6. 예측 후보 검증
def candidates(d: dict) -> pd.DataFrame:
    """그날 아침 9시 전에 알 수 있는 값만으로 만든 변수. 앞 단계에서 찾은 구조를 숫자로 옮긴 것입니다."""
    k, ret, val = d["k"], d["ret"][NAMES], d["value"][NAMES]
    al, kr = aligned(d), {}
    rc = {}
    for i in range(60, len(ret) + 1):
        cc = np.corrcoef(ret.iloc[i - 60:i].fillna(0).to_numpy().T)
        rc[ret.index[i - 1]] = (cc[np.triu_indices(len(cc), 1)].mean(), np.linalg.eigvalsh(cc)[-1] / len(cc))
    rc = pd.DataFrame(rc, index=["a", "b"]).T
    kr["업종끼리 닮은 정도(60일)"], kr["공통 요인의 몫(60일)"] = rc.a, rc.b
    kr["업종 쏠림: 닮은 정도의 20일 변화"] = rc.a.diff(20)
    vs = val.div(val.sum(axis=1), axis=0)
    kr["거래대금 쏠림(20일)"] = (vs ** 2).sum(axis=1).rolling(20).mean()
    kr["메모리 거래대금 몫 변화(20일)"] = vs["메모리"].rolling(5).mean() - vs["메모리"].rolling(60).mean()
    big = pd.DataFrame({b: ret[[g for g in NAMES if GROUPS[g][0] == b]].mean(axis=1) for b in BIGS})
    r20 = big.rolling(20).sum()
    kr["경기민감 − 방어 업종(20일)"] = ret[["석유화학", "철강", "건설기계", "반도체 장비"]].mean(axis=1).rolling(20).sum() - ret[["통신", "담배", "음식료", "한국전력"]].mean(axis=1).rolling(20).sum()
    kr["반도체 − 나머지(20일)"] = r20["반도체·전자"] - r20.drop(columns="반도체·전자").mean(axis=1)
    kr["증권주 상대 강도(20일)"] = (ret["증권"] - ret.mean(axis=1)).rolling(20).sum()
    kr["오른 묶음의 비율(20일)"] = (ret.rolling(20).sum() > 0).mean(axis=1)
    kr["업종 간 격차(20일)"] = ret.rolling(20).sum().std(axis=1)
    kr["장비·소재가 메모리보다 강한 정도(20일)"] = (ret[["반도체 장비", "반도체 소재"]].mean(axis=1) - ret["메모리"]).rolling(20).sum()
    x = pd.DataFrame(kr).reindex(k.index).shift(1)
    g = al.diff()
    b1 = g.usdkrw.shift(1).rolling(250).cov(g.dxy.shift(1)) / g.dxy.shift(1).rolling(250).var()
    won = g.usdkrw.shift(1) - b1.shift(1) * g.dxy.shift(1)
    x["원화만의 약세(20일)"], x["달러 강세(20일)"] = won.rolling(20).sum(), al.dxy.diff(20)
    fac = g[["copper", "us10y", "dxy", "spx"]]
    dem = pd.Series(np.nan, index=k.index)
    for i in range(260, len(k), 20):
        j = pd.concat([g.wti, fac], axis=1).iloc[i - 250:i].dropna()
        co = np.linalg.lstsq(np.column_stack([np.ones(len(j)), j.iloc[:, 1:]]), j.iloc[:, 0], rcond=None)[0]
        dem.iloc[i:i + 20] = (fac.iloc[i:i + 20].to_numpy() @ co[1:])
    x["유가: 수요 몫(20일)"], x["유가: 공급 몫(20일)"] = dem.rolling(20, min_periods=15).sum(), (g.wti - dem).rolling(20, min_periods=15).sum()
    x["구리/금(20일)"] = (al.copper - al.gold).diff(20)
    x["정제마진(20일)"] = ((al.diesel + al.gasoline) / 2 - al.wti).diff(20)
    x["아시아 LNG(20일)"], x["미국 실질금리(20일)"], x["미국 기대인플레이션(20일)"] = al.jkm.diff(20), (al.us10y - al.us_bei).diff(20), al.us_bei.diff(20)
    x["마이크론 상대 강도(20일)"], x["미국 신용 스프레드"], x["미국 반도체 상대 강도(20일)"] = al.mu.diff(20), al.us_credit, al.sox.diff(20)
    y = korea_change(d)
    for c, n in (("export", "수출 증가율의 3개월 변화"), ("cpi", "물가 상승률의 3개월 변화"), ("emp", "취업자 증가율의 3개월 변화"), ("cpi_elec", "전기·가스 요금의 3개월 변화")):
        v = y[c].diff(3).dropna()
        at = pd.DatetimeIndex([m + pd.offsets.MonthBegin(1) + pd.Timedelta(days=MONTHLY[c][6]) for m in v.index])
        x[n] = pd.Series(v.to_numpy(), index=at).reindex(k.index.union(at)).sort_index().ffill(limit=45).reindex(k.index)
    return x.loc["2017-03":]


def predict(d: dict) -> dict:
    from index_horizon_correlation import period
    from index_long_inputs import grade, shift_test, walk
    x, ret, out = candidates(d), d["k"]["ret"], {}
    x.to_csv(OUT / "candidates_daily.csv", encoding="utf-8-sig", index_label="date")
    tg = {}
    for h in (1, 5, 10, 20):
        lead = pd.DataFrame({i: ret.shift(-i) for i in range(h)})
        tg["cum", h], tg["size", h] = lead.sum(axis=1, skipna=False), lead.abs().mean(axis=1, skipna=False)
    rows = []
    for (kind, h), t_ in tg.items():
        t_ = t_.reindex(x.index)
        full = x.dropna()
        tr = split(full, "train").iloc[: -h]
        s = shift_test(tr, t_.reindex(tr.index))
        for c in x:
            r = {q: float(period(x[c], q, h).corr(t_, method="spearman")) for q in PERIODS}
            rows.append({"kind": kind, "h": h, "name": c, **r, "p": float(s.p[c]), "p_all": float(s.p_all[c])})
    R = pd.DataFrame(rows)
    sg = np.sign(R[list(PERIODS)])
    R["hold"] = sg.eq(sg.train, axis=0).all(axis=1) & (R.p_all < .05) & (R[list(PERIODS)].abs() >= .05).all(axis=1)
    R["near"] = sg.eq(sg.train, axis=0).all(axis=1) & (R.p < .05) & (R[list(PERIODS)].abs() >= .05).all(axis=1)
    R.to_csv(OUT / "predict_tests.csv", index=False, encoding="utf-8-sig")
    out["tests"], out["n"] = R.round(4).to_dict("records"), {f"{a}": [int(g.hold.sum()), int(g.near.sum()), len(g)] for a, g in R.groupby("kind")}
    vol = pd.DataFrame({"vol5": ret.abs().rolling(5).mean(), "vol20": ret.abs().rolling(20).mean(), "vol60": ret.abs().rolling(60).mean()}).shift(1).join(aligned(d)[["vix"]]).join(aligned(d)["vkospi"].shift(1)).reindex(x.index)
    sets = {"새 변수 전체": x, "변동성만": vol, "변동성+새 변수": vol.join(x)}
    # LightGBM 은 특수문자가 든 변수 이름을 받지 않아 번호로 바꿔 넣습니다
    sets = {n: v.set_axis([f"x{i}" for i in range(v.shape[1])], axis=1) for n, v in sets.items()}

    def one(kind: str, h: int, nm: str, m: str) -> dict:
        xx = sets[nm]
        return {"kind": kind, "h": h, "set": nm, "model": m, **{a: float(b) for a, b in grade(walk(xx, tg[kind, h].reindex(xx.index), h, m), h).items()}}
    w = Parallel(n_jobs=4, prefer="threads")(delayed(one)(*k_, nm, m) for k_ in tg for nm in sets for m in ("ridge", "lgbm"))
    out["walk"] = w
    pd.DataFrame(w).to_csv(OUT / "predict_walk.csv", index=False, encoding="utf-8-sig")
    return out


PAGE = Path(__file__).resolve().parents[1] / "docs" / "analysis" / "deep_eda.html"


def short(v):
    """소수 4자리로 줄이고, 숫자가 아닌 값(NaN)은 빈 값으로 바꿉니다."""
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [short(x) for x in v]
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else round(v, 4)
    return v


def fill_page() -> None:
    """저장된 결과를 모아 보여 주는 페이지의 자료(const D=...)를 새로 바꿉니다."""
    if not PAGE.exists():
        return
    d = {n: json.loads((OUT / f"result_{n}.json").read_text(encoding="utf-8")) for n in STEPS}
    d["names"], d["big"] = NAMES, {g: b for g, (b, _) in GROUPS.items()}
    data = "const D=" + json.dumps(short(d), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + ";"
    html = re.sub(r"^const D=.*;$", lambda _: data, PAGE.read_text(encoding="utf-8"), count=1, flags=re.M)
    PAGE.write_text(html, encoding="utf-8")
    print("페이지:", PAGE)


def dump(name: str, obj: dict) -> None:
    (OUT / f"result_{name}.json").write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")
    print("저장:", name, flush=True)


STEPS = {"why": why, "chain": chain, "macro": macro, "korea": korea, "flow": flow, "predict": predict}

if __name__ == "__main__":
    data = load()
    for n in sys.argv[1:] or STEPS:
        dump(n, STEPS[n](data))
    fill_page()
