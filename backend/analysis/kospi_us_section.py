"""KOSPI 분석 페이지에 덧붙이는 'KOSPI와 미국 시장의 관계' 칸을 만듭니다.

날짜 맞추기(미래 정보 차단)가 이 파일의 핵심입니다.
미국 장은 한국 시간으로 다음 날 새벽 6시쯤 끝납니다. 그래서 한국 거래일 t 의 '전날 밤 미국 변화'는
't 보다 날짜가 앞선 마지막 미국 종가'와 '직전 한국 거래일보다 날짜가 앞선 마지막 미국 종가'의 차이로 구합니다.
이 값은 t 일 한국 장이 열리기 전에 이미 알려진 값입니다.

build() 가 (차트 묶음, HTML) 을 돌려줍니다. 선 그래프는 한국 거래일 달력을 쓰므로 차트 안에 dates 를 따로 넣습니다.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

import config as cfg
import relations as rel
from eda_krx7 import fig, stat, tile, vals
from page import table

US_CSV = cfg.OUT_DIR / "nasdaq_daily_2016_2026.csv"
KR_CSV = cfg.OUT_DIR / "kospi_daily_2016_2026.csv"
# 이름 -> (미국 표의 수준 열, 로그 변화로 볼지). 금리는 차분(%p), 나머지는 로그 변화입니다.
US_LEVELS: dict[str, tuple[str, bool]] = {
    "NASDAQ": ("close", True), "반도체(SOX)": ("sox_close", True), "S&P 500": ("spx_close", True),
    "VIX": ("vix", True), "달러 인덱스": ("dxy", True), "10년 금리": ("dgs10", False),
}
KR = ["KOSPI", "KOSDAQ"]
HORIZONS = (5, 10)  # 다음 날부터 며칠 동안의 누적 수익률을 볼지
ROLL = (250, 60)


def neg(text: str) -> str:
    """숫자 앞의 빼기 기호를 읽기 쉬운 기호(−)로 바꾸고, 반올림해서 0 이 된 값의 부호를 뗍니다."""
    text = re.sub(r"(?<![\d\w])-(?=\d)", "−", text)
    return re.sub(r"[+−](0\.0+)(?!\d)", r"\1", text)


def overnight_us(kr_dates: pd.DatetimeIndex, us: pd.DataFrame) -> pd.DataFrame:
    """한국 거래일마다 '그날 장이 열리기 전에 알려진 미국 변화'를 만듭니다.

    us: 날짜를 인덱스로 한 미국 수준 표(US_LEVELS 의 열). 한국 날짜 t 에는 날짜가 t 보다 앞선(같은 날은 제외) 마지막 미국 값만 붙입니다.
    돌려주는 표: US_LEVELS 이름별 변화와, 새 미국 장이 있었는지(new_session).
    """
    left = pd.DataFrame({"date": kr_dates})
    right = us[[col for col, _ in US_LEVELS.values()]].ffill().reset_index(names="us_date")
    m = pd.merge_asof(left, right, left_on="date", right_on="us_date", allow_exact_matches=False).set_index("date")
    out = pd.DataFrame(index=m.index)
    for name, (col, use_log) in US_LEVELS.items():
        out[name] = (np.log(m[col]) if use_log else m[col]).diff()
    out["new_session"] = m["us_date"].ne(m["us_date"].shift())
    out.loc[m["us_date"].isna() | m["us_date"].shift().isna(), list(US_LEVELS)] = np.nan
    return out


def next_us_session(kr_dates: pd.DatetimeIndex, us: pd.DataFrame) -> pd.DataFrame:
    """한국 거래일 t 의 장이 끝난 뒤 처음 열리는 미국 장(날짜가 t 이상인 첫 미국 거래일)의 수익률을 붙입니다."""
    right = pd.DataFrame({"us_date": us.index, "NASDAQ (종가→종가)": us["ret"].to_numpy(),
                          "NASDAQ (시가→종가)": np.log(us["close"] / us["open"]).to_numpy(),
                          "반도체(SOX) (종가→종가)": us["sox_ret"].to_numpy(), "S&P 500 (종가→종가)": us["spx_ret"].to_numpy()})
    m = pd.merge_asof(pd.DataFrame({"date": kr_dates}), right, left_on="date", right_on="us_date", direction="forward")
    m = m[~m["us_date"].duplicated(keep="last")]  # 미국 장 하나에는 가장 가까운 한국 거래일 하나만 짝짓습니다
    return m.dropna(subset=["us_date"]).set_index("date").drop(columns="us_date")


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """한국 거래일 달력에 맞춘 표와, 한국 → 미국 방향을 볼 표를 만듭니다."""
    kr = pd.read_csv(KR_CSV, parse_dates=["date"]).set_index("date")
    us = pd.read_csv(US_CSV, parse_dates=["date"]).set_index("date")
    p = overnight_us(kr.index, us)
    p["KOSPI"], p["KOSDAQ"] = kr["ret"], kr["kosdaq_ret"]
    p["gap"] = np.log(kr["open"] / kr["close"].shift())  # 전날 종가 → 오늘 시가
    p["intraday"] = np.log(kr["close"] / kr["open"])  # 오늘 시가 → 오늘 종가
    for k in KR:
        p[f"{k}_next1"] = p[k].shift(-1)
        for h in HORIZONS:
            p[f"{k}_next{h}"] = p[k].rolling(h).sum().shift(-h)  # t+1 ~ t+h 의 합
    rev = next_us_session(kr.index, us).join(kr[["ret", "kosdaq_ret"]].rename(columns={"ret": "KOSPI", "kosdaq_ret": "KOSDAQ"}))
    return p, rev


def corr_hac(y: pd.Series, x: pd.Series, lags: int) -> tuple[float, float, int]:
    """상관계수와, 날짜가 겹치는 것을 감안한(HAC) 기울기의 t 값, 표본 수."""
    z = pd.concat([y, x], axis=1).dropna()
    res = sm.OLS(z.iloc[:, 0], sm.add_constant(z.iloc[:, 1])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(z.iloc[:, 0].corr(z.iloc[:, 1])), float(res.tvalues.iloc[1]), int(len(z))


def granger_aligned(p: pd.DataFrame) -> pd.DataFrame:
    """올바른 날짜 맞춤에서 세 가지 앞뒤 관계를 1일 시차 그랜저 검정으로 보고 FDR 로 보정합니다.

    same: 전날 밤 미국 → 같은 날 국내 (국내[t] ~ 국내[t-1] + 미국밤[t])
    next: 전날 밤 미국 → 다음 날 국내 (국내[t+1] ~ 국내[t] + 미국밤[t])
    rev : 국내 → 그날 밤 미국        (미국밤[t+1] ~ 미국밤[t] + 국내[t])
    """
    rows = []
    for u in US_LEVELS:
        for k in KR:
            pairs = {"same": (p[k], p[u].shift(-1), u, k), "next": (p[k], p[u], u, k), "rev": (p[u], p[k], k, u)}
            for kind, (effect, cause, c_name, e_name) in pairs.items():
                z = pd.concat([effect, cause], axis=1).dropna()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = grangercausalitytests(z.to_numpy(), maxlag=[1])
                f, pv = res[1][0]["ssr_ftest"][:2]
                rows.append({"kind": kind, "cause": c_name, "effect": e_name, "f": f, "p": pv, "n": len(z),
                             "coef": rel.lag_coef(z.iloc[:, 0].to_numpy(), z.iloc[:, 1].to_numpy())})
    out = pd.DataFrame(rows)
    reject, p_adj, *_ = multipletests(out["p"], alpha=cfg.FDR_ALPHA, method="fdr_bh")
    out["p_fdr"], out["significant"] = p_adj, reject
    return out


def build() -> tuple[dict, str]:
    """차트 묶음(us_ 로 시작하는 이름)과 HTML(칸 두 개)을 돌려줍니다."""
    p, rev = load_panel()
    us_names = list(US_LEVELS)
    ok = p.dropna(subset=["KOSPI", "KOSDAQ", *us_names])
    n, first, last = len(ok), ok.index[0], ok.index[-1]
    no_new = int((~ok.new_session).sum())
    dates = [f"{ts:%Y-%m-%d}" for ts in p.index]
    charts: dict[str, dict] = {}
    nq = ok["NASDAQ"]

    # ---------- (가) 같은 날, (나) 다음 날 이후 ----------
    same = {k: ok[us_names].corrwith(ok[k]) for k in KR}
    nxt = {k: ok[us_names].corrwith(ok[f"{k}_next1"]) for k in KR}
    gap_c, gap_t, _ = corr_hac(ok["gap"], nq, 1)
    intra_c, intra_t, _ = corr_hac(ok["intraday"], nq, 1)
    same_c, same_t, _ = corr_hac(ok["KOSPI"], nq, 1)
    hz = {1: corr_hac(ok["KOSPI_next1"], nq, 1), **{h: corr_hac(ok[f"KOSPI_next{h}"], nq, h) for h in HORIZONS}}
    hz_kq = {1: corr_hac(ok["KOSDAQ_next1"], nq, 1), **{h: corr_hac(ok[f"KOSDAQ_next{h}"], nq, h) for h in HORIZONS}}
    calm = ok[~((ok.index >= "2020-02-01") & (ok.index <= "2020-04-30"))]
    next1_calm = float(calm["KOSPI_next1"].corr(calm["NASDAQ"]))
    r2_same = same_c ** 2 * 100
    moved = ok[ok.new_session & (nq != 0)]  # 방향 비교는 새 미국 장이 있었던 날만 봅니다
    hit_same = float((np.sign(moved["KOSPI"]) == np.sign(moved["NASDAQ"])).mean() * 100)
    hit_next = float((np.sign(moved["KOSPI_next1"]) == np.sign(moved["NASDAQ"]))[moved["KOSPI_next1"].notna()].mean() * 100)

    roll = {w: p["NASDAQ"].rolling(w).corr(p["KOSPI"]) for w in ROLL}
    r250 = roll[250].dropna()
    charts["us_roll"] = {"type": "line", "dates": dates, "dec": 2, "unit": "", "ref": 0, "series": [
        {"name": f"{ROLL[0]}일 이동 상관", "role": "accent", "v": vals(roll[ROLL[0]], 2)},
        {"name": f"{ROLL[1]}일 이동 상관", "role": "muted", "v": vals(roll[ROLL[1]], 2)}]}
    lim = float(np.ceil(max(same["KOSPI"].abs().max(), same["KOSDAQ"].abs().max()) * 10) / 10)
    order = same["KOSPI"].sort_values(ascending=False).index
    charts["us_same"] = {"type": "hbar", "cats": list(order), "v": vals(same["KOSPI"][order], 2), "lim": lim, "dec": 2, "vdec": 2, "tdec": 1,
                         "tip": "같은 날 KOSPI 수익률과의 상관"}
    charts["us_next"] = {"type": "hbar", "cats": list(order), "v": vals(nxt["KOSPI"][order], 2), "lim": lim, "dec": 2, "vdec": 2, "tdec": 1,
                         "tip": "다음 날 KOSPI 수익률과의 상관"}
    hz_cats = ["같은 날", "시가 갭", "장중", "다음 날", *[f"이후 {h}일" for h in HORIZONS]]
    hz_vals = [same_c, gap_c, intra_c, hz[1][0], *[hz[h][0] for h in HORIZONS]]
    charts["us_horizon"] = {"type": "bar", "cats": hz_cats, "v": [round(v, 2) for v in hz_vals], "dec": 2, "sign": True,
                            "tips": ["같은 날 종가→종가 (t−1 종가 → t 종가)", "시가 갭 (t−1 종가 → t 시가)", "장중 (t 시가 → t 종가)",
                                     "다음 날 (t 종가 → t+1 종가)", *[f"다음 날부터 {h}거래일 누적 (t 종가 → t+{h} 종가)" for h in HORIZONS]]}
    hz_rows = [["같은 날 종가→종가 (t)", neg(f"{same_c:+.2f}"), neg(f"{same_t:+.1f}"), "개장 전에 이미 알려진 정보에 대한 반응"],
               ["시가 갭 (전날 종가→t 시가)", neg(f"{gap_c:+.2f}"), neg(f"{gap_t:+.1f}"), "장이 열리는 순간 가격에 반영된 몫"],
               ["장중 (t 시가→t 종가)", neg(f"{intra_c:+.2f}"), neg(f"{intra_t:+.1f}"), "장이 열린 뒤에 남은 몫"],
               ["다음 날 (t+1)", neg(f"{hz[1][0]:+.2f}"), neg(f"{hz[1][1]:+.1f}"), "정직한 예측 점검"],
               *[[f"이후 {h}일 누적 (t+1~t+{h})", neg(f"{hz[h][0]:+.2f}"), neg(f"{hz[h][1]:+.1f}"), "정직한 예측 점검"] for h in HORIZONS]]
    weak = all(abs(hz[h][1]) < 1.96 for h in hz)

    # ---------- (다) 반대 방향 ----------
    rv = rev.dropna()
    rev_c = {c: corr_hac(rv[c], rv["KOSPI"], 1) for c in rv.columns if c not in KR}
    charts["us_rev"] = {"type": "hbar", "cats": list(rev_c), "v": [round(v[0], 2) for v in rev_c.values()], "lim": lim, "dec": 2, "vdec": 2,
                        "tdec": 1, "tip": "그날 KOSPI 수익률과의 상관"}
    rc_cc, rc_oc = rev_c["NASDAQ (종가→종가)"], rev_c["NASDAQ (시가→종가)"]

    t_link = tile(
        "us-link", "dark", "추가 · 미국 시장 자료", "KOSPI와 미국 시장의 관계",
        "전날 밤 미국 시장의 움직임과 국내 지수 수익률을, 시간 순서를 지켜서 견주어 봤습니다.",
        [stat(neg(f"{same_c:+.2f}"), "(가) 전날 밤 NASDAQ 수익률과 같은 날 KOSPI 수익률의 상관"),
         stat(neg(f"{intra_c:+.2f}"), "그중 장이 열린 뒤(시가→종가) 수익률과의 상관"),
         stat(neg(f"{hz[1][0]:+.2f}"), "(나) 전날 밤 NASDAQ 수익률과 다음 날 KOSPI 수익률의 상관"),
         stat(neg(f"{rc_oc[0]:+.2f}"), "(다) KOSPI 수익률과 그날 밤 NASDAQ 장중(시가→종가) 수익률의 상관")],
        [f"<strong>날짜 맞추기:</strong> 미국 장은 한국 시간으로 다음 날 새벽에 끝납니다. 그래서 국내 거래일 t의 '전날 밤 미국 변화'는 날짜가 t보다 앞선 마지막 미국 종가까지만 써서 만들었습니다. "
         f"t일 국내 장이 열리기 전에 이미 알려진 값입니다. 국내 시장 자료와 미국 시장 자료가 겹치는 {first.year}~{last.year}년, 국내 거래일 {n:,}일로 계산했습니다"
         f"(그 사이 미국 장이 열리지 않아 변화가 0인 날 {no_new}일 포함).",
         neg(f"<strong>(가) 같은 날:</strong> 전날 밤 NASDAQ 수익률과 그날 KOSPI 수익률(전날 종가→오늘 종가)의 상관은 {same_c:+.2f}입니다. "
             f"그런데 이 가운데 시가 갭(전날 종가→오늘 시가)과의 상관이 {gap_c:+.2f}이고, 장이 열린 뒤의 수익률(시가→종가)과의 상관은 {intra_c:+.2f}입니다. "
             "미국 소식은 대부분 장이 열리는 순간 가격에 이미 들어갑니다. 전날 종가에 '내일 종가'를 맞힌 것이 아니라, 밤사이 나온 소식에 국내 시장이 반응한 것입니다."),
         neg(f"<strong>(나) 다음 날 이후:</strong> t일 개장 전에 알려진 NASDAQ 수익률과 다음 날(t+1) KOSPI 수익률의 상관은 {hz[1][0]:+.2f}(t값 {hz[1][1]:+.1f}), "
             + ", ".join(f"이후 {h}일 누적과는 {hz[h][0]:+.2f}(t값 {hz[h][1]:+.1f})" for h in HORIZONS) + "입니다. "
             + ("t값이 모두 2보다 작아 0과 구분되지 않습니다. " if weak else "t값이 2를 넘는 기간이 있지만 상관의 크기는 작습니다. ")
             + f"방향만 보면 같은 날은 {hit_same:.0f}%가 NASDAQ과 같은 방향이었고, 다음 날은 {hit_next:.0f}%였습니다. "
             f"2020년 2~4월을 빼면 다음 날 상관은 {next1_calm:+.2f}입니다."),
         neg(f"<strong>(다) 반대 방향:</strong> t일 KOSPI 수익률과 그 뒤 처음 열리는 미국 장의 NASDAQ 수익률(종가→종가)의 상관은 {rc_cc[0]:+.2f}(t값 {rc_cc[1]:+.1f})입니다. "
             f"다만 이 미국 수익률에는 국내 장과 같은 시간대에 움직인 선물 가격이 들어 있습니다. 국내 장이 끝난 뒤의 움직임만 담은 NASDAQ 시가→종가 수익률과는 {rc_oc[0]:+.2f}(t값 {rc_oc[1]:+.1f})입니다. "
             + ("KOSPI가 그날 밤 미국 장중 움직임을 앞서 알려 준다는 증거는 없습니다." if abs(rc_oc[1]) < 1.96 else "크기가 작아 그대로 예측에 쓰기는 어렵습니다.")),
         neg(f"(가)의 상관은 시기에 따라 달랐습니다. {ROLL[0]}일 이동 상관은 {r250.min():+.2f}({r250.idxmin().year}년 {r250.idxmin().month}월)에서 {r250.max():+.2f}({r250.idxmax().year}년 {r250.idxmax().month}월) 사이였고, 마지막 값은 {r250.iloc[-1]:+.2f}입니다."),
         neg(f"전날 밤 미국 변수 가운데 같은 날 KOSPI와 상관이 가장 큰 것은 {same['KOSPI'].abs().idxmax()}({same['KOSPI'][same['KOSPI'].abs().idxmax()]:+.2f})입니다. "
             f"KOSDAQ도 비슷합니다(NASDAQ {same['KOSDAQ']['NASDAQ']:+.2f}, 다음 날 {nxt['KOSDAQ']['NASDAQ']:+.2f}). "
             f"(가)의 상관을 설명력으로 바꾸면 {r2_same:.0f}%입니다. 나머지 {100 - r2_same:.0f}%는 미국 움직임과 무관하게 움직였습니다."),
         "정리하면, 전날 밤 미국 시장은 '오늘 시가가 어디서 시작할지'는 잘 알려 주지만, 그 뒤의 수익률은 거의 알려 주지 않습니다. "
         "예측 모델에 넣는다면 종가→종가 정확도가 올라가도 그것은 개장 전 정보를 쓴 결과라는 점을 함께 적어야 합니다."],
        [fig("us_horizon", "전날 밤 NASDAQ 수익률과 KOSPI 수익률의 상관", "왼쪽 셋은 같은 날(t), 오른쪽 셋은 다음 날 이후. 회색은 음수", wide=True),
         fig("us_roll", "(가)의 이동 상관", "전날 밤 NASDAQ 수익률과 같은 날 KOSPI 수익률, 점선은 0", wide=True),
         fig("us_same", "(가) 같은 날 KOSPI와의 상관", "전날 밤 미국 변화 기준"),
         fig("us_next", "(나) 다음 날 KOSPI와의 상관", "왼쪽 그림과 같은 눈금"),
         fig("us_rev", "(다) KOSPI와 그 뒤 첫 미국 장의 상관", "KOSPI 수익률(t) 기준, 같은 눈금", wide=True),
         table(["KOSPI 수익률의 구간", "전날 밤 NASDAQ과의 상관", "t값", "뜻"], hz_rows, {1, 2})])

    # ---------- 그랜저 + 파급효과 ----------
    gr = granger_aligned(ok)
    label = {"same": "전날 밤 미국 → 같은 날 국내", "next": "전날 밤 미국 → 다음 날 국내", "rev": "국내 → 그날 밤 미국"}
    cnt = {k: (int(gr[gr.kind == k].significant.sum()), int((gr.kind == k).sum())) for k in label}
    show = pd.concat([gr[gr.kind == k].sort_values("p").head(4) for k in label])
    g_rows = [[label[r.kind], r.cause, r.effect, f"{r.f:.1f}", f"{r.p_fdr:.4f}", "유의" if r.significant else "유의하지 않음",
               "같은 방향" if r.coef > 0 else "반대 방향"] for r in show.itertuples()]
    nxt_sig = gr[(gr.kind == "next") & gr.significant]
    rev_sig = gr[(gr.kind == "rev") & gr.significant]

    sys_names = ["KOSPI", "KOSDAQ", "NASDAQ", "반도체(SOX)", "VIX", "달러 인덱스"]
    conn = rel.static_connectedness(ok[sys_names], 1)
    sm_ = conn["summary"].set_index("name")
    tb = conn["table"]
    net = sm_.net.sort_values(ascending=False)
    us_part = ["NASDAQ", "반도체(SOX)", "VIX", "달러 인덱스"]
    from_us = {k: float(tb.loc[k, us_part].sum()) for k in KR}
    to_us = {k: float(tb.loc[us_part, k].sum()) for k in KR}
    off = tb.to_numpy()[~np.eye(len(tb), dtype=bool)]
    charts["us_conn_heat"] = {"type": "heat", "labels": sys_names, "xlabels": sys_names, "z": [vals(row, 1) for _, row in tb.iterrows()],
                              "lo": 0, "hi": float(np.ceil(off.max())), "dec": 1, "unit": "%", "row": "받는 쪽: ", "col": "주는 쪽: "}
    charts["us_conn_net"] = {"type": "hbar", "cats": list(net.index), "v": vals(net, 1), "lim": float(np.ceil(net.abs().max() / 10) * 10),
                             "dec": 1, "vdec": 1, "tdec": 0, "unit": "%p", "tip": "NET"}
    n_tests = len(gr)
    t_test = tile(
        "us-test", "light", "추가 · 선행 관계와 파급효과", "미국이 먼저인가, 국내가 먼저인가",
        "같은 날짜 맞춤으로 앞뒤 관계를 검정하고, 여섯 변수 사이의 파급효과를 계산했습니다.",
        [stat(f"{cnt['same'][0]}/{cnt['same'][1]}", "전날 밤 미국 → 같은 날 국내: 유의한 쌍 (FDR 5%)"),
         stat(f"{cnt['next'][0]}/{cnt['next'][1]}", "전날 밤 미국 → 다음 날 국내: 유의한 쌍"),
         stat(f"{cnt['rev'][0]}/{cnt['rev'][1]}", "국내 → 그날 밤 미국: 유의한 쌍"),
         stat(f"{from_us['KOSPI']:.0f}%", "KOSPI 변동 가운데 미국 변수 네 개가 설명하는 몫")],
        [f"미국 변수 {len(us_names)}개와 국내 지수 2개(KOSPI, KOSDAQ) 사이를 세 가지 방향으로 검정했습니다(1일 시차 그랜저 검정, 모두 {n_tests}쌍, 거짓 발견 비율 FDR 5%로 보정). "
         "그랜저 검정은 '원인'이 아니라 '앞선 값이 뒤의 값을 설명하는 데 도움이 되는가'를 봅니다.",
         f"<strong>전날 밤 미국 → 같은 날 국내</strong>는 {cnt['same'][1]}쌍 중 {cnt['same'][0]}쌍이 유의합니다. 위 (가)와 같은 내용으로, 개장 전에 알려진 소식에 국내 시장이 반응한다는 뜻입니다.",
         f"<strong>전날 밤 미국 → 다음 날 국내</strong>는 {cnt['next'][1]}쌍 중 {cnt['next'][0]}쌍이 유의합니다. "
         + ("어제 개장 전에 이미 알려진 미국 움직임이 오늘 국내 수익률을 더 설명한다는 증거는 없습니다."
            if not len(nxt_sig) else
            "유의한 쌍은 " + ", ".join(f"{r.cause} → {r.effect}({'같은' if r.coef > 0 else '반대'} 방향)" for r in nxt_sig.itertuples())
            + f"입니다. 다만 이 쌍들의 단순 상관은 크기가 {max(abs(nxt[r.effect][r.cause]) for r in nxt_sig.itertuples()):.2f} 이하로 작습니다. "
            "통계적으로 0과 구분된다는 것과 예측에 쓸 만큼 크다는 것은 다릅니다."),
         f"<strong>국내 → 그날 밤 미국</strong>은 {cnt['rev'][1]}쌍 중 {cnt['rev'][0]}쌍이 유의합니다. "
         + ("국내 지수가 그날 밤 미국 시장을 앞서 알려 준다는 증거는 없습니다." if not len(rev_sig) else
            "다만 여기서 쓴 미국 변화(종가→종가)에는 국내 장과 같은 시간대의 움직임이 섞여 있어, 국내 시장이 미국을 이끈다고 읽으면 안 됩니다. "
            + neg(f"국내 장이 끝난 뒤만 본 (다)의 상관은 {rc_oc[0]:+.2f}였습니다.")),
         neg(f"<strong>파급효과:</strong> 여섯 변수(VAR 시차 1, 예측기간 {cfg.GFEVD_H}일)의 전체 연결성은 {conn['total']:.1f}%입니다. "
             f"KOSPI 변동 가운데 미국 변수 네 개의 충격이 설명하는 몫은 {from_us['KOSPI']:.1f}%, KOSDAQ은 {from_us['KOSDAQ']:.1f}%입니다. "
             f"거꾸로 미국 변수 네 개의 변동 가운데 KOSPI 충격이 설명하는 몫은 평균 {to_us['KOSPI'] / len(us_part):.1f}%입니다. "
             f"NET은 {net.index[0]} {net.iloc[0]:+.1f}%p가 가장 크고 {net.index[-1]} {net.iloc[-1]:+.1f}%p가 가장 작습니다."),
         "이 표는 한 줄(국내 거래일 하루)에 '전날 밤 미국 변화'와 '그날 국내 수익률'을 함께 놓고 계산합니다. 그래서 여기서 미국이 주는 몫은 대부분 (가)의 '개장 전 소식에 대한 반응'입니다. "
         "이 방법은 같은 줄 안에서 누가 먼저인지를 구분하지 않고, 국내 장 시간대의 소식은 그날 밤 미국 종가에도 들어가므로 국내가 미국에 주는 몫도 0이 아니게 나옵니다. "
         "며칠에 걸쳐 돈이 옮겨 가는 경로나, 내일 수익률을 맞힐 수 있다는 뜻이 아닙니다."],
        [fig("us_conn_heat", "파급효과 표", "행: 받는 쪽, 열: 주는 쪽, 단위 %. 대각선은 자기 자신", wide=True),
         fig("us_conn_net", "변수별 순 파급 (NET)", "양수: 주는 쪽, 음수: 받는 쪽", wide=True),
         table(["방향", "앞서는 쪽", "뒤따르는 쪽", "F 통계량", "보정 p값", "판정", "부호"], g_rows, {3, 4})])
    return charts, t_link + t_test


if __name__ == "__main__":
    c, h = build()
    print(len(c), len(h))
