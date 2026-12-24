"""KOSPI EDA 에 붙이는 '미국 시장' 칸을 만듭니다.

미국 장은 한국 시각으로 다음 날 새벽에 끝납니다. 그래서 국내 거래일 t 에는 't 보다 앞선 미국 날짜'의 값만 붙입니다
(미래 정보가 섞이지 않게). 이렇게 붙인 값을 이 파일에서는 '전날 밤 미국' 이라고 부릅니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_paths import PROCESSED_DIR
from eda_krx7 import fig, stat, tile, vals

US = {"close": "NASDAQ", "sox_close": "필라델피아 반도체", "spx_close": "S&P 500", "vix": "VIX", "dxy": "달러 인덱스", "dgs10": "미국 10년 금리"}


def aligned() -> pd.DataFrame:
    """국내 거래일마다 KOSPI 종가와, 그날 장이 열리기 전에 이미 알려진 미국 값(수준)을 붙인 표."""
    kr = pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", parse_dates=["date"])[["date", "close", "ret"]]
    kr = kr.rename(columns={"close": "kospi", "ret": "kospi_ret"}).sort_values("date")
    us = pd.read_csv(PROCESSED_DIR / "nasdaq_daily_2016_2026.csv", parse_dates=["date"]).sort_values("date")
    out = kr
    for col in US:
        level = us[["date", col]].dropna()
        out = pd.merge_asof(out, level, on="date", allow_exact_matches=False)  # 같은 날짜의 미국 값은 아직 모르므로 쓰지 않습니다
    return out.set_index("date")


def build() -> tuple[dict, str, str]:
    """(차트, 칸 HTML, 목차에 넣을 링크) 를 돌려줍니다. 선 그래프는 자기 날짜를 함께 담습니다."""
    d = aligned().dropna()
    dates = [f"{x:%Y-%m-%d}" for x in d.index]
    chg = pd.DataFrame({name: (d[col].diff() if col == "dgs10" else np.log(d[col]).diff()) for col, name in US.items()})
    r = d["kospi_ret"]
    same = chg.corrwith(r)                    # 전날 밤 미국 움직임 vs 그날 KOSPI 수익률
    nxt = chg.corrwith(r.shift(-1))           # 전날 밤 미국 움직임 vs 다음 날 KOSPI 수익률
    charts: dict[str, dict] = {}
    base = d.iloc[0]
    lv = pd.concat([d.kospi / base.kospi, d.close / base.close, d.sox_close / base.sox_close]) * 100
    ticks = [float(50 * 2 ** k) for k in range(12) if lv.min() / 2 < 50 * 2 ** k < lv.max() * 2]   # 로그 눈금: 50, 100, 200, ...
    charts["kus_level"] = {"type": "line", "dates": dates, "log": True, "dec": 0, "ticks": ticks, "series": [
        {"name": "KOSPI", "role": "accent", "v": vals(d.kospi / base.kospi * 100, 1)},
        {"name": "NASDAQ", "role": "ink", "v": vals(d.close / base.close * 100, 1)},
        {"name": "필라델피아 반도체", "role": "muted", "v": vals(d.sox_close / base.sox_close * 100, 1)}]}
    order = same.abs().sort_values(ascending=False).index
    charts["kus_same"] = {"type": "hbar", "cats": list(order), "v": vals(same[order], 3), "lim": 0.6, "dec": 3, "vdec": 2, "tdec": 1}
    charts["kus_next"] = {"type": "hbar", "cats": list(order), "v": vals(nxt[order], 3), "lim": 0.6, "dec": 3, "vdec": 2, "tdec": 1}
    roll = pd.DataFrame({"NASDAQ": r.rolling(250).corr(chg["NASDAQ"]), "필라델피아 반도체": r.rolling(250).corr(chg["필라델피아 반도체"])})
    charts["kus_roll"] = {"type": "line", "dates": dates, "dec": 2, "ref": 0, "series": [
        {"name": "전날 밤 NASDAQ", "role": "accent", "v": vals(roll["NASDAQ"], 3)},
        {"name": "전날 밤 필라델피아 반도체", "role": "ink", "v": vals(roll["필라델피아 반도체"], 3)}]}
    yr = pd.DataFrame({"KOSPI": d.kospi, "NASDAQ": d.close, "필라델피아 반도체": d.sox_close}).groupby(d.index.year).last()
    first = pd.DataFrame({"KOSPI": [base.kospi], "NASDAQ": [base.close], "필라델피아 반도체": [base.sox_close]})
    yret = (pd.concat([first, yr]).pct_change().iloc[1:] * 100)
    yret.index = yr.index
    charts["kus_year"] = {"type": "heat", "labels": list(yret.columns), "xlabels": [str(y) for y in yret.index],
                          "z": [vals(yret[c], 0) for c in yret.columns], "lo": 0, "hi": float(np.nanpercentile(yret.abs().to_numpy(), 90)),
                          "dec": 0, "unit": "%", "row": "", "col": "연도: "}
    last = d.iloc[-1]
    up = chg["NASDAQ"] > 0
    agree = float((np.sign(chg["NASDAQ"]) == np.sign(r)).mean() * 100)
    n = int(chg.dropna().shape[0])
    html = tile(
        "us", "light", "09 · 미국 시장", "미국 시장과 KOSPI",
        "국내 장이 열리기 전에 이미 끝난 미국 장의 움직임을 KOSPI 옆에 놓았습니다.",
        [stat(f"{last.kospi / base.kospi:.1f}배", f"KOSPI ({d.index[0]:%Y-%m} 이후)"),
         stat(f"{last.close / base.close:.1f}배", "NASDAQ (같은 기간)"),
         stat(f"{last.sox_close / base.sox_close:.1f}배", "필라델피아 반도체 지수 (같은 기간)"),
         stat(f"{same['NASDAQ']:.2f}", "전날 밤 NASDAQ과 그날 KOSPI 수익률의 상관")],
        [f"<b>날짜 맞추기</b>: 미국 장은 한국 시각으로 다음 날 새벽에 끝납니다. 그래서 국내 거래일마다 '그날보다 앞선 날짜의 미국 종가'만 붙였습니다. "
         f"한국이 며칠 쉬면 그 사이의 미국 움직임을 한 번에 더했습니다. 비교한 날은 {n:,}일입니다.",
         f"<b>같은 날</b>: 전날 밤 NASDAQ이 오르면 그날 KOSPI도 오르는 경향이 뚜렷합니다(상관 {same['NASDAQ']:.2f}, 방향이 같은 날 {agree:.0f}%). "
         f"전날 밤 NASDAQ이 오른 날의 KOSPI 평균 수익률은 {r[up].mean() * 100:+.2f}%, 내린 날은 {r[~up].mean() * 100:+.2f}%입니다. "
         "다만 이것은 국내 시장이 이미 나온 소식에 반응한 것입니다. 전날 종가에 서서 다음 날 종가를 맞히는 것과는 다릅니다.",
         f"<b>다음 날</b>: 같은 미국 움직임과 그다음 날 KOSPI 수익률의 상관은 {nxt['NASDAQ']:+.2f}로 거의 없습니다. "
         "미국 소식은 하루 안에 가격에 반영되고, 그 뒤까지 이어지는 힘은 약합니다.",
         "예측 모델에는 NASDAQ, 필라델피아 반도체, VIX, 달러 인덱스 네 가지를 '전날 밤' 값으로 넣었습니다(3번 메뉴)."],
        [fig("kus_level", "KOSPI, NASDAQ, 필라델피아 반도체", "시작일 = 100, 세로축은 로그 눈금", wide=True),
         fig("kus_same", "전날 밤 미국 움직임과 그날 KOSPI 수익률", "상관계수. 오른쪽이면 함께 오르내림"),
         fig("kus_next", "같은 미국 움직임과 다음 날 KOSPI 수익률", "상관계수. 0에 가까우면 이어지는 힘이 약함"),
         fig("kus_roll", "전날 밤 미국과 KOSPI의 상관 변화", "최근 250거래일 기준으로 날마다 다시 계산", wide=True),
         fig("kus_year", "연도별 수익률", "단위 %. 파란 칸은 오른 해, 회색 칸은 내린 해", wide=True)])
    return charts, html, '<a class="plain" href="#us">미국 시장</a>'
