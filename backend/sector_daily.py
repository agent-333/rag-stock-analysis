"""코스피 업종별 거래량·거래대금·시가총액·PBR·PER 를 일별 표로 만들고, 거래소 공식 값과 비교합니다.

실행: python backend/sector_daily.py   (먼저 dart_valuation.py 로 valuation_daily.csv 를 만들어 둡니다)
결과: (DATA_DIR)/processed/sector_daily/ 의 sector_daily.csv, sector_check.csv
      docs/analysis/sector_daily.html 이 있으면 그 안의 자료도 새로 바꿉니다.

- 거래량·거래대금·시가총액·지수: KRX 업종 지수의 공식 값 (2016년부터)
- 비중(cap_share, value_share): 코스피 전체 시가총액·거래대금에서 업종이 차지하는 몫
- moved: 업종 시가총액이 지수 등락과 다르게 변한 비율. 크면 종목이 업종을 옮겼거나 새로 들어온 날입니다.
- PBR·PER: 종목별 (시가총액 합) ÷ (지배주주 자본 합, 최근 4개 분기 순이익 합). 그날까지 접수된 공시만 씁니다 (2021-03부터)
- 재무 자료가 없는 종목은 분자·분모에서 함께 빼고, 자료가 있는 종목이 업종 시가총액의 80% 미만이면 값을 비웁니다.
- 달러로 공시하는 회사는 그날 환율로 원화로 바꿉니다. 리츠는 거래소 업종 PER·PBR 과 맞추려고 뺍니다.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import PROCESSED_DIR
from market_features import KRX_WEB_DIR, index_series, read_krx_csv, to_num
from us_market import read_fred

START, END = "20160101", "20261211"
OUT = PROCESSED_DIR / "sector_daily"
PAGE = Path(__file__).resolve().parents[1] / "docs" / "analysis" / "sector_daily.html"
SECTORS = ["전기전자", "금융", "증권", "보험", "운송장비·부품", "기계·장비", "화학", "제약", "유통", "일반서비스", "IT 서비스", "금속", "운송·창고",
           "음식료·담배", "통신", "오락·문화", "건설", "전기·가스", "부동산", "섬유·의류", "의료·정밀기기", "비금속", "종이·목재"]
PARTS = {"전기전자": ["전기·전자", "전기전자"], "금융": ["기타금융", "은행", "증권", "보험", "금융"]}    # 업종 지수에 들어가는 종목 분류
NEW_CLASS = pd.Timestamp("2024-12-09")      # 새 업종 분류로 지수 값이 나오기 시작한 날
MIN_COVER = 0.8
MAX_GAP = 0.05         # 종목 합과 공식 업종 시가총액이 이보다 더 다르면 PBR·PER 을 비웁니다


def snapshots(prefix: str, key: str) -> dict[pd.Timestamp, pd.DataFrame]:
    """날짜별로 받은 KRX 파일을 {날짜: 표}로 읽습니다."""
    out = {}
    for f in KRX_WEB_DIR.rglob(f"{prefix}_*.json"):
        m = re.fullmatch(rf"{prefix}_(\d{{8}})", f.stem)
        if m:
            out[pd.Timestamp(m.group(1))] = pd.DataFrame(json.loads(f.read_text(encoding="utf-8"))[key])
    return dict(sorted(out.items()))


def sector_index() -> pd.DataFrame:
    """업종 지수의 공식 일별 값."""
    cols = {"CLSPRC_IDX": "close", "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "MKTCAP": "mktcap"}
    d = read_krx_csv("kospi_idx", START, END, usecols=["BAS_DD", "IDX_NM", *cols])
    d["sector"] = d["IDX_NM"].str.strip()
    d = d[d["sector"].isin(SECTORS)].copy()
    d["date"] = pd.to_datetime(d["BAS_DD"])
    for c, n in cols.items():
        d[n] = to_num(d[c])
    d = d[d["mktcap"] > 0]
    assert not d.duplicated(["date", "sector"]).any(), "같은 날짜·업종이 두 번 있습니다"
    k = index_series("kospi_idx", "코스피", START, END)
    k.index = pd.to_datetime(k.index)
    d = d.sort_values(["sector", "date"], ignore_index=True)
    d["kospi_cap"], d["kospi_value"] = d["date"].map(k["mktcap"]), d["date"].map(k["value"])
    d["cap_share"], d["value_share"] = d["mktcap"] / d["kospi_cap"], d["value"] / d["kospi_value"]
    g = d.groupby("sector")
    d["moved"] = d["mktcap"] / g["mktcap"].shift() / (d["close"] / g["close"].shift()) - 1
    return d[["date", "sector", *cols.values(), "kospi_cap", "kospi_value", "cap_share", "value_share", "moved"]]


def stock_groups(codes: pd.Series, days: pd.DatetimeIndex, snaps: dict, after: bool) -> pd.DataFrame:
    """(날짜, 종목) 별 업종 분류. after=False 면 그날 이전 마지막 분류, True 면 그날 이후 첫 분류를 씁니다(없으면 반대쪽)."""
    wide = pd.DataFrame({d: s.drop_duplicates("ISU_SRT_CD").set_index("ISU_SRT_CD")["IDX_IND_NM"].str.strip() for d, s in snaps.items()})
    wide = wide.rename(columns={pd.Timestamp("2024-12-30"): NEW_CLASS}).reindex(codes.unique())
    old, new = [c for c in wide if c < NEW_CLASS], [c for c in wide if c >= NEW_CLASS]
    parts = [wide[c].ffill(axis=1).fillna(wide[c].bfill(axis=1)) for c in (old, new)]
    w = pd.concat(parts, axis=1)
    prev = w.columns.searchsorted(days, side="right") - 1
    nxt = np.minimum(w.columns.searchsorted(days, side="left"), len(w.columns) - 1)
    pos = np.where((days < NEW_CLASS) & (w.columns[nxt] >= NEW_CLASS), prev, nxt) if after else prev
    return pd.DataFrame(w.to_numpy()[:, pos], index=w.index, columns=days)


def valuation(snaps: dict, idx: pd.DataFrame) -> pd.DataFrame:
    """종목별 시가총액·자본·순이익을 업종으로 합산한 일별 PBR·PER.

    업종이 바뀐 종목이 있으면 합이 달라지므로, 앞뒤 두 분류 중 공식 업종 시가총액과 더 잘 맞는 쪽을 씁니다.
    """
    use = ["BAS_DD", "stock_code", "ISU_NM", "mktcap", "currency", "ni_ttm", "equity_owners"]
    v = pd.read_csv(PROCESSED_DIR / "valuation_daily.csv", usecols=use, dtype={"stock_code": str, "BAS_DD": str, "currency": str})
    codes = set().union(*[set(s["ISU_SRT_CD"]) for s in snaps.values()])
    v = v[v["stock_code"].isin(codes)].copy()
    v["date"] = pd.to_datetime(v["BAS_DD"])
    days = pd.DatetimeIndex(sorted(v["date"].unique()))
    for after in (False, True):
        g = stock_groups(v["stock_code"], days, snaps, after)
        v[f"group{after:d}"] = g.to_numpy()[g.index.get_indexer(v["stock_code"]), days.get_indexer(v["date"])]
    fx = read_fred("DEXKOUS").dropna().reindex(days, method="ffill")
    cur = v["currency"].fillna("")
    rate = pd.Series(np.where(cur.isin(["", "KRW"]), 1.0, np.where(cur == "USD", fx.reindex(v["date"]).to_numpy(), np.nan)), index=v.index)
    v["profit"], v["equity"] = v["ni_ttm"] * rate, v["equity_owners"] * rate
    common = v["stock_code"].str.endswith("0")          # 우선주는 재무제표가 보통주에 붙어 있으므로 뺍니다
    reit = v["ISU_NM"].str.contains("리츠")
    v["cap_all"] = v["mktcap"]
    v["base"] = v["mktcap"].where(common & ~reit)
    v["cap_eq"], v["cap_ni"] = v["base"].where(v["equity"].notna()), v["base"].where(v["profit"].notna())
    v["equity"], v["profit"] = v["equity"].where(v["base"].notna()), v["profit"].where(v["base"].notna())
    out = []
    for s, way in itertools.product(SECTORS, (0, 1)):
        a = v[v[f"group{way}"].isin(PARTS.get(s, [s]))].groupby("date")[["cap_all", "base", "cap_eq", "cap_ni", "equity", "profit"]].sum()
        r = pd.DataFrame({"cover_pbr": a.cap_eq / a.base, "cover_per": a.cap_ni / a.base, "cap_stocks": a.cap_all})
        r["pbr"] = (a.cap_eq / a.equity).where((a.equity > 0) & (r.cover_pbr >= MIN_COVER))
        r["per"] = (a.cap_ni / a.profit).where((a.profit > 0) & (r.cover_per >= MIN_COVER))
        r["loss"] = (a.profit <= 0) & (r.cover_per >= MIN_COVER)
        out.append(r.assign(sector=s, way=way).reset_index())
    o = pd.concat(out).merge(idx[["date", "sector", "mktcap"]].rename(columns={"mktcap": "cap_krx"}), on=["date", "sector"])
    o["cap_gap"] = o["cap_stocks"] / o["cap_krx"] - 1
    o = o.assign(_g=o["cap_gap"].abs()).sort_values(["_g", "way"], kind="stable").drop_duplicates(["date", "sector"])
    off = o["_g"] > MAX_GAP
    o.loc[off, ["pbr", "per"]] = np.nan
    o.loc[off, "loss"] = False
    return o.drop(columns=["way", "_g", "cap_krx", "cap_stocks"])


def check(d: pd.DataFrame) -> pd.DataFrame:
    """거래소 공식 업종 PBR·PER 이 있는 날짜와 비교합니다."""
    rows = []
    for day, o in snapshots("index_valuation_all_kospi", "output").items():
        o = o.assign(sector=o["IDX_NM"].str.strip()).set_index("sector")
        for r in d[(d.date == day) & d.cover_pbr.notna()].itertuples():
            if r.sector in o.index:
                q = to_num(o.loc[[r.sector], "WT_STKPRC_NETASST_RTO"]).iloc[0], to_num(o.loc[[r.sector], "WT_PER"]).iloc[0]
                rows.append({"date": day, "sector": r.sector, "pbr_krx": q[0], "pbr": r.pbr, "per_krx": q[1], "per": r.per,
                             "cover_pbr": r.cover_pbr, "cover_per": r.cover_per})
    c = pd.DataFrame(rows)
    c["pbr_gap"], c["per_gap"] = c.pbr / c.pbr_krx - 1, c.per / c.per_krx.where(c.per_krx > 0) - 1
    return c


def page_data(d: pd.DataFrame, c: pd.DataFrame) -> str:
    """HTML 에 넣을 자료. 시가총액은 조 원, 거래대금은 억 원, 거래량은 만 주. PER 의 -1 은 적자, 빈 값은 자료 부족입니다."""
    days = sorted(d["date"].unique())
    sig = lambda s: [None if not np.isfinite(x) else (int(x) if x >= 1000 else float(f"{x:.4g}")) for x in s.astype(float)]
    items = []
    for s in SECTORS:
        a = d[d.sector == s].set_index("date").reindex(days)
        a = a.loc[a.mktcap.first_valid_index():]
        per = a.per.where(a.loss.ne(True), -1)
        items.append({"n": s, "o": len(days) - len(a), "c": sig(a.mktcap / 1e12), "a": sig(a.value / 1e8), "v": sig(a.volume / 1e4),
                      "b": sig(a.pbr.round(2)), "e": sig(per.round(1))})
    tot = d.drop_duplicates("date").set_index("date").reindex(days)
    pos = {x: i for i, x in enumerate(days)}
    jumps = [[x.sector, pos[x.date], round(x.moved * 100)] for x in d[d.moved.abs() > .1].itertuples()]
    last = c[c.date == c.date.max()]
    chk = {"date": f"{c.date.max():%Y-%m-%d}", "days": int(c.date.nunique()), "pbr": float(c.pbr_gap.abs().median()), "per": float(c.per_gap.abs().median()),
           "pbr_max": float(c.pbr_gap.abs().max()), "per20": float((c.per_gap.abs() > .2).sum() / c.per_gap.notna().sum()),
           "rows": [[r.sector, *[None if pd.isna(x) else round(float(x), 2) for x in (r.pbr_krx, r.pbr, r.per_krx, r.per)]] for r in last.itertuples()]}
    return json.dumps({"d": [f"{x:%Y%m%d}" for x in days], "s": items, "k": chk, "tc": sig(tot.kospi_cap / 1e12),
                       "ta": sig(tot.kospi_value / 1e8), "j": jumps}, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    snaps = snapshots("sector_kospi", "block1")
    idx = sector_index()
    d = idx.merge(valuation(snaps, idx), on=["date", "sector"], how="left").sort_values(["sector", "date"], ignore_index=True)
    c = check(d)
    d.to_csv(OUT / "sector_daily.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    c.to_csv(OUT / "sector_check.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    if PAGE.exists():
        data = "const D=" + page_data(d, c) + ";"
        html = re.sub(r"^const D=.*;$", lambda _: data, PAGE.read_text(encoding="utf-8"), count=1, flags=re.M)
        PAGE.write_text(html, encoding="utf-8")
    print(f"저장: {OUT} ({len(d):,}행, {d.date.min():%Y-%m-%d} ~ {d.date.max():%Y-%m-%d})")


if __name__ == "__main__":
    main()
