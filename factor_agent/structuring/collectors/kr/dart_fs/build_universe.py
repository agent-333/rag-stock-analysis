"""KOSPI 대상 회사 목록: 2016-01-01~2026-11-30 중 하루라도 KOSPI에 있던 종목 → 보통주 회사 단위."""
import glob, re, pandas as pd
from pathlib import Path
import os
SRC = str(Path(os.environ.get("DATA_DIR", "data/drive")) / "KRX Data(2016.01.01~2026.11.30)" / "KRX_API_INDEX")
OUT = (Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "dart_fs")
START, END = "20160101", "20261130"
EXCL = re.compile(r"(리츠$|리츠코크렙|인프라$|^맥쿼리인프라|DR$)")
PREF = re.compile(r"\s?(\d?우[A-C]?(\(전환\))?)$")

fs = sorted(glob.glob(SRC + "/kospi_stk_*.csv"))
df = pd.concat(pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=["BAS_DD","ISU_CD","ISU_NM"]) for f in fs)
df = df[(df.BAS_DD >= START) & (df.BAS_DD <= END)]
g = df.groupby("ISU_CD").agg(first_dd=("BAS_DD","min"), last_dd=("BAS_DD","max"), n_days=("BAS_DD","nunique"), name=("ISU_NM","last")).reset_index()
g["is_pref"] = (g.ISU_CD.str[-1] != "0") & g.name.str.contains(PREF)
commons = g[~g.is_pref]
name2code = dict(zip(commons.name.str.replace(" ",""), commons.ISU_CD))
def base(r):
    if not r.is_pref: return r.ISU_CD
    c = r.ISU_CD[:5] + "0"
    if c in set(commons.ISU_CD): return c
    return name2code.get(PREF.sub("", r["name"]).replace(" ",""), c)  # 보통주가 기간 중 KOSPI에 없으면 코드 규칙값
g["common_cd"] = g.apply(base, axis=1)
g["excluded"] = g.name.str.contains(EXCL) | g.ISU_CD.str.startswith("9")
g["excl_reason"] = g.apply(lambda r: ("리츠/인프라" if re.search(EXCL, r["name"]) else "외국주권/DR") if r.excluded else "", axis=1)
g.to_csv(OUT/"universe_tickers.csv", index=False, encoding="utf-8-sig")
co = g[~g.excluded].groupby("common_cd").agg(name=("name", lambda s: s.iloc[0]), tickers=("ISU_CD", lambda s: ";".join(sorted(s))),
     first_dd=("first_dd","min"), last_dd=("last_dd","max")).reset_index()
co["name"] = co.common_cd.map(dict(zip(g.ISU_CD, g.name))).fillna(co.name)
co.to_csv(OUT/"universe_companies.csv", index=False, encoding="utf-8-sig")
print("종목", len(g), "| 우선주", int(g.is_pref.sum()), "| 제외", int(g.excluded.sum()), "| 회사", len(co))
print(g[g.excluded].excl_reason.value_counts().to_string())
print("보통주 없는 우선주:", g[g.is_pref & ~g.common_cd.isin(commons.ISU_CD)][["ISU_CD","name","common_cd"]].to_string())
