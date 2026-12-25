"""회사 사실 블록: 그날까지 실적을 낸 회사들의 순이익·매출·이익률과, 영업이익과 순이익이 갈린 회사의 비율 (KOSPI).

왜 만드나
- 실적 숫자 블록(fin_ern)은 영업이익만 본다. 지수 EPS의 재료는 순이익이고, 둘이 갈리는 분기가 있다(2026년 3분기).
- 회사 단위 사실 규칙(fin/facts.py)을 날짜별 칸으로 모은 것이다. 기준값(±10% 같은)을 쓰지 않는다.
  합계 증가율과, 부호로만 정해지는 상태의 시총 비율뿐이다.

대상과 시점은 실적 숫자 블록과 같다
- 같은 공시 표(earnings_block._load_filings): 잠정실적 3개월 문서와 정기보고서, 연결 우선, 단위 오기 제외, 원화 보고 회사.
- 회사·분기마다 그날까지 나온 공시 중 가장 늦은 것 하나. 접수일이 세션 날짜보다 앞선 공시만 쓴다. 시총은 asof 종가.
- 모든 칸은 시총 상위 2사를 뺀 회사들의 값이다. SK스퀘어는 대상에서 빠진다. SK는 순이익 칸에서만 빠진다
  (SK스퀘어를 연결해 SK하이닉스 지분 몫이 순이익에 들어오기 때문. 넣으면 2·3분기 순이익 증가분의 1위가 SK다).

규칙
- 순이익은 그 공시에 지배주주 순이익과 그 전년 값이 있으면 그것으로, 없으면 전체 순이익으로 본다.
- 금융업(fin/facts.py의 financial_codes)은 매출·이익률 칸에서 뺀다. 순이익 칸에는 들어간다.
- 발표한 회사의 시총이 나머지 회사 시총의 10% 미만이면 값을 비운다.

입력 캐시: python -m fin.extract disclosure / 출력: python -m fin.facts_block outputs/fin_v1/yongju
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

from fin._paths import OUTPUTS_DIR
import numpy as np
import pandas as pd

from fin import disclosure_block as dis
from fin import earnings_block as ern
from fin.facts import BAD, GOOD, direction, financial_codes
from fin.index_block import _next_weekday

SCHEMA_VERSION = "fin_fct_v1"
CACHE = ern.CACHE
PARAMS = {
    "first_quarter": ern.PARAMS["first_quarter"],
    "min_cov": 0.10,                    # 해당 회사들의 시총이 나머지(상위 2사 제외) 시총의 10% 이상일 때만 값을 낸다
    "n_top": ern.PARAMS["n_top"],
    "exclude": ern.PARAMS["exclude"],   # 실적 숫자 블록과 같은 제외 목록(SK스퀘어)
    # 순이익 칸에서만 빼는 회사: 순이익에 상위 2사 이익의 지분 몫이 들어가는 회사. 영업이익·매출 칸에는 남는다.
    "exclude_ni": {"034730": "SK: 2026년 1~3분기 연결 지분법손익 8.2조·19.2조·8.1조가 SK스퀘어의 지분법손익 8.3조·19.3조·8.0조와 같다(DART 손익계산서). "
                             "영업이익 밖에 있어 순이익에만 들어간다"},
}
COLUMNS = {
    "ni_yoy_ex2": "순이익 합계 전년 대비 (0.5 = +50%). 작년 합계가 0 이하면 빈칸",
    "ni_op_gap_ex2": "ni_yoy_ex2 − 같은 회사들의 영업이익 합계 전년 대비. 음수면 순이익이 영업이익보다 덜 늘었다",
    "ni_up_ex2": "순이익이 1년 전보다 좋아진 회사(증가·흑자전환·적자축소)의 시총 비율 (0~1)",
    "split_up_dn_ex2": "영업이익은 좋아졌는데 순이익은 나빠진 회사의 시총 비율 (0~1)",
    "split_dn_up_ex2": "영업이익은 나빠졌는데 순이익은 좋아진 회사의 시총 비율 (0~1)",
    "loss_ex2": "이번 분기 영업적자인 회사의 시총 비율 (0~1)",
    "rev_yoy_ex2": "매출 합계 전년 대비 (금융업 제외)",
    "margin_chg_ex2": "영업이익률 변화: Σ영업이익÷Σ매출 − 작년 같은 값 (0.01 = +1%p, 금융업 제외)",
    "cov_ex2": "실적을 낸 회사의 시총 ÷ 상위 2사를 뺀 전체 시총 (0~1)",
    "cov_ni_ex2": "순이익 칸에 들어간 회사의 시총 ÷ 상위 2사를 뺀 전체 시총 (0~1). 순이익을 아직 안 낸 회사와 SK가 빠진다",
}
NI_COLS = ("ni_yoy_ex2", "ni_op_gap_ex2", "ni_up_ex2", "split_up_dn_ex2", "split_dn_up_ex2")


def _yoy(cur: float, py: float) -> float:
    return cur / py - 1 if py > 0 else math.nan


def features(days, filings: pd.DataFrame, caps: pd.DataFrame, financial: set, last_session: str | None = None,
             min_cov: float = PARAMS["min_cov"], exclude=None, exclude_ni=None) -> pd.DataFrame:
    """세션마다 칸을 계산한다. filings: code, quarter, filed(YYYYMMDD), src(prelim|regular), revenue, op, ni, ni_owner와 각각의 _py."""
    days = list(days)
    exclude = set(PARAMS["exclude"]) if exclude is None else set(exclude)
    exclude_ni = set(PARAMS["exclude_ni"]) if exclude_ni is None else set(exclude_ni)
    caps = caps[[c for c in caps.columns if c not in exclude]]
    sessions = days[1:] + [last_session or _next_weekday(days[-1])]
    p = filings[filings.code.isin(caps.columns) & np.isfinite(filings.op) & np.isfinite(filings.op_py)].copy()
    own = p.ni_owner.notna() & p.ni_owner_py.notna()
    p["nix"] = np.where(own, p.ni_owner, p.ni).astype(float)
    p["nix_py"] = np.where(own, p.ni_owner_py, p.ni_py).astype(float)
    p.loc[p.nix.isna() | p.nix_py.isna(), ["nix", "nix_py"]] = np.nan
    p["_r"] = (p.src == "regular").astype(int)
    if "rcept_no" not in p.columns:
        p["rcept_no"] = ""
    p = p.sort_values(["filed", "_r", "rcept_no"])           # 같은 날이면 정기보고서, 그다음 접수번호가 큰 쪽이 뒤(우선)
    rows = []
    for asof, s in zip(days, sessions):
        q = dis.season_quarter(s)
        w = caps.loc[asof].dropna()
        w = w / w.sum()
        top = set(w.nlargest(PARAMS["n_top"]).index)
        rest_cap = float(w[~w.index.isin(top)].sum())
        known = p[(p.filed < s) & (p.quarter == q)].drop_duplicates("code", keep="last")
        ex = known[known.code.isin(w.index) & ~known.code.isin(top)].set_index("code")
        row = {"date": s, "asof": asof, **{c: math.nan for c in COLUMNS}}
        if rest_cap <= 0:
            rows.append(row)
            continue
        wx = w.reindex(ex.index)
        row["cov_ex2"] = float(wx.sum() / rest_cap)
        if row["cov_ex2"] >= min_cov:
            row["loss_ex2"] = float(wx[(ex.op < 0).values].sum() / wx.sum())
        n = ex[ex.nix.notna() & ~ex.index.isin(exclude_ni)]
        wn = w.reindex(n.index)
        row["cov_ni_ex2"] = float(wn.sum() / rest_cap)
        if row["cov_ni_ex2"] >= min_cov:
            row["ni_yoy_ex2"] = _yoy(n.nix.sum(), n.nix_py.sum())
            row["ni_op_gap_ex2"] = row["ni_yoy_ex2"] - _yoy(n.op.sum(), n.op_py.sum())
            od = np.array([direction(a, b) for a, b in zip(n.op, n.op_py)])
            nd = np.array([direction(a, b) for a, b in zip(n.nix, n.nix_py)])
            og, ob = np.isin(od, list(GOOD)), np.isin(od, list(BAD))
            ng, nb = np.isin(nd, list(GOOD)), np.isin(nd, list(BAD))
            tot = float(wn.sum())
            row["ni_up_ex2"] = float(wn[ng].sum() / tot)
            row["split_up_dn_ex2"] = float(wn[og & nb].sum() / tot)
            row["split_dn_up_ex2"] = float(wn[ob & ng].sum() / tot)
        r = ex[~ex.index.isin(financial) & (ex.revenue > 0) & (ex.revenue_py > 0)]
        if w.reindex(r.index).sum() / rest_cap >= min_cov:
            row["rev_yoy_ex2"] = float(r.revenue.sum() / r.revenue_py.sum() - 1)
            row["margin_chg_ex2"] = float(r.op.sum() / r.revenue.sum() - r.op_py.sum() / r.revenue_py.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


@functools.lru_cache(maxsize=1)
def _financial() -> frozenset:
    return frozenset(financial_codes())


def build(cache: Path = CACHE, until: str | None = None, last_session: str | None = None):
    """(세션별 칸 표, 정보). until을 주면 그날까지 나온 공시·시세만 쓴다."""
    fil, _, dropped = ern._load_filings(cache)
    _, _, daily, _, names = dis.load(cache, until)
    if until:
        fil = fil[fil.filed <= until]
    caps = daily.pivot(index="d", columns="code", values="cap")
    days = sorted(caps.index)
    fin = _financial()
    tab = features(days, fil, caps, financial=set(fin), last_session=last_session)
    tab = tab[[dis.season_quarter(s) >= PARAMS["first_quarter"] for s in tab.index]]
    info = {"n_filings": {"prelim": int((fil.src == "prelim").sum()), "regular": int((fil.src == "regular").sum())},
            "n_financial": len(fin & set(caps.columns)), "dropped_unit": dropped, "names": names}
    return tab, info


def _iso(x: str) -> str:
    return f"{x[:4]}-{x[4:6]}-{x[6:]}"


def write(out_dir: Path, cache: Path = CACHE) -> dict:
    tab, info = build(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for date, r in tab.iterrows():
        vals = {f"fin_fct_{c}": (None if not np.isfinite(r[c]) else round(float(r[c]), 6)) for c in COLUMNS}
        rows.append({"date": _iso(date), "asof": _iso(r["asof"]), "values": vals,
                     "ok": {k: int(v is not None) for k, v in vals.items()}})
    doc = {"schema_version": SCHEMA_VERSION, "index_target": "KOSPI",
           "cutoff_rule": "date는 장 전(09:00) 기준 세션. 공시는 접수일이 date보다 앞선 것만, 시총은 asof(직전 거래일) 종가",
           "missing_policy": "값이 없으면 null, ok=0. 0으로 채우지 않음",
           "params": PARAMS, "columns": {f"fin_fct_{k}": v for k, v in COLUMNS.items()}, "n_rows": len(rows), "rows": rows}
    (out_dir / "fin_fct_kospi_daily.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    csv = tab.rename(columns={c: f"fin_fct_{c}" for c in COLUMNS})
    csv.index = [_iso(x) for x in csv.index]
    csv["asof"] = [_iso(x) for x in csv["asof"]]
    csv.to_csv(out_dir / "fin_fct_kospi_daily.csv", index_label="date", encoding="utf-8-sig")
    return {"rows": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"], "filings": info["n_filings"],
            "financial": info["n_financial"], "blank": {c: int(tab[c].isna().sum()) for c in COLUMNS}}


if __name__ == "__main__":
    import sys
    print(json.dumps(write(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/yongju")), ensure_ascii=False))
