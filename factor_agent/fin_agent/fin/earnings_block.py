"""실적 숫자 블록: 그날까지 실적을 낸 회사들의 영업이익 합계가 1년 전보다 얼마나 늘었나 (KOSPI).

왜 만드나
- KRX 지수 이익은 1~2개월 늦게, 그것도 삼성전자·SK하이닉스가 절반을 차지한 채로 바뀐다.
- 이 블록은 회사가 실제로 공개한 날 기준으로 합계를 쌓고, 시총 상위 2사를 뺀 값을 따로 준다.

값의 원천과 규칙
- 잠정실적(3개월 기간 문서)의 영업이익과 전년동기 값, 정기보고서의 3개월 영업이익과 같은 보고서의 전년 비교 값.
- 회사·분기마다 그날까지 나온 공시 중 가장 늦은 것 하나에서 올해 값과 작년 값을 같이 가져온다(서로 다른 공시의 값을 섞지 않는다).
- 잠정실적은 연결 문서가 있으면 연결만 쓴다. 정기보고서는 원화 보고 회사만 쓴다.
- 잠정의 전년동기 값이 작년에 보고된 값과 5배 넘게 다르면 단위 오기로 보고 그 잠정 공시를 쓰지 않는다.
- 증가율은 합계로 낸다(Σ올해 ÷ Σ작년 − 1). 작년 합계가 0 이하면 비운다.
- 영업이익이 다른 상장사 이익의 지분 몫인 회사(PARAMS["exclude"])는 합계와 시총 분모에서 모두 뺀다(v2).

시점: 접수일이 세션 날짜보다 앞선 공시만 쓴다. 시총은 asof(직전 거래일) 종가.
입력 캐시: python -m fin.extract disclosure / 출력: python -m fin.earnings_block outputs/fin_v1/yongju
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

from fin._paths import OUTPUTS_DIR
import duckdb
import numpy as np
import pandas as pd

from fin import disclosure_block as dis
from fin.index_block import _next_weekday
from fin.inputs import Calendar, Paths, qshift, quarterly_facts

SCHEMA_VERSION = "fin_ern_v2"
CACHE = dis.CACHE
PARAMS = {
    "first_quarter": "2025Q4",
    "min_cov": 0.10,          # 발표한 회사의 시총이 대상의 10% 이상일 때만 증가율을 낸다
    "n_top": 2,               # 빼는 회사 수: asof 시총 상위 2사
    "unit_guard": 5.0,        # 잠정의 전년동기 값 ÷ 작년 보고 값이 이 배수를 넘거나 그 역수보다 작으면 버림
    "prelim_days": [80, 100], # 3개월 기간 문서만
    # 대상에서 통째로 빼는 회사: 영업이익이 다른 상장사 이익의 지분 몫(지분법이익)인 회사.
    # 넣으면 그 상장사의 이익이 합계에 두 번 들어가고, "상위 2사 제외" 값에 상위 2사 이익이 되돌아온다.
    "exclude": {"402340": "SK스퀘어: 2026년 1~3분기 연결 영업이익 8.3조·19.2조·7.9조가 지분법이익 8.3조·19.3조·8.0조와 같다(DART 손익계산서)"},
}
COLUMNS = {
    "op_yoy_all": "이번 시즌에 실적을 낸 회사들의 영업이익 합계 전년 대비 (0.5 = +50%)",
    "op_yoy_ex2": "같은 값에서 시총 상위 2사(삼성전자·SK하이닉스)를 뺀 것. v2부터 SK스퀘어는 모든 합계에서 빠진다",
    "op_yoy_ex2_chg": "op_yoy_ex2 − 같은 회사들의 직전 분기 전년 대비 (+면 증가율이 높아짐)",
    "improved_ex2": "상위 2사를 뺀 발표 회사 중 영업이익이 1년 전보다 늘어난 회사의 시총 비율 (0~1)",
    "cov_cap": "합계에 들어간 회사들의 시총 비율 (0~1). 낮으면 증가율이 몇 회사 이야기다",
    "prev_op_yoy_all": "직전 분기의 영업이익 합계 전년 대비 (그날까지 나온 공시 기준)",
    "prev_op_yoy_ex2": "직전 분기의 같은 값에서 상위 2사를 뺀 것",
}


def drop_unit_errors(pairs: pd.DataFrame, ref: pd.DataFrame, guard: float = PARAMS["unit_guard"]) -> pd.DataFrame:
    """잠정 공시의 전년동기 값을 작년에 정기보고서로 보고된 그 분기 값(ref: code, quarter, op)과 견줘 단위 오기를 뺀다."""
    r = ref.set_index(["code", "quarter"]).op
    keep = []
    for row in pairs.itertuples(index=False):
        base = r.get((row.code, qshift(row.quarter, -4)))
        bad = (row.src == "prelim" and base is not None and np.isfinite(base) and base != 0 and row.op_py not in (0, None)
               and np.isfinite(row.op_py) and not (1 / guard <= abs(row.op_py / base) <= guard))
        keep.append(not bad)
    return pairs[keep]


def _yoy(op: float, py: float) -> float:
    return op / py - 1 if py > 0 else math.nan


def features(days, pairs: pd.DataFrame, caps: pd.DataFrame, last_session: str | None = None,
             min_cov: float = PARAMS["min_cov"], exclude=None) -> pd.DataFrame:
    """세션마다 칸을 계산한다. pairs: code, quarter, filed(YYYYMMDD), op, op_py, src(prelim|regular)."""
    days = list(days)
    exclude = set(PARAMS["exclude"]) if exclude is None else set(exclude)
    caps = caps[[c for c in caps.columns if c not in exclude]]
    sessions = days[1:] + [last_session or _next_weekday(days[-1])]
    p = pairs[pairs.code.isin(caps.columns) & np.isfinite(pairs.op) & np.isfinite(pairs.op_py)].copy()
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
        known = p[p.filed < s].drop_duplicates(["code", "quarter"], keep="last")
        known = known[known.code.isin(w.index)]
        cur = known[known.quarter == q].set_index("code")
        prv = known[known.quarter == dis.prev_quarter(q)].set_index("code")
        row = {"date": s, "asof": asof, **{c: math.nan for c in COLUMNS}}
        row["cov_cap"] = float(w.reindex(cur.index).sum())
        if row["cov_cap"] >= min_cov:
            row["op_yoy_all"] = _yoy(cur.op.sum(), cur.op_py.sum())
        ex = cur[~cur.index.isin(top)]
        rest_cap = float(w[~w.index.isin(top)].sum())
        if len(ex) and rest_cap > 0 and w.reindex(ex.index).sum() / rest_cap >= min_cov:
            row["op_yoy_ex2"] = _yoy(ex.op.sum(), ex.op_py.sum())
            wx = w.reindex(ex.index)
            row["improved_ex2"] = float(wx[(ex.op > ex.op_py).values].sum() / wx.sum())
            both = ex.index.intersection(prv.index)
            if len(both):
                row["op_yoy_ex2_chg"] = (_yoy(ex.op[both].sum(), ex.op_py[both].sum())
                                         - _yoy(prv.op[both].sum(), prv.op_py[both].sum()))
        if len(prv):
            row["prev_op_yoy_all"] = _yoy(prv.op.sum(), prv.op_py.sum())
            px = prv[~prv.index.isin(top)]
            if len(px):
                row["prev_op_yoy_ex2"] = _yoy(px.op.sum(), px.op_py.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


ITEMS = ("revenue", "op", "ni", "ni_owner")
FCOLS = ["code", "quarter", "filed", "src", "rcept_no", *[c for i in ITEMS for c in (i, i + "_py")]]


@functools.lru_cache(maxsize=2)
def _load_filings(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """(공시별 값 표, 작년 보고 값 참조표, 단위 오기로 뺀 목록). 자르기 전 전체.

    값 표는 영업이익과 작년 영업이익이 있는 공시만 담는다. 칸: FCOLS (X_py는 같은 공시의 전년 비교 값).
    회사 사실 블록(fin/facts_block.py)도 이 표를 쓴다. 공시를 고르는 규칙이 한곳에 있어야 두 블록의 대상이 같다.
    """
    fil = pd.DataFrame(json.loads((cache / "dis_filings.json").read_text(encoding="utf-8")))
    reg = pd.DataFrame(json.loads((cache / "dis_regular.json").read_text(encoding="utf-8")))
    codes = sorted(set(reg[reg.dec_fy].code))
    paths = Paths()
    cal = Calendar(duckdb.sql(f"select d from read_parquet('{(cache / 'kospi_total.parquet').as_posix()}')").df()["d"].tolist())
    facts, _ = quarterly_facts(paths, codes, cal)
    names = [c for c in FCOLS if c not in ("code", "quarter", "filed", "src", "rcept_no")]
    f = facts[(facts.source == "dart_regular") & facts.item.isin(names)]
    krw = duckdb.sql(f"""select common_cd code, bsns_year yr from read_parquet('{paths.fs_tidy.as_posix()}')
                         where sj_div in ('IS','CIS') group by 1, 2 having count(distinct currency) = 1 and any_value(currency) = 'KRW'""").df()
    ok = set(zip(krw.code, krw.yr))
    f = f[[(c, q[:4]) in ok for c, q in zip(f.code, f.quarter)]]
    wide = f.pivot_table(index=["code", "quarter", "filed"], columns="item", values="value", aggfunc="first").reset_index()
    for c in names:
        if c not in wide:
            wide[c] = np.nan
    regular = wide.assign(src="regular", rcept_no="")[FCOLS]
    ref = regular.dropna(subset=["op"])[["code", "quarter", "op"]].drop_duplicates(["code", "quarter"])

    p = fil[(fil.kind == "prelim") & fil.code.isin(codes) & fil.period_start.notna()].copy()
    p["quarter"] = [dis.prelim_quarter(a, b) for a, b in zip(p.period_start, p.period_end)]
    n = (pd.to_datetime(p.period_end) - pd.to_datetime(p.period_start)).dt.days + 1
    lo, hi = PARAMS["prelim_days"]
    p = p[p.quarter.notna() & n.between(lo, hi) & p.op.notna() & p.op_yoy_base.notna()].copy()
    p["consol"] = p.report_nm.str.contains("연결")
    has = p.groupby(["code", "quarter"]).consol.transform("max")
    p = p[p.consol == has]                                   # 연결 문서가 있으면 연결만
    prelim = p.rename(columns={"rcept_dt": "filed", **{i + "_yoy_base": i + "_py" for i in ITEMS}}).assign(src="prelim")[FCOLS]
    kept = drop_unit_errors(prelim, ref)
    gone = prelim.loc[prelim.index.difference(kept.index)]
    dropped = sorted(zip(gone.code, gone.quarter, gone.rcept_no))
    return pd.concat([kept, regular.dropna(subset=["op", "op_py"])], ignore_index=True), ref, dropped


def _load_pairs(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """(공시별 올해·작년 영업이익 쌍, 작년 보고 값 참조표, 단위 오기로 뺀 목록)."""
    fw, ref, dropped = _load_filings(cache)
    return fw[["code", "quarter", "filed", "op", "op_py", "src", "rcept_no"]], ref, dropped


def build(cache: Path = CACHE, until: str | None = None, last_session: str | None = None):
    """(세션별 칸 표, 정보). until을 주면 그날까지 나온 공시·시세만 쓴다."""
    pairs, _, dropped = _load_pairs(cache)
    _, _, daily, _, names = dis.load(cache, until)
    if until:
        pairs = pairs[pairs.filed <= until]
    caps = daily.pivot(index="d", columns="code", values="cap")
    days = sorted(caps.index)
    tab = features(days, pairs, caps, last_session=last_session)
    tab = tab[[dis.season_quarter(s) >= PARAMS["first_quarter"] for s in tab.index]]
    w = caps.loc[days[-1]].dropna()
    info = {"top2_last": list(w.nlargest(PARAMS["n_top"]).index), "dropped_unit": dropped,
            "n_pairs": {"prelim": int((pairs.src == "prelim").sum()), "regular": int((pairs.src == "regular").sum())},
            "names": names}
    return tab, info


def _iso(x: str) -> str:
    return f"{x[:4]}-{x[4:6]}-{x[6:]}"


def write(out_dir: Path, cache: Path = CACHE) -> dict:
    tab, info = build(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for date, r in tab.iterrows():
        vals = {f"fin_ern_{c}": (None if not np.isfinite(r[c]) else round(float(r[c]), 6)) for c in COLUMNS}
        rows.append({"date": _iso(date), "asof": _iso(r["asof"]), "values": vals,
                     "ok": {k: int(v is not None) for k, v in vals.items()}})
    doc = {"schema_version": SCHEMA_VERSION, "index_target": "KOSPI",
           "cutoff_rule": "date는 장 전(09:00) 기준 세션. 공시는 접수일이 date보다 앞선 것만, 시총은 asof(직전 거래일) 종가",
           "missing_policy": "값이 없으면 null, ok=0. 0으로 채우지 않음",
           "params": PARAMS, "columns": {f"fin_ern_{k}": v for k, v in COLUMNS.items()}, "n_rows": len(rows), "rows": rows}
    (out_dir / "fin_ern_kospi_daily.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    csv = tab.rename(columns={c: f"fin_ern_{c}" for c in COLUMNS})
    csv.index = [_iso(x) for x in csv.index]
    csv["asof"] = [_iso(x) for x in csv["asof"]]
    csv.to_csv(out_dir / "fin_ern_kospi_daily.csv", index_label="date", encoding="utf-8-sig")
    return {"rows": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"], "pairs": info["n_pairs"],
            "dropped_unit": len(info["dropped_unit"]), "top2": info["top2_last"]}


if __name__ == "__main__":
    import sys
    print(json.dumps(write(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/yongju")), ensure_ascii=False))
