"""공시 블록(B): 회사들이 분기 실적을 실제로 공개한 날짜로 만든 일별 칸 (KOSPI).

왜 만드나
- 지수 블록(A)의 이익 기준은 KRX가 반영한 날에 바뀐다(공개보다 1~2개월 늦음).
  이 블록은 회사가 실적을 처음 공개한 날(잠정실적 공시, 손익구조 변동 공시, 정기보고서 중 가장 빠른 날)을 쓴다.
- 목표가 D+1~D+10 변동 크기라서 '얼마나 발표됐나, 어제 누가 발표했나, 곧 누가 발표하나,
  발표한 회사 주가가 어떻게 움직였나'를 부호보다 크기·사건 형태로 준다.

시점: 공시 목록에는 접수 날짜만 있고 시각이 없다. 그래서 접수일이 세션 날짜보다 앞선 공시만 쓴다
(당일 장 전 공시도 그날 세션에는 넣지 않는다). 시세는 asof(직전 거래일) 종가까지만 쓴다.
범위: 공시 목록이 2026-01-01부터라 2025년 4분기 시즌(2026-01-02 세션)부터 만든다.

입력 캐시: python -m fin.extract disclosure / 출력: python -m fin.disclosure_block outputs/fin_v1/yongju
"""
from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path

from fin._paths import WORK_DIR, OUTPUTS_DIR
import duckdb
import numpy as np
import pandas as pd

from fin.index_block import _next_weekday

SCHEMA_VERSION = "fin_dis_v1"
CACHE = (WORK_DIR / "fin_cache")
_QEND = {"Q1": "0331", "Q2": "0630", "Q3": "0930", "Q4": "1231"}
MIN_PERIOD_DAYS = 45      # 월간 실적(27~31일)은 빼고 분기·반기·연간 기간은 받는다
EXPECT_WINDOW_DAYS = 14   # 발표 예상 창: 세션 날짜부터 달력 14일(거래일 약 10일)
FIRST_QUARTER = "2025Q4"  # 공시 목록(2026-01-01~)이 처음부터 끝까지 덮는 첫 분기
PARAMS = {"first_quarter": FIRST_QUARTER, "min_period_days": MIN_PERIOD_DAYS,
          "expect_window_days": EXPECT_WINDOW_DAYS, "reaction_days": 2}
COLUMNS = {
    "season_q4": "4분기(연간 결산) 실적 시즌이면 1 (1~3월). 달력 값",
    "season_day": "분기 말 뒤 몇 번째 거래일인가. 달력 값",
    "progress": "이번 시즌 실적을 이미 공개한 회사들의 시총 비율 (0~1). 분기가 바뀌면 0으로 돌아감",
    "ann_cap_d1": "직전 거래일부터 세션 전날까지 실적을 처음 공개한 회사들의 시총 비율",
    "ann_top_d1": "그중 가장 큰 회사 한 곳의 시총 비율 (큰 회사 발표 사건)",
    "reann_cap_d1": "같은 기간에 이미 공개한 분기 실적을 다시 공시한 회사들(확정 실적·정정)의 시총 비율",
    "exp_cap_2w": "세션 날짜부터 2주 안에 발표할 것으로 예상되는 미발표 회사들의 시총 비율 (직전 분기 발표 시점 기준)",
    "exp_top_2w": "그중 가장 큰 회사 한 곳의 시총 비율",
    "react_net": "이번 시즌 발표 회사들의 발표일·다음 날 지수 대비 수익률, 발표 전 시총 가중 평균 (로그)",
    "react_abs": "같은 수익률의 절대값을 가중 평균한 값 (발표 반응의 크기)",
}


def season_quarter(session: str) -> str:
    """세션이 속한 실적 시즌의 분기: 세션 날짜보다 앞선 가장 최근 분기 말."""
    y, md = int(session[:4]), session[4:]
    if md > "0930":
        return f"{y}Q3"
    if md > "0630":
        return f"{y}Q2"
    if md > "0331":
        return f"{y}Q1"
    return f"{y - 1}Q4"


def quarter_end(q: str) -> str:
    return q[:4] + _QEND[q[4:]]


def prev_quarter(q: str) -> str:
    y, n = int(q[:4]), int(q[5])
    return f"{y - 1}Q4" if n == 1 else f"{y}Q{n - 1}"


def filing_kind(report_nm: str) -> str | None:
    """공시 제목으로 종류를 정한다. 회사 자신의 실적 공개만 남긴다.

    prelim: 영업(잠정)실적 공정공시 / chg30: 매출액·손익구조 30%(대규모법인 15%) 변동 공시(연간 실적)
    notice: 결산실적공시예고 / None: 자회사 실적, 실적 전망, 그 밖의 공시
    """
    nm = re.sub(r"^(\[[^\]]+\])+", "", report_nm.strip())
    if "자회사" in nm or "종속회사" in nm:
        return None
    if "잠정" in nm and "실적" in nm:
        return "prelim"
    if nm.startswith("매출액또는손익구조"):
        return "chg30"
    if "결산실적공시예고" in nm:
        return "notice"
    return None


def prelim_quarter(start: str | None, end: str | None) -> str | None:
    """잠정실적의 당기 기간으로 분기를 정한다. 분기 말에 끝나고 한 달짜리(월간 실적)가 아니어야 한다.

    연간 기간만 적은 잠정도 4분기 실적의 첫 공개로 본다. 신설 법인의 짧은 첫 분기(59일 사례)도 받는다.
    """
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if (e - s).days + 1 < MIN_PERIOD_DAYS or e.strftime("%m%d") not in _QEND.values():
        return None
    return f"{e.year}Q{e.month // 3}"


def chg30_quarter(rcept_dt: str) -> str | None:
    """손익구조 변동 공시는 연간 실적이다. 12월 결산 회사가 1~3월에 낸 것만 직전 연도 4분기의 공개로 본다."""
    return f"{int(rcept_dt[:4]) - 1}Q4" if rcept_dt[4:6] in ("01", "02", "03") else None


def first_disclosures(early: pd.DataFrame, regular: pd.DataFrame) -> pd.DataFrame:
    """회사 × 분기의 첫 공개일: 정기보고서보다 먼저 나온 공시(잠정실적, 손익구조 변동)와 정기보고서 최초 접수일 중 빠른 날.

    early: code, quarter, rcept_dt, (kind) / regular: code, quarter, first_dt
    """
    e = early if "kind" in early.columns else early.assign(kind="prelim")
    e = e.assign(_k=(e.kind != "prelim")).sort_values(["rcept_dt", "_k"])       # 같은 날이면 잠정실적을 앞세운다
    p = e.drop_duplicates(["code", "quarter"])[["code", "quarter", "rcept_dt", "kind"]].rename(columns={"rcept_dt": "early_dt"})
    r = regular.groupby(["code", "quarter"], as_index=False).first_dt.min().rename(columns={"first_dt": "regular_dt"})
    m = p.merge(r, on=["code", "quarter"], how="outer")
    use_early = m.early_dt.notna() & (m.regular_dt.isna() | (m.early_dt <= m.regular_dt))
    m["ann_dt"] = np.where(use_early, m.early_dt, m.regular_dt)
    m["source"] = np.where(use_early, m.kind, "regular")
    return m[["code", "quarter", "ann_dt", "source", "early_dt", "regular_dt"]]


def event_table(events: pd.DataFrame, days: list[str], caps: pd.DataFrame, rets: pd.DataFrame, idx: pd.Series) -> pd.DataFrame:
    """첫 공개 사건마다 반응을 붙인다.

    t1 = 발표일(거래일이 아니면 다음 거래일), t2 = 그 다음 거래일, a1·a2 = 그날의 지수 대비 로그 수익률,
    w0 = t1 전 거래일의 시총 비율(발표 전 비중). lag_days = 분기 말 뒤 며칠 만에 발표했는가.
    """
    ev = events[events.code.isin(caps.columns)].copy()
    ev["lag_days"] = (pd.to_datetime(ev.ann_dt) - pd.to_datetime(ev.quarter.map(quarter_end))).dt.days.values
    lr = np.log1p(rets).sub(np.log1p(idx), axis=0)
    total = caps.sum(axis=1)
    t1s, t2s, w0s, a1s, a2s = [], [], [], [], []
    for code, ann in zip(ev.code, ev.ann_dt):
        i = bisect.bisect_left(days, ann)
        if i == 0 or i >= len(days):          # 자료 앞·뒤 바깥이라 반응을 계산할 수 없다
            t1s.append(None); t2s.append(None); w0s.append(np.nan); a1s.append(0.0); a2s.append(0.0)
            continue
        t1 = days[i]
        t2 = days[i + 1] if i + 1 < len(days) else None
        a1 = lr.at[t1, code]
        a2 = lr.at[t2, code] if t2 else np.nan
        t1s.append(t1); t2s.append(t2)
        w0s.append(caps.at[days[i - 1], code] / total[days[i - 1]])
        a1s.append(float(a1) if np.isfinite(a1) else 0.0)
        a2s.append(float(a2) if np.isfinite(a2) else 0.0)
    ev["t1"], ev["t2"], ev["w0"], ev["a1"], ev["a2"] = t1s, t2s, w0s, a1s, a2s
    return ev


def features(days, events: pd.DataFrame, caps: pd.DataFrame, rets: pd.DataFrame, idx: pd.Series,
             prelim: pd.DataFrame | None = None, last_session: str | None = None) -> pd.DataFrame:
    """세션마다 칸을 계산한다. days는 시세가 있는 거래일(오름차순), 세션은 그 다음 거래일.

    events: code, quarter, ann_dt(YYYYMMDD) / caps·rets: 거래일 × 회사 / idx: 거래일별 지수 수익률.
    prelim: 잠정실적 공시 전체(code, quarter, rcept_dt). 주면 첫 공개 뒤의 재공시를 센다.
    last_session: 마지막 거래일 다음 세션 날짜. 없으면 다음 평일.
    """
    days = list(days)
    sessions = days[1:] + [last_session or _next_weekday(days[-1])]
    ev = event_table(events, days, caps, rets, idx)
    if prelim is not None and len(prelim):
        re_ = prelim[prelim.code.isin(caps.columns)].merge(ev[["code", "quarter", "ann_dt"]], on=["code", "quarter"])
        re_ = re_[re_.rcept_dt > re_.ann_dt]
    else:
        re_ = pd.DataFrame(columns=["code", "quarter", "rcept_dt"])

    rows = []
    for asof, s in zip(days, sessions):
        q = season_quarter(s)
        qe = quarter_end(q)
        w = caps.loc[asof].dropna()
        w = w / w.sum()
        known = ev[ev.ann_dt < s]
        cur = known[known.quarter == q]
        new = known[known.ann_dt >= asof]
        new_w = w.reindex(new.code.unique()).dropna()
        rx = cur[cur.t1.notna() & (cur.t1 < s) & cur.w0.notna()]
        if len(rx):
            ar = rx.a1.values + np.where(rx.t2.notna().values & (rx.t2.fillna("9").values < s), rx.a2.values, 0.0)
            net = float(np.sum(rx.w0.values * ar) / rx.w0.sum())
            ab = float(np.sum(rx.w0.values * np.abs(ar)) / rx.w0.sum())
        else:
            net = ab = math.nan
        re_w = w.reindex(re_[(re_.rcept_dt >= asof) & (re_.rcept_dt < s)].code.unique()).dropna()
        # 직전 분기 발표일을 아는 회사만 예상일을 만든다. 하나도 없으면 값이 없다(0이 아님)
        prev = known[known.quarter == prev_quarter(q)]
        if len(prev):
            x = pd.Timestamp(qe) + pd.to_timedelta(prev.lag_days.values, unit="D")
            horizon = pd.Timestamp(s) + pd.Timedelta(days=EXPECT_WINDOW_DAYS - 1)
            due = prev.code.values[(x <= horizon) & ~np.isin(prev.code.values, cur.code.values)]
            due_w = w.reindex(np.unique(due)).dropna()
            exp_cap, exp_top = float(due_w.sum()), (float(due_w.max()) if len(due_w) else 0.0)
        else:
            exp_cap = exp_top = math.nan
        rows.append({
            "date": s, "asof": asof,
            "season_q4": float(q.endswith("Q4")),
            "season_day": float(sum(1 for x in sessions if qe < x <= s)),
            "progress": float(w.reindex(cur.code.unique()).dropna().sum()),
            "ann_cap_d1": float(new_w.sum()),
            "ann_top_d1": float(new_w.max()) if len(new_w) else 0.0,
            "reann_cap_d1": float(re_w.sum()),
            "exp_cap_2w": exp_cap, "exp_top_2w": exp_top,
            "react_net": net, "react_abs": ab,
        })
    return pd.DataFrame(rows).set_index("date")


def _rp(p) -> pd.DataFrame:
    return duckdb.sql(f"select * from read_parquet('{Path(p).as_posix()}')").df()


def load(cache: Path = CACHE, until: str | None = None):
    """캐시(fin.extract disclosure)를 읽는다. until(YYYYMMDD)을 주면 그날까지 나온 공시·시세만(절단 시험, 일별 운영용)."""
    fil = pd.DataFrame(json.loads((cache / "dis_filings.json").read_text(encoding="utf-8")))
    reg = pd.DataFrame(json.loads((cache / "dis_regular.json").read_text(encoding="utf-8")))
    daily = _rp(cache / "dis_company_daily.parquet")
    close = _rp(cache / "kospi_valuation.parquet").set_index("d").close
    # 12월 결산 회사만 쓴다(회사 속성이라 자르기 전에 정한다)
    dec = set(reg[reg.dec_fy].code)
    names = fil.drop_duplicates("code").set_index("code").name.to_dict()
    if until:
        fil, reg = fil[fil.rcept_dt <= until], reg[reg.first_dt <= until]
        daily, close = daily[daily.d <= until], close[close.index <= until]
    return fil, reg, daily[daily.code.isin(dec)], close, names


def build(cache: Path = CACHE, until: str | None = None, last_session: str | None = None):
    """(세션별 칸 표, 첫 공개 사건 표). 세션 = 자료 기준일(asof)의 다음 거래일."""
    fil, reg, daily, close, names = load(cache, until)
    caps = daily.pivot(index="d", columns="code", values="cap")
    rets = daily.pivot(index="d", columns="code", values="ret")
    days = sorted(caps.index)
    idx = close.pct_change().reindex(days)
    p = fil[fil.kind == "prelim"].copy()
    p["quarter"] = [prelim_quarter(a, b) for a, b in zip(p.period_start, p.period_end)]
    c = fil[fil.kind == "chg30"].copy()
    c["quarter"] = c.rcept_dt.map(chg30_quarter)
    early = pd.concat([p, c])[["code", "quarter", "rcept_dt", "kind"]].dropna(subset=["quarter"])
    early = early[early.quarter >= FIRST_QUARTER]
    ev = first_disclosures(early, reg[reg.quarter >= FIRST_QUARTER])
    prelim = early[early.kind == "prelim"]
    tab = features(days, ev, caps, rets, idx, prelim=prelim, last_session=last_session)
    tab = tab[[season_quarter(s) >= FIRST_QUARTER for s in tab.index]]
    evt = event_table(ev, days, caps, rets, idx)
    evt["name"] = evt.code.map(names)
    re_ = prelim.merge(evt[["code", "quarter", "ann_dt"]], on=["code", "quarter"])
    re_ = re_[re_.rcept_dt > re_.ann_dt].groupby(["code", "quarter"]).rcept_dt.agg(lambda s: sorted(set(s)))
    evt["refiled"] = [re_.get((c_, q_), []) for c_, q_ in zip(evt.code, evt.quarter)]
    return tab, evt.sort_values(["ann_dt", "code"]).reset_index(drop=True)


def _iso(x: str) -> str:
    return f"{x[:4]}-{x[4:6]}-{x[6:]}"


def write(out_dir: Path, cache: Path = CACHE) -> dict:
    tab, evt = build(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for date, r in tab.iterrows():
        vals = {f"fin_dis_{c}": (None if not np.isfinite(r[c]) else round(float(r[c]), 6)) for c in COLUMNS}
        rows.append({"date": _iso(date), "asof": _iso(r["asof"]), "values": vals,
                     "ok": {k: int(v is not None) for k, v in vals.items()}})
    doc = {"schema_version": SCHEMA_VERSION, "index_target": "KOSPI",
           "cutoff_rule": "date는 장 전(09:00) 기준 세션. 공시는 접수일이 date보다 앞선 것만, 시세는 asof(직전 거래일) 종가까지만 사용",
           "missing_policy": "값이 없으면 null, ok=0. 0으로 채우지 않음",
           "params": PARAMS, "columns": {f"fin_dis_{k}": v for k, v in COLUMNS.items()},
           "n_rows": len(rows), "rows": rows}
    (out_dir / "fin_dis_kospi_daily.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    csv = tab.rename(columns={c: f"fin_dis_{c}" for c in COLUMNS})
    csv.index = [_iso(x) for x in csv.index]
    csv["asof"] = [_iso(x) for x in csv["asof"]]
    csv.to_csv(out_dir / "fin_dis_kospi_daily.csv", index_label="date", encoding="utf-8-sig")
    evs = []
    for r in evt.itertuples(index=False):
        done = r.t2 is not None
        evs.append({"date": _iso(r.ann_dt), "quarter": r.quarter, "code": r.code, "name": r.name, "source": r.source,
                    "cap_share": None if not np.isfinite(r.w0) else round(float(r.w0), 5),
                    "react_2d": round(float(r.a1 + r.a2), 5) if done and np.isfinite(r.w0) else None,
                    "refiled": [_iso(x) for x in r.refiled]})
    (out_dir / "fin_dis_events.json").write_text(json.dumps(evs, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"], "events": len(evs),
            "by_source": evt.source.value_counts().to_dict()}


if __name__ == "__main__":
    import sys
    print(json.dumps(write(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/yongju")), ensure_ascii=False))
