"""예상 EPS 블록: KOSPI 2026년 예상 EPS가 얼마나 고쳐지고 있는지를 일별 칸으로 만든다.

원천은 하나다: IBK투자증권 일간 리포트 1쪽의 KOSPI 행(2026년 예상 PER, EPS 증가율).
- 예상 EPS를 종가 ÷ PER로 역산하면 PER이 소수 첫째 자리라 0.5~1%의 반올림 잡음이 생긴다.
- 그래서 변화는 'EPS 증가율(2026년 ÷ 2025년 − 1)' 칸으로 잰다(0.1%p 단위라 30배쯤 정밀).
- 증가율은 분모인 2025년 이익이 바뀌어도 움직인다(2026-04-01에 확정치로 바뀌며 +6.4%).
  증가율과 역산 EPS가 3% 넘게 어긋난 채 두 번 이어지면 기준 변경으로 보고 수정 폭에서 뺀다.

시점: 리포트가 어느 세션부터 쓸 수 있는지는 비정형 파이프라인의 판정(doc_evidence)을 그대로 쓴다.
수정 폭은 표의 기준일 축에서 잰다(리포트가 없던 날을 0으로 찍지 않는다).

입력 캐시: python -m fin.extract forward / 출력: python -m fin.forward_block outputs/fin_v1/yongju
"""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

from fin._paths import WORK_DIR, OUTPUTS_DIR
import duckdb
import numpy as np
import pandas as pd

from fin import disclosure_block as dis
from fin.index_block import _next_weekday

SCHEMA_VERSION = "fin_fwd_v1"
CACHE = (WORK_DIR / "fin_cache")
PARAMS = {
    "base_tol": 0.03,       # 증가율과 역산 EPS의 어긋남 한도. PER 반올림 최대 오차(1.1%)의 약 3배
    "base_window": 30,      # 전년 이익 수준을 잡는 관측 수(중앙값)
    "windows": {"1w": 5, "1m": 20, "3m": 60},   # 거래일
    "ref_slack": 3,         # 비교할 과거 값이 창보다 이만큼(거래일) 넘게 오래되면 비움
    "big_share": 0.10,      # 큰 회사: 발표 전 시총 비율 10% 이상
    "ann_days": 3,          # 발표 뒤 몇 거래일까지 보나
    "first_session": "20260102",
}
COLUMNS = {
    "rev_1w": "예상 EPS의 최근 5거래일 변화 (로그, +면 상향)",
    "rev_1m": "예상 EPS의 최근 20거래일 변화",
    "rev_3m": "예상 EPS의 최근 60거래일 변화",
    "rev_1w_chg": "이번 주 변화 − 지난주 변화 (+면 올리는 속도가 빨라짐)",
    "rev_1w_abs": "rev_1w의 절대값 (방향과 상관없이 얼마나 바뀌었나)",
    "rev_1m_abs": "rev_1m의 절대값",
    "rev_ann3d": "이번 시즌 가장 최근 큰 회사 발표 전날부터 발표 3거래일 뒤까지의 예상 EPS 변화 (진행 중이면 지금까지)",
    "age": "쓰고 있는 값의 기준일이 몇 거래일 전인가 (1 = 직전 거래일)",
    "new": "이번 세션에 새 값이 들어왔으면 1",
}


def log_eps_index(x, lbase, tol: float = PARAMS["base_tol"], window: int = PARAMS["base_window"]):
    """예상 EPS의 로그 지수(상수 차이는 무시)와 기준 변경이 시작된 위치들.

    x = ln(1 + EPS 증가율), lbase = ln(역산 EPS) − x = 전년 이익의 로그 추정.
    lbase가 직전 수준에서 tol 넘게 벗어나면 보류하고, 다음 관측도 같은 쪽으로 벗어나면 기준 변경으로 확정한다.
    마지막 관측이 보류 상태면 그 값은 NaN이다(기준 변경인지 역산값 오류인지 아직 모른다).
    """
    x, lbase = np.asarray(x, float), np.asarray(lbase, float)
    n = len(x)
    regime = np.zeros(n, int)
    base_members: list[list[int]] = [[]]
    breaks: list[int] = []
    pending = None
    for i in range(n):
        cur = base_members[-1]
        if not cur:
            cur.append(i)
            regime[i] = len(base_members) - 1
            continue
        r = lbase[i] - float(np.median(lbase[cur[-window:]]))
        if abs(r) <= tol:
            cur.append(i)
            pending = None
        elif pending == i - 1 and (lbase[pending] - float(np.median(lbase[cur[-window:]]))) * r > 0:
            base_members.append([pending, i])
            breaks.append(pending)
            regime[pending] = len(base_members) - 1
            pending = None
        else:
            pending = i
        regime[i] = len(base_members) - 1
    shift = [0.0]
    for k in range(1, len(base_members)):
        old, new = base_members[k - 1][-window:], base_members[k][:window]
        shift.append(shift[-1] + float(np.median(lbase[new]) - np.median(lbase[old])))
    c = x + np.array([shift[k] for k in regime])
    if pending is not None:
        c[pending] = math.nan
    return c, breaks


def _at_or_before(bp, p, lo=None):
    """기준일 위치가 p 이하인 마지막 관측의 번호. lo보다 오래됐으면 None."""
    j = bisect.bisect_right(bp, p) - 1
    return j if j >= 0 and (lo is None or bp[j] >= lo) else None


def _rev(bp, cv, j, k, slack):
    """관측 j와 그 k거래일 전(기준일 축) 관측의 차이, 그리고 비교한 관측의 번호."""
    r = _at_or_before(bp, bp[j] - k, bp[j] - k - slack)
    return (cv[j] - cv[r], r) if r is not None else (math.nan, None)


def features(days, obs: pd.DataFrame, events: pd.DataFrame | None = None, last_session: str | None = None) -> pd.DataFrame:
    """세션마다 칸을 계산한다. obs: session(쓸 수 있는 첫 세션), basis(표 기준일), x, lbase / events: ann_dt, t1."""
    days = list(days)
    pos = {d: i for i, d in enumerate(days)}
    sessions = days[1:] + [last_session or _next_weekday(days[-1])]
    obs = obs[obs.basis.isin(pos)].sort_values("basis").reset_index(drop=True)
    w, slack = PARAMS["windows"], PARAMS["ref_slack"]
    rows = []
    for i, (asof, s) in enumerate(zip(days, sessions)):
        row = {"date": s, "asof": asof, **{c: math.nan for c in COLUMNS}}
        known = obs[obs.session <= s]
        if len(known):
            c, _ = log_eps_index(known.x.values, known.lbase.values)
            ok = np.isfinite(c)
            bp = np.array([pos[b] for b in known.basis])[ok]      # 쓸 수 있는 관측의 기준일 위치(오름차순)
            cv = c[ok]
            sess = known.session.values[ok]

            if len(bp):
                j = len(bp) - 1
                row["age"] = float(i + 1 - bp[j])
                row["new"] = float(sess[j] == s)
                r1w, ref = _rev(bp, cv, j, w["1w"], slack)
                row["rev_1w"], row["rev_1m"], row["rev_3m"] = r1w, _rev(bp, cv, j, w["1m"], slack)[0], _rev(bp, cv, j, w["3m"], slack)[0]
                row["rev_1w_chg"] = r1w - _rev(bp, cv, ref, w["1w"], slack)[0] if ref is not None else math.nan
                row["rev_1w_abs"], row["rev_1m_abs"] = abs(row["rev_1w"]), abs(row["rev_1m"])
                if events is not None and len(events):
                    q = dis.season_quarter(s)
                    e = events[(events.ann_dt < s) & events.t1.isin(pos)]
                    e = e[[dis.season_quarter(_next_weekday(a)) == q for a in e.ann_dt]]
                    if len(e):
                        t1 = pos[e.sort_values("ann_dt").t1.iloc[-1]]
                        pre = _at_or_before(bp, t1 - 1)
                        post = _at_or_before(bp, t1 + PARAMS["ann_days"], t1)
                        if pre is not None and post is not None:
                            row["rev_ann3d"] = cv[post] - cv[pre]
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def _rp(p) -> pd.DataFrame:
    return duckdb.sql(f"select * from read_parquet('{Path(p).as_posix()}')").df()


def build(cache: Path = CACHE, until: str | None = None, last_session: str | None = None):
    """(세션별 칸 표, 정보). until을 주면 그날까지의 시세·공시와 그 다음 세션까지 쓸 수 있는 리포트만 쓴다."""
    close = _rp(cache / "kospi_valuation.parquet").set_index("d").close
    close = close[close.index >= "20251001"]
    if until:
        close = close[close.index <= until]
    days = list(close.index)
    obs = pd.DataFrame(json.loads((cache / "fwd_ibks.json").read_text(encoding="utf-8")))
    obs = obs[obs.basis.isin(close.index)].copy()
    obs["x"] = np.log1p(obs.deps_pct / 100)
    obs["lbase"] = np.log(close.reindex(obs.basis).values / obs.per26.values) - obs.x
    _, evt = dis.build(cache, until=until, last_session=last_session)
    big = evt[(evt.w0 >= PARAMS["big_share"]) & evt.t1.notna()][["ann_dt", "t1", "code", "name", "quarter"]]
    tab = features(days, obs, events=big, last_session=last_session)
    tab = tab[tab.index >= PARAMS["first_session"]]
    known = obs[obs.session <= tab.index[-1]].sort_values("basis")
    _, breaks = log_eps_index(known.x.values, known.lbase.values)
    info = {"n_obs": len(known), "base_changes": [known.basis.iloc[b] for b in breaks],
            "big_events": [(r.ann_dt, r.name) for r in big.itertuples(index=False)]}
    return tab, info


def _iso(x: str) -> str:
    return f"{x[:4]}-{x[4:6]}-{x[6:]}"


def write(out_dir: Path, cache: Path = CACHE) -> dict:
    tab, info = build(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for date, r in tab.iterrows():
        vals = {f"fin_fwd_{c}": (None if not np.isfinite(r[c]) else round(float(r[c]), 6)) for c in COLUMNS}
        rows.append({"date": _iso(date), "asof": _iso(r["asof"]), "values": vals,
                     "ok": {k: int(v is not None) for k, v in vals.items()}})
    doc = {"schema_version": SCHEMA_VERSION, "index_target": "KOSPI",
           "source": "IBK투자증권 일간 리포트 1쪽 KOSPI 행 (2026년 예상 PER, EPS 증가율)",
           "cutoff_rule": "date는 장 전(09:00) 기준 세션. 리포트는 비정형 파이프라인이 그 세션까지 쓸 수 있다고 판정한 것만 사용",
           "missing_policy": "값이 없으면 null, ok=0. 0으로 채우지 않음",
           "params": PARAMS, "base_changes": [_iso(b) for b in info["base_changes"]],
           "columns": {f"fin_fwd_{k}": v for k, v in COLUMNS.items()}, "n_rows": len(rows), "rows": rows}
    (out_dir / "fin_fwd_kospi_daily.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    csv = tab.rename(columns={c: f"fin_fwd_{c}" for c in COLUMNS})
    csv.index = [_iso(x) for x in csv.index]
    csv["asof"] = [_iso(x) for x in csv["asof"]]
    csv.to_csv(out_dir / "fin_fwd_kospi_daily.csv", index_label="date", encoding="utf-8-sig")
    return {"rows": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"], "n_obs": info["n_obs"],
            "base_changes": info["base_changes"]}


if __name__ == "__main__":
    import sys
    print(json.dumps(write(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/yongju")), ensure_ascii=False))
