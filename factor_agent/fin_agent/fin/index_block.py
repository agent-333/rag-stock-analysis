"""지수 블록(A): KRX KOSPI 지수 PER·PBR을 주가 부분과 이익 기준 부분으로 나눈 일별 칸 (2016~).

왜 만드나
- 지수 PER = 종가 ÷ 이익 기준. 이익 기준(eps_impl = 종가 ÷ PER)은 KRX가 정기보고서를 반영하는 날에만
  계단처럼 바뀐다(1년에 4번). 그날부터 'PER(20일 평균 대비)' 같은 변수는 주가와 상관없이 벌어진다.
- 이 블록은 그 변수를 주가 부분과 이익 기준 부분으로 나누고, 갱신 사건(언제·얼마나)을 따로 칸으로 준다.

시점: KRX 값은 종가 기준이라 T일 값은 다음 거래일 세션 행에 들어간다(date = 세션, asof = 자료 기준일).
모든 칸은 asof까지의 값만 쓴다(자르고 다시 계산해도 같은 값).
사건 분류는 v1.1 4.6절: 문턱 0.3%, 구성 변경 분리, 갱신 창(5·6·9·12월), 같은 창의 여러 날은 한 에피소드.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from fin._paths import WORK_DIR, OUTPUTS_DIR
import duckdb
import numpy as np
import pandas as pd

SCHEMA_VERSION = "fin_idx_v1"
CACHE = (WORK_DIR / "fin_cache")
PARAMS = {
    "jump_threshold": 0.003,     # |Δln eps_impl| > 0.3%면 사건 후보. PER 둘째 자리 반올림 잡음(2×0.005/PER)보다 큼
    "comp_min_weight": 0.005,    # T 또는 T−1에 편입·편출 종목 비중 합이 0.5% 이상이면 구성 변경
    "update_months": [5, 6, 9, 12],  # 갱신 창: 사업(5월)·1분기(6월)·반기(9월)·3분기(12월) 보고서 반영 달
    "rel_window": 20,            # 20일 평균 대비
    "pctl_window": 250, "pctl_min_obs": 200,   # PBR 위치: 직전 250거래일, 최소 200일
    "pctl_all_min_obs": 250,     # PBR 위치(2016년부터 전체): 최소 250일
}
COLUMNS = {
    "per_rel20": "PER ÷ 직전 20거래일 평균 PER − 1 (참고: 주가 부분 + 이익 기준 부분)",
    "per_rel20_price": "종가 ÷ 직전 20거래일 평균 종가 − 1 (PER 변수의 주가 부분)",
    "per_rel20_eps": "per_rel20 − per_rel20_price (이익 기준 갱신이 만든 부분, 갱신 뒤 20일 동안만 0에서 벗어남)",
    "eps_basis_d0": "자료 기준일에 이익 기준 갱신이 있었으면 1",
    "eps_comp_d0": "자료 기준일에 구성 변경(대형 편입·편출)으로 이익 기준이 바뀌었으면 1",
    "eps_basis_age": "마지막 이익 기준 갱신(에피소드 첫날) 뒤 지난 거래일 수",
    "eps_basis_chg": "마지막 갱신 에피소드의 누적 변화율 (예: 0.64 = 이익 기준 +64%)",
    "eps_yoy": "KRX 기준 지수 이익의 전년 대비 (작년 같은 갱신 창의 같은 위치와 비교, 구성 변경 제거)",
    "roe_impl": "PBR ÷ PER (KRX 기준 지수 이익 ÷ 순자산)",
    "pbr_pctl_250d": "PBR이 직전 250거래일 값 중 몇 %보다 높은가 (0~1)",
    "pbr_pctl_all": "PBR이 2016년부터 전날까지 값 중 몇 %보다 높은가 (0~1)",
}


def _rp(p) -> pd.DataFrame:
    return duckdb.sql(f"select * from read_parquet('{Path(p).as_posix()}')").df()


def load(cache: Path = CACHE, until: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """밸류에이션 일별, 종목 상장 정보, 날짜별 전 종목 시총 합. until(YYYYMMDD)을 주면 그날까지만(절단 시험용)."""
    v = _rp(cache / "kospi_valuation.parquet").sort_values("d").set_index("d")
    listing = _rp(cache / "kospi_listing.parquet")
    total = _rp(cache / "kospi_total_all.parquet").set_index("d")["kospi_cap"]
    if until:
        v, total = v[v.index <= until], total[total.index <= until]
        listing = listing[listing.first_d <= until].copy()
        # 절단 시점에는 until 이후의 편출을 알 수 없다
        listing.loc[listing.last_d > until, "last_d"] = until
    return v, listing, total


def composition_weight(days: list[str], listing: pd.DataFrame, total: pd.Series) -> pd.Series:
    """날짜 T의 편입·편출 비중: (T에 처음 나타난 종목 시총 ÷ T 전체) + (T−1이 마지막인 종목 시총 ÷ T−1 전체)."""
    w = pd.Series(0.0, index=days)
    first, last = days[0], days[-1]
    pos = {d: i for i, d in enumerate(days)}
    for r in listing.itertuples(index=False):
        if r.first_d != first and r.first_d in pos and r.first_d in total.index:
            w[r.first_d] += r.first_cap / total[r.first_d]
        if r.last_d != last and r.last_d in pos and r.last_d in total.index:
            nxt = pos[r.last_d] + 1
            if nxt < len(days):
                w[days[nxt]] += r.last_cap / total[r.last_d]
    return w


def classify(v: pd.DataFrame, listing: pd.DataFrame, total: pd.Series) -> pd.DataFrame:
    """날마다 이익 기준 변화의 종류를 정한다: basis_update / composition / unknown / ''."""
    d = v.copy()
    d["eps"] = d.close / d.per
    d["bps"] = d.close / d.pbr
    d["dl"] = np.log(d.eps).diff()
    d["comp_w"] = composition_weight(list(d.index), listing, total)
    cw = np.maximum(d.comp_w.values, d.comp_w.shift(1).fillna(0.0).values)
    big = d.dl.abs().values > PARAMS["jump_threshold"]
    month = np.array([int(x[4:6]) for x in d.index])
    kind = np.where(~big, "", np.where(cw >= PARAMS["comp_min_weight"], "composition",
                                       np.where(np.isin(month, PARAMS["update_months"]), "basis_update", "unknown")))
    d["kind"] = kind
    # 구성 변경일의 비율을 1로 둔 연쇄 EPS
    ratio = np.exp(d.dl.fillna(0.0).values)
    ratio[d.kind.values == "composition"] = 1.0
    d["eps_link"] = d.eps.iloc[0] * np.cumprod(ratio)
    return d


def features(d: pd.DataFrame) -> pd.DataFrame:
    """자료 기준일(asof)마다 칸을 계산한다. 모든 계산은 그날까지의 값만 쓴다."""
    n, days = len(d), list(d.index)
    w = PARAMS["rel_window"]
    f = pd.DataFrame(index=d.index)
    f["per_rel20"] = d.per / d.per.rolling(w).mean() - 1
    f["per_rel20_price"] = d.close / d.close.rolling(w).mean() - 1
    f["per_rel20_eps"] = f.per_rel20 - f.per_rel20_price
    f["eps_basis_d0"] = (d.kind == "basis_update").astype(float)
    f["eps_comp_d0"] = (d.kind == "composition").astype(float)
    f["roe_impl"] = d.pbr / d.per

    kind, dl, link = d.kind.values, d.dl.values, d.eps_link.values
    age = np.full(n, np.nan); chg = np.full(n, np.nan); yoy = np.full(n, np.nan)
    ep_key, ep_start, ep_cum = None, None, 1.0
    starts: dict[tuple[int, int], int] = {}   # (연, 월) → 에피소드 첫날 위치
    order: list[int] = []                     # 에피소드 첫날 위치(시간순)
    for i in range(n):
        if kind[i] == "basis_update":
            key = (int(days[i][:4]), int(days[i][4:6]))
            if key != ep_key:
                ep_key, ep_start, ep_cum = key, i, 1.0
                starts[key] = i
                order.append(i)
            ep_cum *= math.exp(dl[i])
        if ep_key is None:
            continue
        age[i] = i - ep_start
        chg[i] = ep_cum - 1
        # 갱신 기준 정렬 전년 대비: 작년 같은 창 에피소드 첫날에서 같은 거래일 수만큼 지난 날과 비교
        a = starts.get((ep_key[0] - 1, ep_key[1]))
        if a is None:
            continue
        ref = a + (i - ep_start)
        nxt = next((s for s in order if s > a), None)   # 작년 그 에피소드 다음 에피소드
        if nxt is not None and ref >= nxt:
            ref = nxt - 1
        yoy[i] = link[i] / link[ref] - 1
    f["eps_basis_age"], f["eps_basis_chg"], f["eps_yoy"] = age, chg, yoy

    pbr = d.pbr.values
    p250 = np.full(n, np.nan); pall = np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(pbr[i]):
            continue
        win = pbr[max(0, i - PARAMS["pctl_window"]):i]
        win = win[np.isfinite(win)]
        if len(win) >= PARAMS["pctl_min_obs"]:
            p250[i] = float(np.mean(win <= pbr[i]))
        past = pbr[:i]
        past = past[np.isfinite(past)]
        if len(past) >= PARAMS["pctl_all_min_obs"]:
            pall[i] = float(np.mean(past <= pbr[i]))
    f["pbr_pctl_250d"], f["pbr_pctl_all"] = p250, pall
    return f[list(COLUMNS)]


def build(cache: Path = CACHE, until: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(세션별 칸 표, 사건 표). 세션 = 자료 기준일의 다음 거래일."""
    v, listing, total = load(cache, until)
    d = classify(v, listing, total)
    f = features(d)
    days = list(d.index)
    out = f.copy()
    out.insert(0, "asof", days)
    # 세션 날짜 = 자료 기준일의 다음 거래일. 마지막 자료일은 달력이 없어 다음 평일(연말 휴장일 제외)로 둔다
    out.index = pd.Index(days[1:] + [_next_weekday(days[-1])], name="date")
    ev = d[d.kind != ""][["close", "per", "eps", "dl", "comp_w", "kind"]].copy()
    ev["eps_change"] = np.exp(ev.dl) - 1
    return out, ev


HOLIDAYS = {"20261225", "20261231", "20270101"}   # 비정형 파이프라인 달력(pipeline/calendar_krx.py)과 같은 값


def _next_weekday(d: str) -> str:
    t = pd.Timestamp(d) + pd.Timedelta(days=1)
    while t.weekday() >= 5 or t.strftime("%Y%m%d") in HOLIDAYS:
        t += pd.Timedelta(days=1)
    return t.strftime("%Y%m%d")


def _iso(x: str) -> str:
    return f"{x[:4]}-{x[4:6]}-{x[6:]}"


def write(out_dir: Path, cache: Path = CACHE) -> dict:
    tab, ev = build(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for date, r in tab.iterrows():
        vals = {f"fin_idx_{c}": (None if not np.isfinite(r[c]) else round(float(r[c]), 6)) for c in COLUMNS}
        rows.append({"date": _iso(date), "asof": _iso(r["asof"]), "values": vals,
                     "ok": {k: int(v is not None) for k, v in vals.items()}})
    doc = {"schema_version": SCHEMA_VERSION, "index_target": "KOSPI",
           "cutoff_rule": "date는 장 전(09:00) 기준 세션. 값은 asof(직전 거래일) 종가까지의 KRX 자료만 사용",
           "missing_policy": "값이 없으면 null, ok=0. 0으로 채우지 않음",
           "params": PARAMS, "columns": {f"fin_idx_{k}": v for k, v in COLUMNS.items()},
           "n_rows": len(rows), "rows": rows}
    (out_dir / "fin_idx_kospi_daily.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    csv = tab.rename(columns={c: f"fin_idx_{c}" for c in COLUMNS})
    csv.index = [_iso(x) for x in csv.index]
    csv["asof"] = [_iso(x) for x in csv["asof"]]
    csv.to_csv(out_dir / "fin_idx_kospi_daily.csv", index_label="date", encoding="utf-8-sig")
    evs = [{"date": _iso(i), "kind": r.kind, "eps_change": round(float(r.eps_change), 5),
            "comp_weight": round(float(r.comp_w), 5), "close": r.close, "per": r.per} for i, r in ev.iterrows()]
    (out_dir / "fin_idx_events.json").write_text(json.dumps(evs, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"],
            "events": ev.kind.value_counts().to_dict()}


if __name__ == "__main__":
    import sys
    print(json.dumps(write(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/yongju")), ensure_ascii=False))
