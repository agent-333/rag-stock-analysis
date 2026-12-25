"""테마별 요소 입력 칸 계산 v1 (LLM 없음). 기준표 rules/rubric_fin_v1.yaml과 짝.

요소: E1 실적 방향, E3 이익률, E4 밸류에이션, E5 변화 쏠림. E2·E6은 비정형 칸 대기(보류).
시점 규칙
- 공시 값은 최초 접수일(잠정은 접수일)의 다음 거래일부터 쓴다. 같은 (회사, 분기, 항목)은 그때까지 나온 것 중 가장 늦은 값.
- 세션 s의 시총은 s 직전 거래일 종가. 10거래일 평균도 직전 거래일에서 끝난다.
- 날짜끼리 상태를 공유하지 않는다. 어떤 세션 목록으로 돌려도 같은 날짜는 같은 값(거래일 달력 기준).
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from fin._paths import WORK_DIR
import duckdb
import numpy as np
import pandas as pd
import yaml

SCHEMA_VERSION = "fin_inputs_v1"
CACHE = (WORK_DIR / "fin_cache")
ACC_IS = {
    "revenue": "ifrs-full_Revenue",
    "op": "dart_OperatingIncomeLoss",
    "ni_owner": "ifrs-full_ProfitLossAttributableToOwnersOfParent",
    "ni": "ifrs-full_ProfitLoss",
}
ACC_BS = {
    "equity_owner": "ifrs-full_EquityAttributableToOwnersOfParent",
    "equity": "ifrs-full_Equity",
}
PERIOD_Q = {"1Q": 1, "H1": 2, "3Q": 3, "FY": 4}
SRC_RANK = {"dart_regular": 0, "dart_prelim_unit_원": 1, "dart_prelim_unit_천원": 2,
            "dart_prelim_unit_백만원": 3, "dart_prelim_unit_억원": 4, "dart_prelim_unit_조원": 5}


@dataclass
class Paths:
    fs_tidy: Path = (WORK_DIR / "dart_fs/fs_tidy.parquet")
    cache: Path = CACHE
    theme_map: Path = (Path(__file__).resolve().parent / "rules" / "theme_map_kr.yaml")
    kospi_val_json: list[Path] = field(default_factory=list)  # (옛 방식) KRX 지수 밸류에이션 JSON. 캐시가 있으면 안 씀


def _rp(p) -> pd.DataFrame:
    """pyarrow 없이 parquet 읽기."""
    return duckdb.sql(f"select * from read_parquet('{Path(p).as_posix()}')").df()


def _ymd(s: str) -> str:
    return s.replace("-", "")


def _iso(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def _fin(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


class Calendar:
    """KOSPI 거래일 달력 (KRX 종목 시총 자료의 날짜)."""

    def __init__(self, days):
        self.days = sorted(days)
        self.pos = {d: i for i, d in enumerate(self.days)}

    def next_after(self, d: str) -> str:
        """d 다음 거래일. 달력 이전 날짜면 다음 평일로 근사(2026 구간 판단에는 영향 없음)."""
        i = bisect.bisect_right(self.days, d)
        if self.days[0] <= d and i < len(self.days):
            return self.days[i]
        t = pd.Timestamp(d) + pd.Timedelta(days=1)
        while t.weekday() >= 5:
            t += pd.Timedelta(days=1)
        return t.strftime("%Y%m%d")

    def prev(self, d: str) -> str:
        i = bisect.bisect_left(self.days, d)
        if i == 0:
            raise ValueError(f"달력 첫날({self.days[0]}) 이전 거래일 없음: {d}")
        return self.days[i - 1]

    def shift(self, d: str, n: int) -> str | None:
        """거래일 d에서 n거래일 이동. 범위 밖이면 None."""
        i = self.pos[d] + n
        return self.days[i] if 0 <= i < len(self.days) else None


def qshift(q: str, n: int) -> str:
    y, k = int(q[:4]), int(q[5])
    i = y * 4 + (k - 1) + n
    return f"{i // 4}Q{i % 4 + 1}"


# ------------------------------------------------------------------ 사실 표
def quarterly_facts(paths: Paths, codes: list[str], cal: Calendar) -> tuple[pd.DataFrame, list[dict]]:
    """회사 × 분기 × 항목 사실 표. 항목 X의 같은 보고서 전년 비교 값은 X_py (D5).

    정기보고서: 1Q·반기·3Q는 3개월 값(thstrm_amount)과 전년 같은 분기(frmtrm_q_amount).
    4분기는 사업보고서 연간 − 같은 해 3분기 누적. 같은 재무제표 구분·통화일 때만, 매출 검사 통과 시만.
    잠정실적: 당해실적과 전년동기실적. 재무상태표(자본)는 분기말 잔액.
    """
    inlist = ",".join(f"'{x}'" for x in codes)
    accs = ",".join(f"'{a}'" for a in [*ACC_IS.values(), *ACC_BS.values()])
    fs = duckdb.sql(f"""
        select common_cd code, bsns_year yr, period, fs_div, currency, sj_div, account_id, rcept_no,
               first_rcept_dt, is_later_version, thstrm_amount t, thstrm_add_amount ta,
               frmtrm_amount f, frmtrm_q_amount fq, frmtrm_add_amount fa
        from read_parquet('{paths.fs_tidy.as_posix()}')
        where common_cd in ({inlist}) and account_id in ({accs}) and sj_div in ('IS','CIS','BS')
    """).df()
    inv = {**{v: k for k, v in ACC_IS.items()}, **{v: k for k, v in ACC_BS.items()}}
    fs["item"] = fs["account_id"].map(inv)
    fs = fs[~((fs.item.isin(ACC_IS)) & (fs.sj_div == "BS")) & ~((fs.item.isin(ACC_BS)) & (fs.sj_div != "BS"))]
    # 회사·연도마다 재무제표 구분 하나만(연결 우선): 4분기 빼기에서 연결·별도가 섞이지 않게
    has_cfs = fs[fs.fs_div == "CFS"].groupby(["code", "yr"]).size()
    fs["keep_div"] = [("CFS" if (c, y) in has_cfs.index else "OFS") for c, y in zip(fs.code, fs.yr)]
    fs = fs[fs.fs_div == fs.keep_div].drop_duplicates(["code", "yr", "period", "item"])

    rows, quarantine = [], []

    def add(code, q, item, value, r, py=None):
        base = dict(code=code, quarter=q, source="dart_regular", rcept_no=r["rcept_no"],
                    filed=r["first_rcept_dt"], available=cal.next_after(r["first_rcept_dt"]),
                    later_version=bool(r["is_later_version"]))
        if value is not None and not pd.isna(value):
            rows.append(dict(base, item=item, value=float(value)))
        if py is not None and not pd.isna(py):
            rows.append(dict(base, item=item + "_py", value=float(py)))

    for (code, yr), g in fs.groupby(["code", "yr"]):
        gi = {(r.period, r.item): r for r in g.itertuples(index=False)}
        # 4분기 매출 검사 (회계사 검토 #6): 음수, 연간의 10% 미만·45% 초과면 그 해 4분기 전체 격리
        q4_ok = False
        fy, q3 = gi.get(("FY", "revenue")), gi.get(("3Q", "revenue"))
        if fy is not None and q3 is not None and fy.currency == q3.currency and not pd.isna(q3.ta):
            q4 = fy.t - q3.ta
            q4_ok = fy.t > 0 and 0.10 * fy.t <= q4 <= 0.45 * fy.t
            if not q4_ok:
                quarantine.append({"code": code, "year": yr, "q4_revenue": q4, "fy_revenue": fy.t})
        for (per, item), r in gi.items():
            q = f"{yr}Q{PERIOD_Q[per]}"
            if item in ACC_BS:
                add(code, q, item, r.t, r._asdict())
                continue
            if per == "FY":
                r3 = gi.get(("3Q", item))
                if not q4_ok or r3 is None or r3.currency != r.currency or pd.isna(r3.ta):
                    continue
                val = r.t - r3.ta
                py = (r.f - r3.fa) if not (pd.isna(r.f) or pd.isna(r3.fa)) else None
                add(code, q, item, val, r._asdict(), py)
            else:
                add(code, q, item, r.t, r._asdict(), r.fq)
    reg = pd.DataFrame(rows)

    pre = json.loads((paths.cache / "prelim.json").read_text(encoding="utf-8"))
    prow = []
    for r in pre:
        if r.get("parse_error") or not r.get("is_3m"):
            continue
        base = dict(code=r["stock_code"], quarter=r["quarter"], source="dart_prelim_unit_" + r["unit"],
                    rcept_no=r["rcept_no"], filed=r["rcept_dt"], available=cal.next_after(r["rcept_dt"]),
                    later_version=False)
        for item in ACC_IS:
            for key, name in ((item, item), (item + "_yoy_base", item + "_py")):
                v = r.get(key)
                if v is not None and not pd.isna(v):
                    prow.append(dict(base, item=name, value=float(v)))
    facts = pd.concat([reg, pd.DataFrame(prow)], ignore_index=True)
    facts["src_rank"] = facts["source"].map(SRC_RANK).fillna(9)
    return facts, quarantine


def known_at(facts: pd.DataFrame, s: str) -> dict:
    """세션 s에 알려진 값 사전 {(code, quarter, item): row}. available ≤ s 중 가장 늦게 나온 값,
    같은 날이면 정밀한 판(정기 > 원 > 백만원 > 억원 > 조원)."""
    k = facts[facts["available"] <= s].sort_values(["available", "src_rank"], ascending=[False, True])
    k = k.drop_duplicates(["code", "quarter", "item"])
    return {(r["code"], r["quarter"], r["item"]): r for r in k.to_dict("records")}


def restatement_check(facts: pd.DataFrame) -> pd.DataFrame:
    """정기보고서 값과 잠정실적 값의 차이(정정본·잠정→확정 조정 표시용)."""
    reg = facts[facts.source == "dart_regular"]
    pre = facts[facts.source.str.startswith("dart_prelim")].sort_values("src_rank").drop_duplicates(
        ["code", "quarter", "item"])
    m = reg.merge(pre[["code", "quarter", "item", "value", "rcept_no"]], on=["code", "quarter", "item"],
                  suffixes=("", "_prelim"))
    m["diff_pct"] = (m["value"] / m["value_prelim"] - 1) * 100
    return m


# ------------------------------------------------------------------ 밸류에이션 상태(매 거래일)
def _ttm(kv, c, qs):
    """회사 c의 최근 4개 연속 분기 지배주주순이익 합. 없으면 당기순이익으로 대체(표시)."""
    last = next((q for q in qs if (c, q, "ni_owner") in kv or (c, q, "ni") in kv), None)
    if last is None:
        return None, [], []
    tot, ev, fb = 0.0, [], []
    for j in range(4):
        q = qshift(last, -j)
        r = kv.get((c, q, "ni_owner"))
        if r is None:
            r = kv.get((c, q, "ni"))
            if r is not None:
                fb.append(f"{c}:{q}")
        if r is None:
            return None, ev, fb
        tot += r["value"]
        ev.append({"code": c, "quarter": q, "item": r["item"], "rcept_no": r["rcept_no"],
                   "source": r["source"], "available": r["available"]})
    return tot, ev, fb


def _equity(kv, c, qs):
    """회사 c의 가장 최근 분기말 지배주주지분(없으면 자본총계, 표시)."""
    for q in qs:
        for item in ("equity_owner", "equity"):
            r = kv.get((c, q, item))
            if r is not None:
                return r["value"], q, item, {"code": c, "quarter": q, "item": item, "rcept_no": r["rcept_no"],
                                             "source": r["source"], "available": r["available"]}
    return None, None, None, None


def valuation_state(cos, kv, qs, cap_prev, cap10_prev) -> dict:
    capv = cap_prev[cos].astype(float)
    cap = float(capv.sum())
    cap10 = float(cap10_prev[cos].sum()) if cap10_prev is not None and not cap10_prev[cos].isna().any() else None
    ttm, ev, fb, miss_t = 0.0, [], [], []
    for c in cos:
        v, e, f = _ttm(kv, c, qs)
        ev += e
        fb += f
        if v is None:
            miss_t.append(c)
        else:
            ttm += v
    eq, eq_q, eq_fb, miss_e = 0.0, {}, [], []
    for c in cos:
        v, q, item, e = _equity(kv, c, qs)
        if v is None:
            miss_e.append(c)
            continue
        eq += v
        eq_q[c] = q
        ev.append(e)
        if item == "equity":
            eq_fb.append(f"{c}:{q}")
    ttm = ttm if not miss_t else None
    eq = eq if not miss_e else None
    return {
        "cap": cap, "cap10": cap10, "ttm": ttm, "equity": eq,
        "per": cap / ttm if _fin(ttm) and ttm > 0 else None,
        "per10": cap10 / ttm if _fin(ttm) and ttm > 0 and cap10 else None,
        "pbr": cap / eq if _fin(eq) and eq > 0 else None,
        "pbr10": cap10 / eq if _fin(eq) and eq > 0 and cap10 else None,
        "ni_fallback": fb, "equity_fallback": eq_fb, "missing_ttm": miss_t, "missing_equity": miss_e,
        "equity_quarters": eq_q, "evidence": ev,
    }


# ------------------------------------------------------------------ 분기 요소(E1·E3·E5)
def theme_quarter(th, cos, capv, kv, qs, rb) -> dict:
    cm, b1 = rb["common"], rb["E1"]["breadth"]
    basis = "op" if th.get("profit_basis") == "operating" else "ni"
    theme_cap = float(capv.sum())
    cov_by_q, n_by_q, qstar = {}, {}, None
    for q in qs:
        rep = [c for c in cos if (c, q, basis) in kv]
        cov_by_q[q] = float(capv[rep].sum()) / theme_cap if rep else 0.0
        n_by_q[q] = len(rep)
        if qstar is None and cov_by_q[q] >= cm["qstar_min_cap_cov"] and len(rep) >= cm["qstar_min_companies"]:
            qstar = q
    if qstar is None:
        why = "공시 회사 시총 70%·2곳 이상인 분기 없음"
        h = {"inputs": {"basis_quarter": None}, "evidence_ids": [], "status": "hold", "hold_reason": why}
        return {"E1": dict(h), "E3": dict(h), "E5": dict(h)}
    nxt, q0 = qshift(qstar, 1), qshift(qstar, -4)

    ev, base_src, restated = [], {}, []

    def take(c, q, item):
        r = kv[(c, q, item)]
        ev.append({"code": c, "quarter": q, "item": item, "rcept_no": r["rcept_no"], "source": r["source"],
                   "available": r["available"], "later_version": bool(r["later_version"])})
        return float(r["value"])

    def base_val(c, item):
        """전년 동기 값: 같은 보고서 비교 칸 우선(D5), 없으면 작년 원공시."""
        if (c, qstar, item + "_py") in kv:
            v = take(c, qstar, item + "_py")
            if (c, q0, item) in kv:
                o = float(kv[(c, q0, item)]["value"])
                if o and abs(v / o - 1) > 0.005:
                    restated.append({"code": c, "item": item, "base_now": v, "base_original": o,
                                     "diff_pct": round((v / o - 1) * 100, 2)})
            base_src[c] = "comparative"
            return v
        if (c, q0, item) in kv:
            base_src.setdefault(c, "original")
            return take(c, q0, item)
        return None

    p1, p0, r1, r0 = {}, {}, {}, {}
    for c in cos:
        if (c, qstar, basis) not in kv or (c, qstar, "revenue") not in kv:
            continue
        b, br = base_val(c, basis), base_val(c, "revenue")
        if b is None or br is None:
            continue
        p1[c], p0[c] = take(c, qstar, basis), b
        r1[c], r0[c] = take(c, qstar, "revenue"), br
    paired = list(p1)
    status_ok = bool(paired) and float(capv[paired].sum()) / theme_cap >= cm["qstar_min_cap_cov"]
    hold_reason = None if status_ok else "짝지은 표본 시총 70% 미만"
    S1, S0, R1, R0 = sum(p1.values()), sum(p0.values()), sum(r1.values()), sum(r0.values())
    growth_ok = S0 > 0 and R0 > 0 and S0 >= cm["growth_min_base_margin"] * R0
    paired_cov = float(capv[paired].sum()) / theme_cap if paired else 0.0

    # 회사별 개선·악화·보합 (±5%, 1년 전 이익 ≤ 0이면 Δ이익/매출 ±0.5%)
    up, down, flat = [], [], []
    for c in paired:
        if p0[c] > 0:
            g = p1[c] / p0[c] - 1
            band = b1["company_flat_band"]
        else:
            g = (p1[c] - p0[c]) / r0[c] if r0[c] else 0.0
            band = b1["company_flat_band_rev"]
        (up if g > band else down if g < -band else flat).append(c)
    usable = (len(paired) >= b1["usable_min_company_share"] * len(cos) and paired_cov >= b1["usable_min_cap_cov"])
    rev_jump = [c for c in paired if r0[c] and abs(r1[c] / r0[c] - 1) > 0.30]
    later = sorted({e["code"] + ":" + e["quarter"] for e in ev if e["later_version"]})
    common = {"basis_quarter": qstar, "compare_quarter": q0, "theme_n": len(cos), "paired_n": len(paired),
              "paired_cap_cov": paired_cov, "next_quarter": nxt, "next_quarter_cap_cov": cov_by_q.get(nxt, 0.0),
              "next_quarter_n": n_by_q.get(nxt, 0), "base_source": base_src, "restated_base": restated,
              "uses_later_version": later}
    e1 = {"inputs": {**common, "profit_item": basis,
                     "profit_sum_yoy": (S1 / S0 - 1) if growth_ok else None,
                     "profit_delta_over_base_rev": (S1 - S0) / R0 if R0 else None,
                     "revenue_sum_yoy": R1 / R0 - 1 if R0 > 0 else None,
                     "improved_n": len(up), "worsened_n": len(down), "flat_n": len(flat),
                     "improved_share": len(up) / len(paired) if paired else None,
                     "worsened_share": len(down) / len(paired) if paired else None,
                     "breadth_usable": usable, "breadth_partial": usable and len(paired) < len(cos),
                     "revenue_jump_companies": rev_jump},
          "evidence_ids": ev, "status": "ok" if status_ok else "hold", "hold_reason": hold_reason}
    e3 = {"inputs": {**common, "margin_now": S1 / R1 if R1 else None,
                     "margin_year_ago": S0 / R0 if R0 else None,
                     "margin_chg_pp": (S1 / R1 - S0 / R0) * 100 if R1 and R0 else None,
                     "dram_nand_spot": None},
          "evidence_ids": ev, "status": e1["status"], "hold_reason": hold_reason}

    # E5 변화 쏠림: 상위 2사(전일 시총) vs 나머지
    e5in = {"basis_quarter": qstar, "paired_n": len(paired)}
    if len(paired) >= rb["E5"]["min_paired"]:
        top2 = list(capv[paired].sort_values(ascending=False).index[:2])
        rest = [c for c in paired if c not in top2]

        def grp(cs):
            s1, s0, rr0 = sum(p1[c] for c in cs), sum(p0[c] for c in cs), sum(r0[c] for c in cs)
            return s1, s0, rr0
        t1, t0, tr0 = grp(top2)
        o1, o0, or0 = grp(rest)
        mb = cm["growth_min_base_margin"]
        log_ok = t0 > 0 and o0 > 0 and t1 > 0 and o1 > 0 and t0 >= mb * tr0 and o0 >= mb * or0
        e5in.update({"top2": top2, "rest": rest,
                     "top2_profit_yoy": t1 / t0 - 1 if t0 > 0 else None,
                     "rest_profit_yoy": o1 / o0 - 1 if o0 > 0 else None,
                     "top2_delta_over_rev": (t1 - t0) / tr0 if tr0 else None,
                     "rest_delta_over_rev": (o1 - o0) / or0 if or0 else None})
        if log_ok:
            e5in["measure"], e5in["log_ratio"] = "log_ratio", math.log(t1 / t0) - math.log(o1 / o0)
            e5in["delta_gap"] = None
        else:
            e5in["measure"], e5in["log_ratio"] = "delta_gap", None
            e5in["delta_gap"] = ((t1 - t0) / tr0 - (o1 - o0) / or0) if tr0 and or0 else None
        x = e5in["log_ratio"] if log_ok else e5in["delta_gap"]
        e5in["leader"] = None if x is None else ("상위 2사" if x > 0 else "나머지")
    # 수준 쏠림·시총 쏠림(입력 칸만)
    pos = sorted((max(v, 0.0) for v in p1.values()), reverse=True)
    cs = capv.sort_values(ascending=False)
    e5in.update({"profit_top2_share_level": sum(pos[:2]) / sum(pos) if sum(pos) > 0 else None,
                 "cap_top1": cs.index[0], "cap_top1_share": float(cs.iloc[0]) / theme_cap,
                 "cap_top2_share": float(cs.iloc[:2].sum()) / theme_cap})
    ok5 = status_ok and len(paired) >= rb["E5"]["min_paired"] and _fin(
        e5in.get("log_ratio") if e5in.get("measure") == "log_ratio" else e5in.get("delta_gap"))
    e5 = {"inputs": e5in, "evidence_ids": ev, "status": "ok" if ok5 else "hold",
          "hold_reason": None if ok5 else (hold_reason or "짝지은 회사 3곳 미만 또는 값 없음")}
    return {"E1": e1, "E3": e3, "E5": e5}


# ------------------------------------------------------------------ 전체 계산
def compute(paths: Paths, sessions: list[str], rubric: dict, themes: list[str] | None = None):
    tm = yaml.safe_load(paths.theme_map.read_text(encoding="utf-8"))
    caps = _rp(paths.cache / "theme_caps.parquet")
    tot = _rp(paths.cache / "kospi_total.parquet").set_index("d")["kospi_cap"]
    cal = Calendar(list(tot.index))
    p2c = {}
    for th in tm["themes"].values():
        for co in th["companies"]:
            for code in (co["code"], *co.get("preferred", [])):
                p2c[code] = co["code"]
    caps = caps[caps.code.isin(p2c)].copy()
    caps["common"] = caps.code.map(p2c)
    cap_co = caps.groupby(["d", "common"])["cap"].sum().unstack().sort_index()
    k_sm = rubric["E4"]["smoothing_days"]
    cap10 = cap_co.rolling(k_sm, min_periods=k_sm).mean()

    codes = sorted({co["code"] for th in tm["themes"].values() for co in th["companies"]})
    facts, quarantine = quarterly_facts(paths, codes, cal)
    themes = themes or list(tm["themes"])
    sessions = sorted(_ymd(s) for s in sessions)
    lo, hi = (_ymd(x) for x in rubric["E4"]["base_window"])
    # 밸류에이션 상태는 거래일마다(기준 분포, 20일 분해, 60일 비중 변화에 필요)
    first = cal.days[max(1, 0)]
    vdays = [d for d in cal.days if d > first and d <= max(sessions[-1], hi)]
    state: dict[str, dict[str, dict]] = {t: {} for t in themes}
    qrows = {}
    for d in vdays:
        prev = cal.prev(d)
        kv = known_at(facts, d)
        qs = sorted({k[1] for k in kv}, reverse=True)
        for t in themes:
            th = tm["themes"][t]
            cos = [co["code"] for co in th["companies"]]
            v = valuation_state(cos, kv, qs, cap_co.loc[prev], cap10.loc[prev] if prev in cap10.index else None)
            v["share"] = v["cap"] / float(tot.loc[prev])
            v["cap_date"] = prev
            state[t][d] = v
            if d in sessions:
                # 테마 회사 시총만 넘긴다(다른 테마 회사가 분모에 섞이지 않게)
                qrows[(d, t)] = theme_quarter(th, cos, cap_co.loc[prev, cos].astype(float), kv, qs, rubric)

    rows = []
    for s in sessions:
        for t in themes:
            th = tm["themes"][t]
            metric = th.get("valuation_metric", rubric["E4"]["metric_default"])
            st = state[t][s]
            base = {m: [state[t][d][m] for d in state[t] if lo <= d <= hi and d < s and _fin(state[t][d][m])]
                    for m in ("per", "pbr")}

            def pctl(m):
                cur = st[m + "10"]
                return float(np.mean([b <= cur for b in base[m]])) if base[m] and _fin(cur) else None
            e4in = {"valuation_metric": metric, "cap_date": st["cap_date"], "theme_cap_krw": st["cap"],
                    "theme_cap_10d_krw": st["cap10"], "ttm_ni_owner_krw": st["ttm"], "equity_owner_krw": st["equity"],
                    "per_ttm": st["per"], "per_ttm_10d": st["per10"], "per_pctl_vs_2026h1": pctl("per"),
                    "pbr": st["pbr"], "pbr_10d": st["pbr10"], "pbr_pctl_vs_2026h1": pctl("pbr"),
                    "metric_value_10d": st[metric + "10"], "metric_pctl": pctl(metric),
                    "base_n_days": len(base[metric]), "ni_fallback_used": st["ni_fallback"],
                    "equity_fallback_used": st["equity_fallback"], "equity_quarters": st["equity_quarters"],
                    "missing_ttm": st["missing_ttm"], "missing_equity": st["missing_equity"]}
            # 20거래일 분해: ln 배수 변화 = ln 시총 변화 − ln 분모 변화 (항등식)
            s20, s5 = cal.shift(s, -20), cal.shift(s, -5)
            o = state[t].get(s20) if s20 else None
            lg = lambda a, b: math.log(a / b) if _fin(a) and _fin(b) and a > 0 and b > 0 else None  # noqa: E731
            if o:
                e4in.update({"cap_chg_20d_log": lg(st["cap"], o["cap"]), "ttm_chg_20d_log": lg(st["ttm"], o["ttm"]),
                             "equity_chg_20d_log": lg(st["equity"], o["equity"]),
                             "per_chg_20d_log": lg(st["per"], o["per"]), "pbr_chg_20d_log": lg(st["pbr"], o["pbr"])})
            den = "ttm" if metric == "per" else "equity"
            o5 = state[t].get(s5) if s5 else None
            e4in["denominator_updated_within_5d"] = bool(o5 and _fin(o5[den]) and _fin(st[den])
                                                         and abs(st[den] / o5[den] - 1) > 1e-9)
            ok4 = _fin(e4in["metric_pctl"]) and e4in["base_n_days"] >= rubric["E4"]["min_base_days"]
            why4 = None if ok4 else ("기준 일수 60일 미만" if _fin(e4in["metric_pctl"]) else "배수 또는 기준 분포 없음")
            e4 = {"inputs": e4in, "evidence_ids": st["evidence"], "status": "ok" if ok4 else "hold", "hold_reason": why4}

            q = qrows[(s, t)]
            # E5 입력: 지수 비중과 그 변화(거래일 달력 기준)
            q["E5"]["inputs"]["theme_share_of_kospi"] = st["share"]
            for lag in (20, 60):
                sl = cal.shift(s, -lag)
                q["E5"]["inputs"][f"theme_share_chg_{lag}d_pp"] = (
                    (st["share"] - state[t][sl]["share"]) * 100 if sl in state[t] else None)
            res = {"E1": q["E1"], "E3": q["E3"], "E4": e4, "E5": q["E5"]}
            for el in ("E1", "E3", "E4", "E5"):
                rows.append(dict(session_date=_iso(s), index_target="KOSPI", theme_id=t, element=el, **res[el],
                                 schema_version=SCHEMA_VERSION, map_version=tm["map_version"]))
            for el, why in (("E2", "비정형 칸(예상 이익 수정 폭) 대기"), ("E6", "비정형 칸(실적 발표 일정) 대기")):
                rows.append(dict(session_date=_iso(s), index_target="KOSPI", theme_id=t, element=el, inputs={},
                                 status="hold", hold_reason=why, evidence_ids=[],
                                 schema_version=SCHEMA_VERSION, map_version=tm["map_version"]))
    attach_kospi_valuation(rows, paths.kospi_val_json, cal, paths.cache / "kospi_valuation.parquet")
    meta = {"facts": facts, "restatements": restatement_check(facts), "q4_quarantine": quarantine,
            "state": state, "calendar": cal}
    return rows, meta


def attach_kospi_valuation(rows: list[dict], files: list[Path], cal: Calendar, cache_parquet: Path | None = None) -> None:
    """KRX KOSPI 지수 PER·PBR(직전 거래일)을 E4에 붙인다. KRX 지수 배수는 KRX 기준 이익·자본이라
    테마 값(분기 TTM, 최근 분기말 자본)과 정의가 달라 비율은 수준보다 변화로 읽는다."""
    per, pbr = {}, {}
    if cache_parquet is not None and Path(cache_parquet).exists():   # fin.extract index가 만든 2016~ 일별 표
        v = _rp(cache_parquet)
        per = {d: float(x) for d, x in zip(v.d, v.per) if pd.notna(x)}
        pbr = {d: float(x) for d, x in zip(v.d, v.pbr) if pd.notna(x)}
        files = []
    for f in files or []:
        for r in json.loads(Path(f).read_text(encoding="utf-8"))["output"]:
            d = r["TRD_DD"].replace("/", "")
            for src, dst in (("WT_PER", per), ("WT_STKPRC_NETASST_RTO", pbr)):
                x = r.get(src)
                if x not in (None, "", "-"):
                    dst[d] = float(str(x).replace(",", ""))
    for r in rows:
        if r["element"] != "E4":
            continue
        prev = cal.prev(_ymd(r["session_date"]))
        i = r["inputs"]
        i["kospi_per"], i["kospi_pbr"], i["kospi_val_date"] = per.get(prev), pbr.get(prev), prev
        i["per_rel_kospi"] = i["per_ttm"] / per[prev] if _fin(i.get("per_ttm")) and per.get(prev) else None
        i["pbr_rel_kospi"] = i["pbr"] / pbr[prev] if _fin(i.get("pbr")) and pbr.get(prev) else None
        if prev in per:
            r["evidence_ids"] = [*r["evidence_ids"], {"source": "krx_index_valuation_daily_kospi", "date": prev}]
