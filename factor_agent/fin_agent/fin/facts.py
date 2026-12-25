"""회사 단위 사실 규칙: 잠정실적 공시 한 건의 숫자를 '틀리지 않게 정리한 사실'로 바꾼다. LLM 없음.

넣은 규칙은 세 조건을 모두 만족하는 것뿐이다.
  1) 주어진 숫자만으로 답이 정해진다  2) 전체 자료에 돌려 걸리는 비율을 볼 수 있다  3) 기준값(±10% 같은)을 쓰지 않는다
그래서 '개선·악화' 같은 판정과 '수익성하락·기저효과' 같은 꼬리표는 없다. 방향 이름은 부호로만 정하고 크기는 숫자로 같이 준다.

규칙
- 방향: 전년과 당기의 부호로 증가·감소·같음·흑자전환·적자전환·적자축소·적자확대. 값이 없으면 '값없음'.
- 증감률: 전년 값이 0 이하이거나 당기 값이 적자면 비운다(계산하지 않는다).
- 순이익: 지배주주 순이익이 있으면 그것으로, 없으면 전체 순이익으로 본다(ni_basis에 표시).
- 갈림: 영업이익과 순이익의 방향이 좋아짐과 나빠짐으로 갈리면 표시한다. 원인은 이 자료에 없다.
- 금융업: 매출(영업수익)과 이익률을 내지 않는다. 금융업 여부는 재무제표 계정 구조로 가린다(financial_codes).
- 기간·기준: 3개월 문서가 아니면 period_ok=False, 제목에 '연결'이 없으면 별도.

실행: python -m fin.facts outputs/fin_v1/facts
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from fin._paths import WORK_DIR, OUTPUTS_DIR
import duckdb
import pandas as pd

SCHEMA_VERSION = "fin_facts_v1"
CACHE = (WORK_DIR / "fin_cache")
FS_TIDY = (WORK_DIR / "dart_fs/fs_tidy.parquet")
GOOD, BAD = {"증가", "흑자전환", "적자축소"}, {"감소", "적자전환", "적자확대"}
PERIOD_DAYS = (80, 100)


def _num(x):
    try:
        return None if x is None or not math.isfinite(float(x)) else float(x)
    except (TypeError, ValueError):
        return None


def direction(cur, prev) -> str:
    cur, prev = _num(cur), _num(prev)
    if cur is None or prev is None:
        return "값없음"
    if prev < 0:
        return "흑자전환" if cur > 0 else "적자축소" if cur > prev else "적자확대" if cur < prev else "같음"
    if cur < 0:
        return "적자전환"
    return "증가" if cur > prev else "감소" if cur < prev else "같음"


def yoy(cur, prev):
    cur, prev = _num(cur), _num(prev)
    if cur is None or prev is None or prev <= 0 or cur < 0:
        return None
    return cur / prev - 1


def company_facts(r: dict, financial: bool = False) -> dict:
    """r: dis_filings.json의 잠정실적 한 건(원 단위)."""
    g = lambda k: _num(r.get(k))
    rev, rev0, op, op0 = g("revenue"), g("revenue_yoy_base"), g("op"), g("op_yoy_base")
    own = g("ni_owner") is not None and g("ni_owner_yoy_base") is not None
    ni, ni0 = (g("ni_owner"), g("ni_owner_yoy_base")) if own else (g("ni"), g("ni_yoy_base"))
    op_dir, ni_dir = direction(op, op0), direction(ni, ni0)
    split = ("영업↑순이익↓" if op_dir in GOOD and ni_dir in BAD else "영업↓순이익↑" if op_dir in BAD and ni_dir in GOOD else None)
    margin = lambda a, b: None if financial or a is None or not b or b <= 0 else a / b
    m1, m0 = margin(op, rev), margin(op0, rev0)
    days = (pd.Timestamp(r["period_end"]) - pd.Timestamp(r["period_start"])).days if r.get("period_end") and r.get("period_start") else None
    return {
        "op_dir": op_dir, "op_yoy": yoy(op, op0), "still_loss": None if op is None else op < 0,
        "ni_dir": ni_dir, "ni_yoy": yoy(ni, ni0), "ni_basis": None if ni is None else ("지배주주" if own else "전체"),
        "ni_all_dir": direction(g("ni"), g("ni_yoy_base")),
        "split": split, "sign_differ": None if op is None or ni is None else (op < 0) != (ni < 0),
        "financial": bool(financial), "rev_yoy": None if financial else yoy(rev, rev0),
        "margin_now": m1, "margin_year_ago": m0, "margin_chg_pp": None if m1 is None or m0 is None else (m1 - m0) * 100,
        "period_ok": None if days is None else PERIOD_DAYS[0] <= days <= PERIOD_DAYS[1],
        "basis": "연결" if "연결" in (r.get("report_nm") or "") else "별도",
    }


def financial_codes(fs_tidy: Path = FS_TIDY) -> set[str]:
    """손익계산서에 이자수익·수수료수익·보험수익 계정이 있고 매출원가·매출총이익이 없는 회사."""
    q = f"""select common_cd from read_parquet('{fs_tidy.as_posix()}') where sj_div in ('IS','CIS') group by 1
            having count(*) filter (where account_id in ('ifrs-full_InterestRevenueCalculatedUsingEffectiveInterestMethod',
                   'ifrs-full_FeeAndCommissionIncome', 'ifrs-full_InsuranceRevenue', 'ifrs-full_InterestRevenueExpense')) > 0
               and count(*) filter (where account_id in ('ifrs-full_CostOfSales', 'ifrs-full_GrossProfit')) = 0"""
    return set(duckdb.sql(q).df().common_cd)


def load_quarterly(cache: Path = CACHE) -> pd.DataFrame:
    """분기(3개월) 잠정실적을 회사·분기당 한 건으로: 연결 우선, 가장 늦은 접수."""
    p = pd.DataFrame(json.loads((cache / "dis_filings.json").read_text(encoding="utf-8")))
    p = p[(p.kind == "prelim") & p.parse_error.isna() & p.read_error.isna()].copy()
    p["days"] = (pd.to_datetime(p.period_end) - pd.to_datetime(p.period_start)).dt.days
    p = p[p.days.between(*PERIOD_DAYS)]
    p["cons"] = p.report_nm.str.contains("연결").astype(int)
    return p.sort_values(["cons", "rcept_no"]).drop_duplicates(["code", "period_end"], keep="last")


def run(out_dir: Path, cache: Path = CACHE) -> dict:
    fin = financial_codes()
    p = load_quarterly(cache)
    rows = []
    for r in p.to_dict("records"):
        f = company_facts(r, financial=r["code"] in fin)
        y, m = int(r["period_end"][:4]), int(r["period_end"][5:7])
        rows.append({"code": r["code"], "name": r["name"], "quarter": f"{y}Q{(m - 1) // 3 + 1}", "rcept_dt": r["rcept_dt"], "rcept_no": r["rcept_no"],
                     **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in f.items()}})
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {"schema_version": SCHEMA_VERSION, "설명": "2026년 분기 잠정실적 공시의 회사 단위 사실. 기준값 없이 부호와 주어진 숫자로만 정함",
           "n_rows": len(rows), "n_financial_codes": len(fin), "rows": rows}
    (out_dir / "fin_facts_company_2026.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows": len(rows), "companies": int(p.code.nunique()), "financial_in_rows": int(sum(r["financial"] for r in rows))}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]) if len(sys.argv) > 1 else (OUTPUTS_DIR / "fin_v1/facts")), ensure_ascii=False))
