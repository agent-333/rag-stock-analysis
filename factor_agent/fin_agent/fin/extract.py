"""원천(Drive, 읽기만)에서 재무 에이전트 입력 캐시를 만든다. 큰 파일은 복사하지 않고 필요한 행만 뽑는다.

만드는 것 (기본 위치: .env 의 FACTOR_DATA_DIR 아래 fin_cache):
- theme_caps.parquet : 테마 회사(보통주+우선주) 일별 시총 (KRX kospi_stk)
- kospi_total.parquet: 날짜별 KOSPI 전 종목 시총 합과 종목 수 (거래일 달력으로도 씀)
- prelim.json        : 테마 회사의 DART 분기 잠정실적 파싱 결과

사용: python -m fin.extract  (작업 폴더 factor_agent)
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from fin._paths import FACTOR_AGENT_ROOT, DRIVE_DIR, WORK_DIR, OUTPUTS_DIR
import duckdb
import pandas as pd
import yaml

from fin import prelim
from fin.disclosure_block import filing_kind

DRIVE = DRIVE_DIR
KRX = DRIVE / "KRX Data(2016.01.01~2026.11.30)" / "KRX_API_INDEX"
CACHE = (WORK_DIR / "fin_cache")
STK_FILES = ["kospi_stk_20250101_20251231.csv", "kospi_stk_20260101_20260630.csv", "kospi_stk_20260701_20261130.csv"]
START = "20251001"  # 2026 구간 계산에 필요한 앞 여유(10일 평균, 60일 비중 변화)
PRELIM_MONTHS = [f"2026-{m:02d}" for m in range(1, 12)]  # 2025Q4 잠정(1~2월)부터 빠짐없이


def theme_codes(theme_map: Path) -> tuple[list[str], list[str]]:
    tm = yaml.safe_load(theme_map.read_text(encoding="utf-8"))
    common, allc = [], []
    for th in tm["themes"].values():
        for co in th["companies"]:
            common.append(co["code"])
            allc += [co["code"], *co.get("preferred", [])]
    return sorted(set(common)), sorted(set(allc))


def build(theme_map: Path, out: Path = CACHE) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    common, allc = theme_codes(theme_map)
    files = [(KRX / f).as_posix() for f in STK_FILES]
    c = duckdb.connect()
    c.sql(f"""create table s as
              select BAS_DD d, ISU_CD code, ISU_NM nm, cast(MKTCAP as double) cap
              from read_csv({files}, all_varchar=true) where BAS_DD >= '{START}'""")
    c.sql(f"copy (select d, sum(cap) kospi_cap, count(*) n from s group by d order by d) "
          f"to '{(out / 'kospi_total.parquet').as_posix()}'")
    inlist = ",".join(f"'{x}'" for x in allc)
    c.sql(f"copy (select * from s where code in ({inlist}) order by d, code) "
          f"to '{(out / 'theme_caps.parquet').as_posix()}'")
    rows = prelim.load(DRIVE, PRELIM_MONTHS, set(common))
    (out / "prelim.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    found = {r[0] for r in c.sql(f"select distinct code from read_parquet('{(out / 'theme_caps.parquet').as_posix()}')").fetchall()}
    return {"theme_caps_codes": len(found), "missing_codes": sorted(set(allc) - found),
            "days": c.sql(f"select count(*) from read_parquet('{(out / 'kospi_total.parquet').as_posix()}')").fetchall()[0][0],
            "prelim_rows": len(rows), "prelim_errors": sum(1 for r in rows if r.get("parse_error"))}


# ------------------------------------------------------------------ 지수 블록용 (2016~)
WEB = DRIVE / "KRX Data(2016.01.01~2026.11.30)" / "KRX_WEB_STATS (1)"
# KOSPI 지수 PER·PBR 일별. 2026 상반기는 폴더 바로 아래에 연도 표시 없는 이름으로 있다.
VAL_FILES = ([WEB / "2016_2025" / f"index_valuation_daily_kospi_{y}.json" for y in range(2016, 2026)]
             + [WEB / "index_valuation_daily_kospi.json", WEB / "2026_h2" / "index_valuation_daily_kospi_2026h2.json"])
STK_ALL = ([f"kospi_stk_{y}0101_{y}1231.csv" for y in range(2016, 2026)]
           + ["kospi_stk_20260101_20260630.csv", "kospi_stk_20260701_20261130.csv"])


def _num(x):
    return float(str(x).replace(",", "")) if x not in (None, "", "-") else None


def build_index(out: Path = CACHE, with_caps: bool = True) -> dict:
    """지수 블록 입력: kospi_valuation.parquet(일별 종가·PER·PBR·배당수익률),
    kospi_listing.parquet(종목별 자료상 첫날·마지막 날과 그날 시총: 편입·편출 판별용),
    kospi_total_all.parquet(2016~ 날짜별 전 종목 시총 합)."""
    out.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for f in VAL_FILES:
        for r in json.loads(f.read_text(encoding="utf-8"))["output"]:
            d = r["TRD_DD"].replace("/", "")
            if d in seen:
                continue
            seen.add(d)
            rows.append((d, _num(r["CLSPRC_IDX"]), _num(r.get("WT_PER")), _num(r.get("WT_STKPRC_NETASST_RTO")),
                         _num(r.get("DIV_YD"))))
    c = duckdb.connect()
    c.sql("create table v(d varchar, close double, per double, pbr double, div_yield double)")
    c.executemany("insert into v values (?,?,?,?,?)", rows)
    c.sql(f"copy (select * from v order by d) to '{(out / 'kospi_valuation.parquet').as_posix()}'")
    res = {"valuation_days": len(rows), "first": min(seen), "last": max(seen)}
    if with_caps:
        files = [(KRX / f).as_posix() for f in STK_ALL]
        c.sql(f"""create table a as select BAS_DD d, ISU_CD code, any_value(ISU_NM) nm, sum(cast(MKTCAP as double)) cap
                  from read_csv({files}, all_varchar=true) group by 1, 2""")
        c.sql(f"copy (select d, sum(cap) kospi_cap, count(*) n from a group by d order by d) "
              f"to '{(out / 'kospi_total_all.parquet').as_posix()}'")
        c.sql(f"""copy (
                    select code, min(d) first_d, max(d) last_d,
                           arg_min(cap, d) first_cap, arg_max(cap, d) last_cap, arg_max(nm, d) nm
                    from a group by code order by code
                  ) to '{(out / 'kospi_listing.parquet').as_posix()}'""")
        res["stock_days"] = c.sql("select count(*) from a").fetchall()[0][0]
        res["stocks"] = c.sql("select count(distinct code) from a").fetchall()[0][0]
    return res


# ------------------------------------------------------------------ 공시 블록용 (2026 공시 목록 범위)
def build_stocks(out: Path = CACHE) -> dict:
    """kospi_stk_daily.parquet: KOSPI 전 종목의 일별 시총·종가·등락률 (2025-10-01~, 필요한 열만)."""
    out.mkdir(parents=True, exist_ok=True)
    files = [(KRX / f).as_posix() for f in STK_FILES]
    c = duckdb.connect()
    c.sql(f"""copy (
                select BAS_DD d, ISU_CD code, ISU_NM nm, cast(MKTCAP as double) cap,
                       cast(TDD_CLSPRC as double) close, cast(FLUC_RT as double) / 100 ret
                from read_csv({files}, all_varchar=true) where BAS_DD >= '{START}' order by d, code
              ) to '{(out / 'kospi_stk_daily.parquet').as_posix()}'""")
    r = c.sql(f"select count(*), count(distinct code), min(d), max(d) from read_parquet('{(out / 'kospi_stk_daily.parquet').as_posix()}')").fetchall()[0]
    return {"stock_days": r[0], "stocks": r[1], "first": r[2], "last": r[3]}


DART_FS = (WORK_DIR / "dart_fs")   # 정기보고서 재무제표 정리본과 회사 목록
DART = DRIVE / "OpenDART 공시 (2026.01.01~2026.11.30)"
LIST_MONTHS = [f"2026-{m:02d}" for m in range(1, 12)]
_VALUE_KEYS = ("unit", "revenue", "op", "ni", "ni_owner", "revenue_yoy_base", "op_yoy_base", "ni_yoy_base", "ni_owner_yoy_base")


def _read_prelim(rcept_dt: str, rcept_no: str) -> dict:
    """잠정실적 원문에서 당기 기간과 값을 읽는다. 기간은 값 파싱이 실패해도 남긴다."""
    rec = {"period_start": None, "period_end": None, "read_error": None, "parse_error": None}
    zp = DART / "원문" / f"{rcept_dt[:4]}-{rcept_dt[4:6]}" / f"{rcept_no}.zip"
    try:
        with zipfile.ZipFile(zp) as z:
            t = prelim._text(z.read(z.namelist()[0]))
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as ex:   # 첨부정정은 원문이 없다
        rec["read_error"] = type(ex).__name__
        return rec
    m = re.search(r"당기실적\s+(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", t)
    if m:
        rec["period_start"], rec["period_end"] = m.groups()
    else:   # 2025-09 까지의 옛 양식: 머리글 표기나 접수일로 기간을 정한다
        pe = prelim.old_period(t, rcept_dt)
        if pe:
            rec["period_start"], rec["period_end"], rec["period_basis"] = pe
    try:
        v = prelim.parse_text(t, rcept_dt)
        rec.update({k: v.get(k) for k in _VALUE_KEYS})
    except ValueError as ex:
        rec["parse_error"] = f"{type(ex).__name__}: {ex}"
    return rec


def build_disclosure(out: Path = CACHE) -> dict:
    """공시 블록 입력 캐시를 만든다.

    dis_filings.json          유가증권 회사 자신의 실적 공시(잠정실적·손익구조 변동·결산실적 예고) 목록.
                              잠정실적은 원문에서 당기 기간과 값을 읽는다(값은 공시 블록에서 아직 쓰지 않음)
    dis_regular.json          정기보고서 최초 접수일(회사 × 분기)과 12월 결산 여부
    dis_company_daily.parquet 회사별 일별 시총(보통주+우선주)과 보통주 등락률
    """
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ym in LIST_MONTHS:
        for r in json.loads((DART / "목록" / f"{ym}.json").read_text(encoding="utf-8")):
            if r.get("corp_cls") != "Y":
                continue
            kind = filing_kind(r["report_nm"])
            if kind is None:
                continue
            rec = {"code": r["stock_code"], "name": r["corp_name"], "rcept_dt": r["rcept_dt"], "rcept_no": r["rcept_no"],
                   "report_nm": r["report_nm"].strip(), "kind": kind}
            if kind == "prelim":
                rec.update(_read_prelim(r["rcept_dt"], r["rcept_no"]))
            rows.append(rec)
    (out / "dis_filings.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    c = duckdb.connect()
    reg = c.sql(f"""select any_value(common_cd) code, any_value(period) period, min(first_rcept_dt) first_dt,
                           any_value(report_nm) report_nm
                    from read_parquet('{(DART_FS / 'fs_tidy.parquet').as_posix()}')
                    group by corp_code, bsns_year, reprt_code""").df()
    ym = reg.report_nm.str.extract(r"\((\d{4})\.(\d{2})\)")
    reg["pe_year"], reg["pe_month"] = ym[0], ym[1]
    fy_month = reg[reg.period == "FY"].groupby("code").pe_month.agg(lambda s: s.mode().iloc[0])
    reg["dec_fy"] = reg.code.map(fy_month).fillna("12") == "12"
    reg = reg[reg.pe_month.isin(["03", "06", "09", "12"])].copy()
    reg["quarter"] = reg.pe_year + "Q" + (reg.pe_month.astype(int) // 3).astype(str)
    reg = reg.sort_values("first_dt").drop_duplicates(["code", "quarter"])[["code", "quarter", "first_dt", "period", "dec_fy"]]
    (out / "dis_regular.json").write_text(reg.to_json(orient="records", force_ascii=False), encoding="utf-8")

    tick = pd.read_csv(DART_FS / "universe_tickers.csv", dtype=str, encoding="utf-8-sig")
    uni = set(reg.code)
    tick = tick[tick.common_cd.isin(uni)][["ISU_CD", "common_cd"]]
    c.register("tick", tick)
    stk = (out / "kospi_stk_daily.parquet").as_posix()
    c.sql(f"""copy (
                select s.d, t.common_cd code, sum(s.cap) cap, max(case when s.code = t.common_cd then s.ret end) ret
                from read_parquet('{stk}') s join tick t on s.code = t.ISU_CD group by 1, 2 order by 1, 2
              ) to '{(out / 'dis_company_daily.parquet').as_posix()}'""")
    k = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    return {"filings": k, "prelim_read_error": sum(1 for r in rows if r.get("read_error")),
            "prelim_no_period": sum(1 for r in rows if r["kind"] == "prelim" and not r.get("period_start")),
            "prelim_value_error": sum(1 for r in rows if r.get("parse_error")),
            "regular_rows": len(reg), "companies": len(uni), "non_december": int((~reg.drop_duplicates("code").dec_fy).sum())}


ROOT = Path(__file__).resolve().parent.parent
IBKS_CSV = WORK_DIR / "ibks_kospi_forward_2026.csv"   # IBKS Daily 코스피 행의 2026년 예상 PER 표. structuring 의 `python -m pipeline.cli prepare` 가 원본 PDF 에서 만든다
EVIDENCE = OUTPUTS_DIR / "full_2026_v11" / "doc_evidence.jsonl"


def build_forward(out: Path = CACHE, evidence: Path = EVIDENCE, csv_path: Path = IBKS_CSV) -> dict:
    """fwd_ibks.json: IBK 일간 리포트 KOSPI 행의 2026년 예상 PER·EPS 증가율과, 그 값을 쓸 수 있는 첫 세션.

    세션 판정은 비정형 파이프라인의 근거표(element = tbl_kospi_eps26)를 그대로 따른다.
    """
    sess = {}
    with evidence.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("element") == "tbl_kospi_eps26":
                sess[str(r["doc_id"])] = (r["date"], r["asof_date"], r["doc_date"])
    c = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
    def num(s):
        return pd.to_numeric(s.str.replace(",", ""), errors="coerce")

    c["per26"], c["deps_pct"] = num(c.KOSPI_per2026), num(c.KOSPI_dEPS_pct)
    rows = []
    for r in c.itertuples(index=False):
        if r.report_idx not in sess or not (r.per26 > 0) or pd.isna(r.deps_pct):
            continue
        s, basis, pub = sess[r.report_idx]
        rows.append({"session": s.replace("-", ""), "basis": basis.replace("-", ""), "pub_date": pub.replace("-", ""),
                     "doc_id": r.report_idx, "per26": float(r.per26), "deps_pct": float(r.deps_pct)})
    rows.sort(key=lambda x: x["basis"])
    (out / "fwd_ibks.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return {"evidence_rows": len(sess), "obs": len(rows), "first_basis": rows[0]["basis"], "last_basis": rows[-1]["basis"]}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        print(json.dumps(build_index(), ensure_ascii=False))
    elif len(sys.argv) > 1 and sys.argv[1] == "stocks":
        print(json.dumps(build_stocks(), ensure_ascii=False))
    elif len(sys.argv) > 1 and sys.argv[1] == "forward":
        print(json.dumps(build_forward(), ensure_ascii=False))
    elif len(sys.argv) > 1 and sys.argv[1] == "disclosure":
        print(json.dumps({**build_stocks(), **build_disclosure()}, ensure_ascii=False))
    else:
        tm = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path(__file__).resolve().parent / "rules" / "theme_map_kr.yaml")
        print(json.dumps(build(tm), ensure_ascii=False))
