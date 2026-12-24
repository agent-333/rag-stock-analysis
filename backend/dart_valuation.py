"""(b) 일별 PER·PBR 계산: KRX 시가총액 ÷ OpenDART 지배주주 순이익·자본.

사용 예:
    python dart_industry.py                                   # 먼저 실행 (결산월 정보 필요)
    python dart_valuation.py --start 20260101 --end 20260630

핵심 규칙 (미래 정보 누출 방지):
    재무 수치는 결산일이 아니라 **공시 접수일(rcept_dt) 다음 거래일부터** 붙입니다.
    예) 2025년 사업보고서가 2026-03-20 에 접수됐다면 2026-03-21 이후 거래일부터 반영.

계산 방법:
    PER = 시가총액 / 지배주주 순이익(최근 4개 분기 합, TTM)
    PBR = 시가총액 / 지배주주 자본(가장 최근 공시된 재무상태표)
    - 분기·반기 보고서의 TTM = 올해 누적 + 직전 사업연도 전체 - 전년 동기 누적
    - 연결재무제표(CFS)를 우선 쓰고, 없으면 별도재무제표(OFS)를 씁니다.
    - 순이익이 0 이하면 PER, 자본이 0 이하면 PBR 은 비워 둡니다.

결과:
    data/raw/dart/financials_pit.csv   보고서별 재무 수치 + 접수일
    data/processed/valuation_daily.csv 종목·일자별 PER·PBR
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from data_paths import PROCESSED_DIR
from dart_common import (
    DART_DIR,
    DEFAULT_MAX_CALLS_PER_DAY,
    KRX_DIR,
    DartClient,
    DartLimitReached,
    short_code,
    to_number,
)

INDUSTRY_FILE = DART_DIR / "industry_map.csv"
FIN_FILE = DART_DIR / "financials_pit.csv"
OUT_FILE = PROCESSED_DIR / "valuation_daily.csv"

# 보고서 코드 → 사업연도 말에서 몇 달 전에 끝나는 기간인지
REPORTS: dict[str, int] = {"11013": 9, "11012": 6, "11014": 3, "11011": 0}  # 1분기, 반기, 3분기, 사업
ANNUAL = "11011"
UNIT_SUSPECT_RATIO = 200  # 자기자본이 시가총액의 이 배수를 넘고(PBR 0.005 미만)
UNIT_JUMP_RATIO = 20      # 바로 앞 보고서의 자기자본보다도 이 배수 넘게 크면 단위 오류로 봅니다

EQUITY_OWNERS_ID = "ifrs-full_EquityAttributableToOwnersOfParent"
EQUITY_TOTAL_ID = "ifrs-full_Equity"
NI_OWNERS_ID = "ifrs-full_ProfitLossAttributableToOwnersOfParent"
NI_TOTAL_ID = "ifrs-full_ProfitLoss"
OWNERS_NAME = re.compile(r"지배(기업|회사|주주)")


def month_end(year: int, month: int) -> date:
    """해당 연·월의 마지막 날."""
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return nxt - timedelta(days=1)


def period_end(bsns_year: int, reprt_code: str, acc_mt: int) -> date:
    """보고서가 다루는 기간의 마지막 날.

    DART의 사업연도(bsns_year)는 회계기간이 시작하는 해 기준이라고 가정합니다
    (3월 결산법인의 2025 사업연도 = 2025.04 ~ 2026.03).
    """
    fy_end_year = bsns_year if acc_mt == 12 else bsns_year + 1
    total = fy_end_year * 12 + (acc_mt - 1) - REPORTS[reprt_code]
    return month_end(total // 12, total % 12 + 1)


def needed_reports(acc_mt: int, start: date, end: date) -> list[tuple[int, str]]:
    """start~end 기간의 PER·PBR 계산에 필요한 (사업연도, 보고서코드) 목록.

    - 기간 시작 시점에 '가장 최근 공시'일 수 있는 보고서: 기간 말이 start 6개월 전 이후인 것
    - 기간 말이 end 30일 전보다 뒤인 보고서는 end 까지 공시될 수 없으므로 제외
    - 분기·반기 보고서의 TTM 계산용으로 직전 사업연도 사업보고서를 추가
    """
    lo, hi = start - timedelta(days=184), end - timedelta(days=30)
    wanted: set[tuple[int, str]] = set()
    for year in range(start.year - 2, end.year + 1):
        for code in REPORTS:
            if lo <= period_end(year, code, acc_mt) <= hi:
                wanted.add((year, code))
                if code != ANNUAL:
                    wanted.add((year - 1, ANNUAL))
    return sorted(wanted)


def _num(value: object) -> float | None:
    """API가 준 금액 문자열을 숫자로. 빈 값은 None."""
    text = str(value or "").replace(",", "").strip()
    if text in ("", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _pick(rows: list[dict], sj_divs: tuple[str, ...], owners_id: str, total_id: str, consolidated: bool) -> dict | None:
    """재무제표 행 중에서 지배주주 몫 계정을 고릅니다. 없으면 전체(총계) 계정을 씁니다.

    별도재무제표이거나 비지배지분이 없는 회사는 지배주주 몫 계정이 따로 없어서 총계와 같습니다.
    """
    for sj in sj_divs:
        part = [r for r in rows if r.get("sj_div") == sj]
        if consolidated:
            for r in part:
                if r.get("account_id") == owners_id:
                    return r
            for r in part:  # 표준 계정ID를 안 쓴 회사: 계정 이름으로 찾기
                name = str(r.get("account_nm", "")).replace(" ", "")
                if OWNERS_NAME.search(name) and "비지배" not in name and "포괄" not in name:
                    if total_id == NI_TOTAL_ID and not re.search(r"순이익|순손익|순손실|당기", name):
                        continue
                    return r
        for r in part:
            if r.get("account_id") == total_id:
                return r
    return None


def extract_report(body: dict, bsns_year: int, reprt_code: str, fs_div: str) -> dict | None:
    """fnlttSinglAcntAll 응답 하나에서 지배주주 자본·순이익과 접수일을 뽑습니다."""
    rows = body.get("list") or []
    if not rows:
        return None
    consolidated = fs_div == "CFS"
    eq = _pick(rows, ("BS",), EQUITY_OWNERS_ID, EQUITY_TOTAL_ID, consolidated)
    ni = _pick(rows, ("IS", "CIS"), NI_OWNERS_ID, NI_TOTAL_ID, consolidated)
    rcept_no = str(rows[0].get("rcept_no", ""))
    out: dict = {
        "bsns_year": bsns_year,
        "reprt_code": reprt_code,
        "fs_div": fs_div,
        "rcept_no": rcept_no,
        "rcept_dt": rcept_no[:8],  # 접수번호 앞 8자리 = 접수일
        "equity_owners": _num(eq.get("thstrm_amount")) if eq else None,
        # 보고 통화. 외화(USD 등)로 공시하는 회사는 원화 시가총액과 바로 나눌 수 없습니다.
        "currency": str((eq or ni or rows[0]).get("currency") or "").strip().upper(),
        "ni_cum": None,
        "ni_cum_prev": None,
    }
    if ni:
        if reprt_code == ANNUAL:
            out["ni_cum"] = _num(ni.get("thstrm_amount"))
        else:
            out["ni_cum"] = _num(ni.get("thstrm_add_amount"))
            out["ni_cum_prev"] = _num(ni.get("frmtrm_add_amount"))
            if reprt_code == "11013":  # 1분기는 3개월 값 = 누적 값
                if out["ni_cum"] is None:
                    out["ni_cum"] = _num(ni.get("thstrm_amount"))
                if out["ni_cum_prev"] is None:
                    out["ni_cum_prev"] = _num(ni.get("frmtrm_q_amount")) or _num(ni.get("frmtrm_amount"))
    return out


def fetch_financials(client: DartClient, start: date, end: date, workers: int = 8) -> tuple[pd.DataFrame, bool]:
    """종목별로 필요한 보고서의 재무제표를 받아 표로 만듭니다. (표, 끝까지 받았는지)"""
    if not INDUSTRY_FILE.exists():
        raise SystemExit("data/raw/dart/industry_map.csv 가 없습니다. dart_industry.py 를 먼저 실행하세요.")
    universe = pd.read_csv(INDUSTRY_FILE, dtype=str)
    # 대상: 현재 유가증권(Y)·코스닥(K) 상장사 + 수집 기간에 KRX에서 실제 거래된 종목.
    # 뒤쪽 조건이 없으면 기간 이후 상장폐지된 회사(corp_cls 가 E 로 바뀜)가 빠져 생존 편향이 생깁니다.
    traded = set(load_market_cap(start, end)["stock_code"]) if any(KRX_DIR.glob("*_stk_*.csv")) else set()
    keep = universe["corp_cls"].isin(["Y", "K"]) | universe["stock_code"].isin(traded)
    # 현재 상장사를 먼저, 그 밖의 종목을 뒤에 둡니다 (순서를 유지해 이어받기가 쉽도록).
    universe = pd.concat([universe[universe["corp_cls"].isin(["Y", "K"])], universe[keep & ~universe["corp_cls"].isin(["Y", "K"])]]).reset_index(drop=True)
    today = date.today()

    def fetch_company(rec) -> list[dict]:
        """회사 하나에 필요한 보고서를 모두 받아 행 목록으로 돌려줍니다."""
        acc_mt = int(rec.acc_mt) if str(rec.acc_mt).isdigit() else 12
        rows: list[dict] = []
        for year, code in needed_reports(acc_mt, start, end):
            p_end = period_end(year, code, acc_mt)
            settled = p_end + timedelta(days=150) < today  # 충분히 지난 보고서만 '없음'을 캐시
            for fs_div in ("CFS", "OFS"):
                body = client.get_json(
                    "fnlttSinglAcntAll.json",
                    {"corp_code": rec.corp_code, "bsns_year": str(year), "reprt_code": code, "fs_div": fs_div},
                    cache_empty=settled,
                )
                row = extract_report(body, year, code, fs_div)
                if row:
                    row.update(stock_code=rec.stock_code, corp_code=rec.corp_code, period_end=p_end.strftime("%Y%m%d"))
                    rows.append(row)
                    break
        return rows

    # OpenDART 는 재무제표 한 건에 6초쯤 걸려서, 회사 여러 곳을 동시에 받습니다 (결과 순서는 회사 순서 그대로).
    records: list[dict] = []
    complete = True
    recs = list(universe.itertuples(index=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_company, rec) for rec in recs]
        for i, fut in enumerate(futures, 1):
            try:
                records.extend(fut.result())
            except DartLimitReached as exc:
                if complete:
                    print(f"중단: {exc}\n내일 같은 명령을 다시 실행하면 이어서 받습니다.")
                complete = False
                for f in futures[i:]:
                    f.cancel()
                break
            if i % 100 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)} 종목 처리 (오늘 호출 {client.calls_today:,}건)", flush=True)
    return pd.DataFrame(records), complete


def add_ttm(fin: pd.DataFrame) -> pd.DataFrame:
    """보고서별로 최근 4개 분기 합계 순이익(ni_ttm)을 계산해 붙입니다."""
    fin = fin.copy()
    fin["bsns_year"] = fin["bsns_year"].astype(int)
    for col in ("equity_owners", "ni_cum", "ni_cum_prev"):
        fin[col] = pd.to_numeric(fin[col], errors="coerce")
    annual = fin[fin["reprt_code"] == ANNUAL][["stock_code", "bsns_year", "ni_cum", "rcept_dt"]].rename(
        columns={"bsns_year": "prev_year", "ni_cum": "ni_prev_annual", "rcept_dt": "prev_annual_rcept_dt"}
    )
    fin["prev_year"] = fin["bsns_year"] - 1
    fin = fin.merge(annual, on=["stock_code", "prev_year"], how="left")
    # 직전 사업보고서가 이 보고서보다 늦게 접수됐다면(비정상) 쓰지 않습니다.
    late = fin["prev_annual_rcept_dt"].fillna("99999999") > fin["rcept_dt"]
    fin.loc[late, "ni_prev_annual"] = float("nan")
    is_annual = fin["reprt_code"] == ANNUAL
    fin["ni_ttm"] = fin["ni_cum"].where(is_annual, fin["ni_cum"] + fin["ni_prev_annual"] - fin["ni_cum_prev"])
    return fin.drop(columns=["prev_year", "prev_annual_rcept_dt"])


def mark_unit_suspect(fin: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """단위를 잘못 적은 것으로 보이는 공시에 표시(unit_suspect)를 붙이고, 그 공시로 계산한 ni_ttm 을 비웁니다.

    규칙: 자기자본이 '접수 다음 거래일의 시가총액'(없으면 접수일까지의 가장 최근 값)의 UNIT_SUSPECT_RATIO 배를 넘고,
    바로 앞서 접수된 보고서의 자기자본보다 UNIT_JUMP_RATIO 배 넘게 크면 단위 오류로 봅니다.
    (원 단위로 적어야 할 값을 천 원·백만 원 단위 자리에 적으면 수치가 1,000배 이상 커집니다.)
    그 공시가 효력을 갖는 날의 시가총액만 쓰므로 미래 정보를 쓰지 않습니다. 원래 값(equity_owners, ni_cum)은 그대로 둡니다.
    """
    fin = fin.copy()
    fin["_row"] = range(len(fin))
    fin["_avail"] = pd.to_datetime(fin["rcept_dt"], format="%Y%m%d", errors="coerce")
    ok = fin.dropna(subset=["_avail"]).sort_values("_avail")
    caps = px.sort_values("date")[["date", "stock_code", "mktcap"]]
    left = ok[["_row", "stock_code", "_avail"]]
    after = pd.merge_asof(left, caps, left_on="_avail", right_on="date", by="stock_code", direction="forward", allow_exact_matches=False)
    # 거래정지 등으로 접수 뒤 시가총액이 없으면, 접수일까지의 가장 최근 시가총액과 비교합니다.
    before = pd.merge_asof(left, caps, left_on="_avail", right_on="date", by="stock_code", direction="backward")
    cap = after.set_index("_row")["mktcap"].fillna(before.set_index("_row")["mktcap"]).reindex(fin["_row"]).to_numpy()
    krw = fin["currency"].fillna("").isin(["", "KRW"]).to_numpy()
    # 주가가 폭락한 종목(정리매매 등)은 자기자본이 그대로여도 시가총액보다 훨씬 커집니다. 이것을 단위 오류와 구분하려고,
    # 바로 앞서 접수된 보고서보다 자기자본이 UNIT_JUMP_RATIO 배 넘게 커진 경우만 표시합니다. (앞선 보고서가 없으면 시가총액 조건만 봅니다.)
    order = fin.sort_values(["stock_code", "rcept_dt", "period_end"])
    prev = order.groupby("stock_code")["equity_owners"].shift(1).reindex(fin.index).to_numpy()
    equity = fin["equity_owners"].to_numpy()
    with np.errstate(invalid="ignore"):
        jumped = np.isnan(prev) | (prev <= 0) | (equity > UNIT_JUMP_RATIO * prev)
        fin["unit_suspect"] = krw & (equity > UNIT_SUSPECT_RATIO * cap) & jumped
    # 표시된 사업보고서를 '전년도 연간 이익'으로 쓴 다음 해 분기·반기의 ni_ttm 도 믿을 수 없습니다.
    bad_annual = {(r.stock_code, int(r.bsns_year) + 1) for r in fin[fin["unit_suspect"] & (fin["reprt_code"] == ANNUAL)].itertuples()}
    depends = [(c, int(y)) in bad_annual and r != ANNUAL for c, y, r in zip(fin["stock_code"], fin["bsns_year"], fin["reprt_code"])]
    fin.loc[fin["unit_suspect"] | pd.Series(depends, index=fin.index), "ni_ttm"] = float("nan")
    return fin.drop(columns=["_row", "_avail"])


def load_market_cap(start: date, end: date) -> pd.DataFrame:
    """KRX 일별매매정보 CSV(kospi_stk, kosdaq_stk)에서 일자·종목·시가총액을 읽습니다."""
    frames = []
    for name in ("kospi_stk", "kosdaq_stk"):
        for path in sorted(KRX_DIR.glob(f"{name}_*.csv")):
            df = pd.read_csv(path, dtype=str, usecols=["BAS_DD", "ISU_CD", "ISU_NM", "MKTCAP"])
            frames.append(df)
    if not frames:
        raise SystemExit("data/raw/krx 에 kospi_stk/kosdaq_stk CSV 가 없습니다. krx_collect.py 를 먼저 실행하세요.")
    px = pd.concat(frames, ignore_index=True)
    px["stock_code"] = short_code(px["ISU_CD"])
    px["mktcap"] = to_number(px["MKTCAP"])
    px["date"] = pd.to_datetime(px["BAS_DD"].str.strip(), format="%Y%m%d")
    px = px[(px["date"] >= pd.Timestamp(start)) & (px["date"] <= pd.Timestamp(end))]
    px = px.drop_duplicates(["date", "stock_code"])
    return px[["date", "stock_code", "ISU_NM", "mktcap"]]


def build_valuation(px: pd.DataFrame, fin: pd.DataFrame) -> pd.DataFrame:
    """일별 시가총액에 '그 날 이전에 접수된 가장 최근 보고서'의 재무 수치를 붙여 PER·PBR 을 계산합니다."""
    fin = fin.copy()
    fin["avail_from"] = pd.to_datetime(fin["rcept_dt"], format="%Y%m%d", errors="coerce")
    fin = fin.dropna(subset=["avail_from"])
    # 같은 날 접수된 보고서가 둘이면 더 최근 기간의 것을 뒤에 두어 그것이 선택되게 합니다.
    fin = fin.sort_values(["avail_from", "period_end"])
    px = px.sort_values("date")
    out = pd.merge_asof(
        px,
        fin[["stock_code", "corp_code", "avail_from", "rcept_dt", "bsns_year", "reprt_code", "fs_div",
             "period_end", "currency", "equity_owners", "ni_ttm", "unit_suspect"]],
        left_on="date",
        right_on="avail_from",
        by="stock_code",
        allow_exact_matches=False,  # 접수 당일은 제외 (장 마감 후 공시가 많음) → 다음 거래일부터 반영
    )
    # 원화가 아닌 통화로 공시한 재무 수치는 환산 없이 나누면 값이 수천 배로 틀어지므로 비워 둡니다.
    krw = out["currency"].fillna("").isin(["", "KRW"])
    # 단위 오류로 표시된 공시가 가장 최근 보고서인 기간에는 재무 수치와 PER·PBR 을 비웁니다.
    suspect = out["unit_suspect"].fillna(False).astype(bool)
    out.loc[suspect, ["equity_owners", "ni_ttm"]] = float("nan")
    out["PER"] = (out["mktcap"] / out["ni_ttm"]).where((out["ni_ttm"] > 0) & krw)
    out["PBR"] = (out["mktcap"] / out["equity_owners"]).where((out["equity_owners"] > 0) & krw)
    out["BAS_DD"] = out["date"].dt.strftime("%Y%m%d")
    cols = ["BAS_DD", "stock_code", "ISU_NM", "corp_code", "mktcap", "rcept_dt", "bsns_year", "reprt_code",
            "fs_div", "period_end", "currency", "ni_ttm", "equity_owners", "PER", "PBR"]
    return out[cols].sort_values(["stock_code", "BAS_DD"]).reset_index(drop=True)


def main() -> int:
    """재무제표를 받고(캐시 사용) 일별 PER·PBR CSV를 만듭니다."""
    parser = argparse.ArgumentParser(description="공시 접수일 기준 PER·PBR 계산")
    parser.add_argument("--start", required=True, help="시작일 YYYYMMDD")
    parser.add_argument("--end", required=True, help="종료일 YYYYMMDD")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS_PER_DAY, help="오늘 호출 상한")
    parser.add_argument("--workers", type=int, default=8, help="동시에 받는 회사 수 (기본 8)")
    args = parser.parse_args()
    start = datetime.strptime(args.start, "%Y%m%d").date()
    end = datetime.strptime(args.end, "%Y%m%d").date()

    client = DartClient(args.max_calls)
    fin, complete = fetch_financials(client, start, end, args.workers)
    if fin.empty:
        print("받은 재무 데이터가 없습니다.")
        return 1
    fin = add_ttm(fin)
    FIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not complete:
        # 중간에 멈춘 결과는 일부 회사만 들어 있으므로, 완성된 기존 파일을 덮어쓰지 않고 따로 저장합니다.
        partial = FIN_FILE.with_name("financials_pit_partial.csv")
        fin.to_csv(partial, index=False, encoding="utf-8-sig")
        print(f"저장(일부): {partial} ({len(fin):,}건)")
        print("재무 수집이 끝나지 않아 기존 파일은 그대로 두고 PER·PBR 계산은 건너뜁니다.")
        return 2
    px = load_market_cap(start, end)
    fin = mark_unit_suspect(fin, px)
    fin.to_csv(FIN_FILE, index=False, encoding="utf-8-sig")
    print(f"저장: {FIN_FILE} ({len(fin):,}건, 단위 오류로 표시한 공시 {int(fin['unit_suspect'].sum())}건)")

    val = build_valuation(px, fin)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    val.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(
        f"저장: {OUT_FILE} ({len(val):,}행, PER 있음 {val['PER'].notna().mean():.0%}, PBR 있음 {val['PBR'].notna().mean():.0%})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
