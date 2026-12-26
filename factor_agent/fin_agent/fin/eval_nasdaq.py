"""NASDAQ 시장 어댑터: SEC EDGAR XBRL (companyfacts.zip) + yfinance + nasdaq_full_3y_v11 → MarketSnapshot.

원칙:
- 시점 기준: 미국 장 전 09:00 ET (SEC `filed < session_date` = 접수일 다음 미국 거래일부터 반영, Zero Lookahead).
- 동일 공시(`accn`) 내 당기 3개월(또는 10-K Q4 유도치)과 전년 동기 값을 짝지어(matched-pair) 재작성·회계기준 혼입을 차단한다.
- 쏠림 제외: 시점정합 추정 시총 상위 7사(Top-7 / Mag 7)를 제외한 집계 값을 별도로 제공한다.
- 1회 추출 시 `outputs/fin_v1/nasdaq_cache/nasdaq_sec_quarterly.parquet` 캐시를 생성해 이후 날짜 조회를 즉시 수행한다.
"""
from __future__ import annotations

import argparse
import bisect
import functools
import json
import os
import math
import zipfile
from datetime import date, timedelta
from pathlib import Path
from fin._paths import US_DATA_DIR, OUTPUTS_DIR
from typing import Any

import duckdb
import pandas as pd

from fin.eval_schema import AxisName, KeyCompany, MarketSnapshot

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = US_DATA_DIR
UNIVERSE_PATH = DATA_ROOT / "universe" / "us_tickers.json"
COMPANYFACTS_ZIP = DATA_ROOT / "sec_edgar" / "data" / "bulk" / "companyfacts.zip"
YF_IXIC_PATH = DATA_ROOT / "yfinance" / "data" / "market" / "_IXIC.json"
YF_STOCKS_DIR = DATA_ROOT / "yfinance" / "data" / "stocks"
# 기대치 축의 재료(기사 AI 점수). 3년치 표(nasdaq_full_3y_v12)를 쓰려면 환경변수 FIN_NASDAQ_UNSTRUCT / FIN_NASDAQ_HEAD 로 파일을 지정
NASDAQ_UNSTRUCT_PATH = Path(os.environ.get("FIN_NASDAQ_UNSTRUCT") or OUTPUTS_DIR / "nasdaq_full_3y_v11" / "daily_nasdaq_unstructured.json")
NASDAQ_HEAD_PATH = Path(os.environ.get("FIN_NASDAQ_HEAD") or OUTPUTS_DIR / "nasdaq_full_3y_v11" / "daily_nasdaq_head_2026.json")
CACHE_DIR = OUTPUTS_DIR / "fin_v1" / "nasdaq_cache"
SEC_PARQUET = CACHE_DIR / "nasdaq_sec_quarterly.parquet"
PRICE_PARQUET = CACHE_DIR / "nasdaq_prices_monthly.parquet"

REV_TAGS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
)
OP_TAGS = ("OperatingIncomeLoss",)
NI_TAGS = (
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
)
OCF_TAGS = ("NetCashProvidedByUsedInOperatingActivities",)
CAPEX_TAGS = ("PaymentsToAcquirePropertyPlantAndEquipment",)
ASSETS_TAGS = ("Assets",)
LIAB_TAGS = ("Liabilities",)
EQUITY_TAGS = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
FIN_MARKER_TAGS = (
    "InterestAndDividendIncomeOperating",
    "InterestIncomeExpenseNet",
    "NoninterestIncome",
    "PremiumsEarnedNet",
)
COGS_TAGS = ("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold")

MIN_FILED = "2023-01-01"
MAX_ABS_Q_USD = 5e12  # 분기 5조 달러 초과는 XBRL 단위 오기로 간주
N_TOP = 7


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _extract_flow_pairs_multi(gaap: dict[str, Any], tags: tuple[str, ...], unit: str = "USD") -> dict[str, dict[str, Any]]:
    """우선순위 태그 목록을 순회하며 공시(accn)별로 비어 있는 항목을 채워 병합한다."""
    merged: dict[str, dict[str, Any]] = {}
    for t in tags:
        node = gaap.get(t)
        if not node:
            continue
        items = node.get("units", {}).get(unit)
        if not items:
            continue
        part = _extract_flow_pairs(items)
        for accn, rec in part.items():
            if accn not in merged or (merged[accn].get("py") is None and rec.get("py") is not None):
                merged[accn] = rec
    return merged


def _extract_instant_multi(gaap: dict[str, Any], tags: tuple[str, ...], unit: str = "USD") -> dict[str, float]:
    merged: dict[str, float] = {}
    for t in tags:
        node = gaap.get(t)
        if not node:
            continue
        items = node.get("units", {}).get(unit)
        if not items:
            continue
        for accn, val in _extract_instant_by_accn(items).items():
            merged.setdefault(accn, val)
    return merged


def _extract_flow_pairs(
    items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """공시 번호(accn)별 당기·전년동기 3개월(또는 10-K 연간) 짝을 추출한다."""
    by_accn: dict[str, list[dict[str, Any]]] = {}
    for x in items:
        form = x.get("form")
        filed = x.get("filed", "")
        if form not in ("10-Q", "10-K") or filed < MIN_FILED:
            continue
        st, en, val = x.get("start"), x.get("end"), x.get("val")
        if not st or not en or val is None:
            continue
        try:
            fv = float(val)
            d = _days(st, en)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv) or abs(fv) > MAX_ABS_Q_USD:
            continue
        by_accn.setdefault(x["accn"], []).append(
            {"start": st, "end": en, "days": d, "val": fv, "filed": filed, "form": form, "fy": x.get("fy"), "fp": x.get("fp")}
        )

    out: dict[str, dict[str, Any]] = {}
    for accn, rows in by_accn.items():
        form = rows[0]["form"]
        filed = min(r["filed"] for r in rows)
        if form == "10-Q":
            q_rows = [r for r in rows if 75 <= r["days"] <= 105]
            if not q_rows:
                continue
            cur = max(q_rows, key=lambda r: r["end"])
            cur_end = date.fromisoformat(cur["end"])
            py_cands = [
                r for r in q_rows
                if 340 <= (cur_end - date.fromisoformat(r["end"])).days <= 390
            ]
            py = min(py_cands, key=lambda r: abs((cur_end - date.fromisoformat(r["end"])).days - 365)) if py_cands else None
            ytd9 = [r for r in rows if 250 <= r["days"] <= 290 and r["end"] == cur["end"]]
            out[accn] = {
                "filed": filed,
                "form": form,
                "end": cur["end"],
                "period_kind": "3M",
                "cur": cur["val"],
                "py": py["val"] if py else None,
                "ytd9_cur": ytd9[0]["val"] if ytd9 else None,
            }
        else:  # 10-K
            fy_rows = [r for r in rows if 340 <= r["days"] <= 385]
            if not fy_rows:
                continue
            cur = max(fy_rows, key=lambda r: r["end"])
            cur_end = date.fromisoformat(cur["end"])
            py_cands = [
                r for r in fy_rows
                if 340 <= (cur_end - date.fromisoformat(r["end"])).days <= 390
            ]
            py = min(py_cands, key=lambda r: abs((cur_end - date.fromisoformat(r["end"])).days - 365)) if py_cands else None
            out[accn] = {
                "filed": filed,
                "form": form,
                "end": cur["end"],
                "period_kind": "FY",
                "cur": cur["val"],
                "py": py["val"] if py else None,
                "ytd9_cur": None,
            }
    return out


def _extract_instant_by_accn(items: list[dict[str, Any]]) -> dict[str, float]:
    by_accn: dict[str, tuple[str, float]] = {}
    for x in items:
        if x.get("form") not in ("10-Q", "10-K") or x.get("filed", "") < MIN_FILED:
            continue
        en, val = x.get("end"), x.get("val")
        if not en or val is None:
            continue
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv) or abs(fv) > MAX_ABS_Q_USD * 20:
            continue
        accn = x["accn"]
        prev = by_accn.get(accn)
        if prev is None or en >= prev[0]:
            by_accn[accn] = (en, fv)
    return {k: v[1] for k, v in by_accn.items()}


def _load_nasdaq_universe(universe_path: Path = UNIVERSE_PATH) -> dict[int, tuple[str, str]]:
    """Nasdaq 상장 CIK -> (대표 티커, 회사명) 매핑."""
    raw = json.loads(universe_path.read_text(encoding="utf-8"))["tickers"]
    by_cik: dict[int, tuple[str, str]] = {}
    for r in raw:
        if r.get("exchange") != "Nasdaq":
            continue
        cik = int(r["cik"])
        tk = str(r["ticker"]).strip()
        nm = str(r["name"]).strip()
        prev = by_cik.get(cik)
        # 우선주/워런트(예: AAPLW, GOOG)보다 짧은 기본 티커 우선 (GOOGL 포함)
        if prev is None or len(tk) < len(prev[0]):
            by_cik[cik] = (tk, nm)
    return by_cik


def extract_nasdaq_sec_cache(
    *,
    universe_path: Path = UNIVERSE_PATH,
    companyfacts_zip: Path = COMPANYFACTS_ZIP,
    yf_stocks_dir: Path = YF_STOCKS_DIR,
    out_sec_parquet: Path = SEC_PARQUET,
    out_price_parquet: Path = PRICE_PARQUET,
) -> dict[str, int]:
    """companyfacts.zip과 yfinance에서 NASDAQ 시점정합 Parquet 캐시를 1회 생성한다."""
    out_sec_parquet.parent.mkdir(parents=True, exist_ok=True)
    by_cik = _load_nasdaq_universe(universe_path)

    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(companyfacts_zip) as zf:
        znames = set(zf.namelist())
        for cik, (ticker, name) in by_cik.items():
            fname = f"CIK{cik:010d}.json"
            if fname not in znames:
                continue
            try:
                doc = json.loads(zf.read(fname))
            except (KeyError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            facts = doc.get("facts", {})
            gaap = facts.get("us-gaap", {})
            dei = facts.get("dei", {})

            is_fin = any(t in gaap for t in FIN_MARKER_TAGS) and not any(t in gaap for t in COGS_TAGS)

            rev_map = _extract_flow_pairs_multi(gaap, REV_TAGS)
            op_map = _extract_flow_pairs_multi(gaap, OP_TAGS)
            ni_map = _extract_flow_pairs_multi(gaap, NI_TAGS)
            ocf_map = _extract_flow_pairs_multi(gaap, OCF_TAGS)
            capex_map = _extract_flow_pairs_multi(gaap, CAPEX_TAGS)

            assets_map = _extract_instant_multi(gaap, ASSETS_TAGS)
            liab_map = _extract_instant_multi(gaap, LIAB_TAGS)
            eq_map = _extract_instant_multi(gaap, EQUITY_TAGS)
            sh_map = _extract_instant_multi(dei, ("EntityCommonStockSharesOutstanding",), unit="shares")
            for accn, val in _extract_instant_multi(gaap, ("CommonStockSharesOutstanding",), unit="shares").items():
                sh_map.setdefault(accn, val)
            pf_map = _extract_instant_multi(dei, ("EntityPublicFloat",), unit="USD")

            # 동일 CIK의 10-Q 9M 누적값으로 10-K 단독 4분기 분해 지원
            ytd9_by_end: dict[str, dict[str, float]] = {}
            for accn in set(rev_map) | set(op_map) | set(ni_map):
                base = rev_map.get(accn) or op_map.get(accn) or ni_map.get(accn)
                if base and base["form"] == "10-Q":
                    rec9 = {}
                    for nm_k, mp in (("rev", rev_map), ("op", op_map), ("ni", ni_map)):
                        if accn in mp and mp[accn].get("ytd9_cur") is not None:
                            rec9[nm_k] = mp[accn]["ytd9_cur"]
                    if rec9:
                        ytd9_by_end[base["end"]] = rec9

            all_accns = sorted(set(rev_map) | set(op_map) | set(ni_map))
            for accn in all_accns:
                base = op_map.get(accn) or ni_map.get(accn) or rev_map.get(accn)
                if not base:
                    continue
                form = base["form"]
                filed = base["filed"]
                end_dt = base["end"]
                # 10-K는 연간 합산(FY)이므로 분기 단위 합산 시 /4 또는 Q4 분해값으로 통일
                # 단, 같은 공시 내 전년 대비(cur / py) 비율과 합계는 FY끼리 4로 나눈 분기 환산으로 일관 처리
                scale = 0.25 if form == "10-K" else 1.0

                def _get(mp: dict[str, dict[str, Any]], key: str, _accn: str = accn, _scale: float = scale) -> float | None:
                    rec = mp.get(_accn)
                    if not rec or rec.get(key) is None:
                        return None
                    return float(rec[key]) * _scale

                rows.append(
                    {
                        "cik": cik,
                        "ticker": ticker,
                        "name": name,
                        "accn": accn,
                        "form": form,
                        "filed": filed,
                        "period_end": end_dt,
                        "period_kind": "FY_qavg" if form == "10-K" else "3M",
                        "financial": bool(is_fin),
                        "rev": _get(rev_map, "cur"),
                        "rev_py": _get(rev_map, "py"),
                        "op": _get(op_map, "cur"),
                        "op_py": _get(op_map, "py"),
                        "ni": _get(ni_map, "cur"),
                        "ni_py": _get(ni_map, "py"),
                        "ocf": _get(ocf_map, "cur"),
                        "capex": _get(capex_map, "cur"),
                        "assets": assets_map.get(accn),
                        "liab": liab_map.get(accn),
                        "equity": eq_map.get(accn),
                        "shares": sh_map.get(accn),
                        "public_float": pf_map.get(accn),
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["filed", "cik", "period_end"]).reset_index(drop=True)
    con = duckdb.connect()
    con.register("sec_tbl", df)
    con.execute(f"COPY sec_tbl TO '{out_sec_parquet.as_posix()}' (FORMAT PARQUET)")

    # yfinance에서 Nasdaq 종목의 월말/최신 종가 요약 캐시 생성 (시총 추정용)
    price_rows: list[dict[str, Any]] = []
    tickers_in_sec = sorted(set(df["ticker"])) if not df.empty else []
    for tk in tickers_in_sec:
        fp = yf_stocks_dir / f"{tk}.json"
        if not fp.exists():
            continue
        try:
            sdoc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        prows = sdoc.get("rows", [])
        # 2023년 이후 월별 마지막 거래일 종가만 보관해 캐시를 경량화
        by_ym: dict[str, tuple[str, float]] = {}
        for pr in prows:
            d = pr.get("date", "")
            cl = pr.get("close")
            if d >= "2023-01-01" and cl is not None and cl > 0:
                by_ym[d[:7]] = (d, float(cl))
        for d, cl in by_ym.values():
            price_rows.append({"ticker": tk, "date": d, "close": cl})

    pdf = pd.DataFrame(price_rows)
    if not pdf.empty:
        pdf = pdf.sort_values(["ticker", "date"]).reset_index(drop=True)
    con.register("price_tbl", pdf)
    con.execute(f"COPY price_tbl TO '{out_price_parquet.as_posix()}' (FORMAT PARQUET)")
    con.close()
    return {"sec_rows": len(df), "sec_ciks": int(df["cik"].nunique()) if not df.empty else 0, "price_rows": len(pdf)}


@functools.lru_cache(maxsize=2)
def _load_nasdaq_store(
    sec_parquet: str = str(SEC_PARQUET),
    price_parquet: str = str(PRICE_PARQUET),
    ixic_path: str = str(YF_IXIC_PATH),
    unstruct_path: str = str(NASDAQ_UNSTRUCT_PATH),
    head_path: str = str(NASDAQ_HEAD_PATH),
) -> dict[str, Any]:
    sp = Path(sec_parquet)
    pp = Path(price_parquet)
    if not sp.exists() or not pp.exists():
        extract_nasdaq_sec_cache(out_sec_parquet=sp, out_price_parquet=pp)

    con = duckdb.connect()
    sec_df = con.execute(f"SELECT * FROM read_parquet('{sp.as_posix()}')").df()
    price_df = con.execute(f"SELECT * FROM read_parquet('{pp.as_posix()}')").df()
    con.close()

    # 티커별 (dates, closes) 정렬 인덱스
    price_idx: dict[str, tuple[list[str], list[float]]] = {}
    if not price_df.empty:
        for tk, grp in price_df.groupby("ticker", sort=False):
            price_idx[str(tk)] = (grp["date"].tolist(), grp["close"].tolist())

    ixic_raw = json.loads(Path(ixic_path).read_text(encoding="utf-8"))["rows"]
    ixic_days = [r["date"] for r in ixic_raw if r.get("close") is not None]
    ixic_close = {r["date"]: float(r["close"]) for r in ixic_raw if r.get("close") is not None}

    unstruct_by_d: dict[str, dict[str, Any]] = {}
    if Path(unstruct_path).exists():
        for r in json.loads(Path(unstruct_path).read_text(encoding="utf-8")).get("rows", []):
            unstruct_by_d[r["date"]] = r

    head_by_d: dict[str, dict[str, Any]] = {}
    if Path(head_path).exists():
        for r in json.loads(Path(head_path).read_text(encoding="utf-8")).get("rows", []):
            head_by_d[r["date"]] = r

    return {
        "sec_df": sec_df,
        "price_idx": price_idx,
        "ixic_days": ixic_days,
        "ixic_close": ixic_close,
        "unstruct_by_d": unstruct_by_d,
        "head_by_d": head_by_d,
    }


def available_nasdaq_dates() -> list[str]:
    store = _load_nasdaq_store()
    return [d for d in store["ixic_days"] if d >= "2026-01-02"]


def _latest_price(price_idx: dict[str, tuple[list[str], list[float]]], ticker: str, asof: str) -> float | None:
    entry = price_idx.get(ticker)
    if not entry:
        return None
    dates, closes = entry
    pos = bisect.bisect_right(dates, asof) - 1
    return closes[pos] if pos >= 0 else None


def _dir_label(cur: float | None, prev: float | None) -> str:
    if cur is None or prev is None or not (math.isfinite(cur) and math.isfinite(prev)):
        return "값없음"
    if prev < 0:
        return "흑자전환" if cur > 0 else ("적자축소" if cur > prev else ("적자확대" if cur < prev else "같음"))
    if cur < 0:
        return "적자전환"
    return "증가" if cur > prev else ("감소" if cur < prev else "같음")


def _safe_yoy(cur: float | None, prev: float | None) -> float | None:
    if cur is None or prev is None or prev <= 0 or cur < 0:
        return None
    return cur / prev - 1.0


def build_nasdaq_snapshot(
    as_of: str,
    *,
    sec_parquet: Path = SEC_PARQUET,
    price_parquet: Path = PRICE_PARQUET,
) -> MarketSnapshot:
    """기준일(as_of: YYYY-MM-DD, 미국 장 전 09:00 ET)의 NASDAQ MarketSnapshot을 조립한다."""
    store = _load_nasdaq_store(str(sec_parquet), str(price_parquet))
    ixic_days: list[str] = store["ixic_days"]
    if as_of not in store["ixic_close"]:
        raise ValueError(
            f"NASDAQ 기준일 {as_of!r}은 미국 거래일이 아닙니다 (가능 범위: 2026-01-02 ~ {ixic_days[-1]})"
        )

    pos = bisect.bisect_left(ixic_days, as_of)
    if pos == 0:
        raise ValueError(f"기준일 {as_of} 이전 거래일이 없습니다")
    asof_date = ixic_days[pos - 1]

    # 시점정합 필터: filed < as_of (접수일 다음 거래일부터 반영, Zero Lookahead)
    sec_df: pd.DataFrame = store["sec_df"]
    as_of_dt = date.fromisoformat(as_of)
    window_180 = (as_of_dt - timedelta(days=180)).isoformat()
    window_90 = (as_of_dt - timedelta(days=90)).isoformat()

    vis = sec_df[sec_df["filed"] < as_of]
    if vis.empty:
        raise ValueError(f"{as_of} 이전에 접수된 SEC 재무 데이터가 없습니다")

    # 회사별 최신 시총 추정 재료(비결측 최신 shares, 10-K public_float)와 최신 재무 공시(최근 180일 활성 코호트)
    vis_sorted = vis.sort_values(["filed", "period_end"])
    latest_meta = vis_sorted.groupby("cik", as_index=False).last()
    sh_nonnull = vis_sorted[vis_sorted["shares"].notna() & (vis_sorted["shares"] > 0)].groupby("cik")["shares"].last()
    pf_nonnull = vis_sorted[vis_sorted["public_float"].notna() & (vis_sorted["public_float"] > 0)].groupby("cik")["public_float"].last()
    shares_by_cik = sh_nonnull.to_dict()
    pfloat_by_cik = pf_nonnull.to_dict()

    active = latest_meta[latest_meta["filed"] >= window_180].copy()
    price_idx = store["price_idx"]

    mcaps: list[float] = []
    for row in active.itertuples(index=False):
        sh = shares_by_cik.get(row.cik)
        cl = _latest_price(price_idx, row.ticker, asof_date)
        pf = pfloat_by_cik.get(row.cik)
        assets_v = None if pd.isna(row.assets) else float(row.assets)

        est_px = float(sh) * float(cl) if (sh is not None and cl is not None and sh > 0 and cl > 0) else None
        est_pf = float(pf) if (pf is not None and pf > 0) else None

        # XBRL 단위 오기(1,000배 스케일 오류: 자산 50억 달러 미만인데 public_float 500억 달러 초과) 제거
        if est_pf is not None and est_pf > 50e9 and (assets_v is None or assets_v < 5e9):
            est_pf = None
        if est_px is not None and est_px > 20e9 and (assets_v is None or assets_v < 5e8):
            est_px = None

        # ADR 보통주/ADS 비율 불일치 가드: shares×close가 유효한 public_float보다 5배 초과면 public_float 사용
        if est_px is not None and est_pf is not None:
            mcap = est_pf if est_px > 5.0 * est_pf else est_px
        elif est_px is not None:
            mcap = est_px
        elif est_pf is not None:
            mcap = est_pf
        else:
            mcap = 0.0
        mcaps.append(mcap)
    active["mcap_est"] = mcaps
    active = active[active["mcap_est"] > 0].sort_values("mcap_est", ascending=False).reset_index(drop=True)

    total_mcap = float(active["mcap_est"].sum())
    top_df = active.head(N_TOP)
    top_ciks = set(top_df["cik"].tolist())
    top_tickers = top_df["ticker"].tolist()
    ex_df = active[~active["cik"].isin(top_ciks)].copy()
    ex_mcap = float(ex_df["mcap_est"].sum())

    # 90일 이내 최신 공시 커버리지 (미국은 결산월이 혼재해 롤링 90일 기준)
    fresh_90_mcap = float(ex_df.loc[ex_df["filed"] >= window_90, "mcap_est"].sum())
    rolling_cov = round(fresh_90_mcap / ex_mcap, 4) if ex_mcap > 0 else 0.0
    n_firms_90d = int((ex_df["filed"] >= window_90).sum())

    def _sum_yoy(df_sub: pd.DataFrame, col: str, col_py: str) -> tuple[float | None, float, int]:
        m = df_sub[df_sub[col].notna() & df_sub[col_py].notna()]
        if m.empty:
            return None, 0.0, 0
        s_cur = float(m[col].sum())
        s_py = float(m[col_py].sum())
        cov = float(m["mcap_est"].sum())
        yoy = (s_cur / s_py - 1.0) if s_py > 0 else None
        return (round(yoy, 6) if yoy is not None else None), cov, len(m)

    op_yoy_all, _, _ = _sum_yoy(active, "op", "op_py")
    op_yoy_ex7, _, n_op_ex7 = _sum_yoy(ex_df, "op", "op_py")
    ni_yoy_ex7, _, _ = _sum_yoy(ex_df, "ni", "ni_py")

    nonfin_ex = ex_df[~ex_df["financial"]]
    rev_yoy_ex7, _, _ = _sum_yoy(nonfin_ex, "rev", "rev_py")

    # 영업이익률 변화 (비금융 ex-Top-7 matched-pair)
    m_mgn = nonfin_ex[
        nonfin_ex["rev"].notna() & nonfin_ex["rev_py"].notna()
        & nonfin_ex["op"].notna() & nonfin_ex["op_py"].notna()
        & (nonfin_ex["rev"] > 0) & (nonfin_ex["rev_py"] > 0)
    ]
    if not m_mgn.empty:
        opm_now = float(m_mgn["op"].sum()) / float(m_mgn["rev"].sum())
        opm_py = float(m_mgn["op_py"].sum()) / float(m_mgn["rev_py"].sum())
        margin_chg_pp = round((opm_now - opm_py) * 100.0, 2)
        opm_ex7 = round(opm_now, 6)
    else:
        margin_chg_pp = None
        opm_ex7 = None

    # 시총 가중 확산·갈림·적자 비율 (ex-Top-7)
    GOOD = {"증가", "흑자전환", "적자축소"}
    BAD = {"감소", "적자전환", "적자확대"}
    imp_w = op_w_tot = 0.0
    ni_up_w = split_up_dn_w = split_dn_up_w = ni_w_tot = 0.0
    loss_w = loss_w_tot = 0.0
    co_facts_list: list[dict[str, Any]] = []

    for r in active.itertuples(index=False):
        op_v = None if pd.isna(r.op) else float(r.op)
        op_py_v = None if pd.isna(r.op_py) else float(r.op_py)
        ni_v = None if pd.isna(r.ni) else float(r.ni)
        ni_py_v = None if pd.isna(r.ni_py) else float(r.ni_py)
        rev_v = None if pd.isna(r.rev) else float(r.rev)
        rev_py_v = None if pd.isna(r.rev_py) else float(r.rev_py)
        op_d = _dir_label(op_v, op_py_v)
        ni_d = _dir_label(ni_v, ni_py_v)
        split = None
        if op_d in GOOD and ni_d in BAD:
            split = "영업↑순이익↓"
        elif op_d in BAD and ni_d in GOOD:
            split = "영업↓순이익↑"

        w = float(r.mcap_est)
        if r.cik not in top_ciks:
            if op_d != "값없음":
                op_w_tot += w
                if op_d in GOOD:
                    imp_w += w
            if op_v is not None:
                loss_w_tot += w
                if op_v < 0:
                    loss_w += w
            if ni_d != "값없음":
                ni_w_tot += w
                if ni_d in GOOD:
                    ni_up_w += w
                if split == "영업↑순이익↓":
                    split_up_dn_w += w
                elif split == "영업↓순이익↑":
                    split_dn_up_w += w

        co_facts_list.append(
            {
                "cik": int(r.cik),
                "code": str(r.ticker),
                "name": str(r.name),
                "accn": str(r.accn),
                "filed": str(r.filed),
                "quarter": str(r.period_end)[:7],
                "is_top": r.cik in top_ciks,
                "mcap_est": w,
                "cap_share": round(w / total_mcap, 5) if total_mcap > 0 else None,
                "op_dir": op_d,
                "op_yoy": _safe_yoy(op_v, op_py_v),
                "ni_dir": ni_d,
                "ni_yoy": _safe_yoy(ni_v, ni_py_v),
                "rev_yoy": None if r.financial else _safe_yoy(rev_v, rev_py_v),
                "split": split,
            }
        )

    improved_ex7 = round(imp_w / op_w_tot, 4) if op_w_tot > 0 else None
    ni_up_ex7 = round(ni_up_w / ni_w_tot, 4) if ni_w_tot > 0 else None
    split_up_dn_ex7 = round(split_up_dn_w / ni_w_tot, 4) if ni_w_tot > 0 else None
    split_dn_up_ex7 = round(split_dn_up_w / ni_w_tot, 4) if ni_w_tot > 0 else None
    loss_ex7 = round(loss_w / loss_w_tot, 4) if loss_w_tot > 0 else None
    ni_op_gap_ex7 = round(ni_yoy_ex7 - op_yoy_ex7, 6) if (ni_yoy_ex7 is not None and op_yoy_ex7 is not None) else None

    # 현금흐름 & 재무건전성 (ex-Top-7)
    cf_m = ex_df[ex_df["ocf"].notna() & ex_df["ni"].notna()]
    ocf_to_ni = (
        round(float(cf_m["ocf"].sum()) / float(cf_m["ni"].sum()), 4)
        if (not cf_m.empty and float(cf_m["ni"].sum()) > 0)
        else None
    )
    fcf_m = nonfin_ex[nonfin_ex["ocf"].notna() & nonfin_ex["capex"].notna() & nonfin_ex["rev"].notna() & (nonfin_ex["rev"] > 0)]
    fcf_margin = (
        round(float((fcf_m["ocf"] - fcf_m["capex"].abs()).sum()) / float(fcf_m["rev"].sum()), 4)
        if not fcf_m.empty
        else None
    )
    bs_m = ex_df[ex_df["liab"].notna() & ex_df["equity"].notna() & (ex_df["equity"] > 0)]
    debt_to_eq = (
        round(float(bs_m["liab"].sum()) / float(bs_m["equity"].sum()), 4)
        if not bs_m.empty
        else None
    )

    # 밸류에이션 (IXIC 250거래일 위치 + 추정 합산 PBR/ROE)
    ix_asof = store["ixic_close"][asof_date]
    ix_hist_250 = [store["ixic_close"][d] for d in ixic_days[max(0, pos - 250) : pos]]
    ix_pctl_250d = round(sum(1 for x in ix_hist_250 if x <= ix_asof) / len(ix_hist_250), 4) if len(ix_hist_250) >= 60 else None
    ix_ret_20d = (
        round(ix_asof / store["ixic_close"][ixic_days[pos - 21]] - 1.0, 4)
        if pos >= 21
        else None
    )
    eq_all = active[active["equity"].notna() & (active["equity"] > 0)]
    agg_pbr = round(float(eq_all["mcap_est"].sum()) / float(eq_all["equity"].sum()), 3) if not eq_all.empty else None
    roe_m = active[active["ni"].notna() & active["equity"].notna() & (active["equity"] > 0)]
    agg_roe_ann = round(4.0 * float(roe_m["ni"].sum()) / float(roe_m["equity"].sum()), 4) if not roe_m.empty else None

    # ③ 시장 기대치 + ④ 8-K 이벤트 (nasdaq_full_3y_v11 연동 — Option A)
    unstruct = store["unstruct_by_d"].get(as_of, {})
    nhead = store["head_by_d"].get(as_of, {})

    forced_null: list[AxisName] = []
    if op_yoy_ex7 is None or rolling_cov < 0.10:
        forced_null.append("earnings")
    if ni_yoy_ex7 is None or rolling_cov < 0.10:
        forced_null.append("quality")
    has_fwd = any(
        unstruct.get(k) is not None
        for k in ("llm_bigtech_earn_mean", "llm_outlook_ndx_mean", "llm_ai_capex_mean")
    ) or nhead.get("head_llm_dir_composite") is not None
    if not has_fwd:
        forced_null.append("forward")
    if ix_pctl_250d is None:
        forced_null.append("valuation")

    season_stage = "early" if rolling_cov < 0.10 else "rolling"
    season_label = f"최근 90일 롤링 제출 기준 (활성 {len(active)}사, 90일 신선도 {rolling_cov*100:.1f}%)"

    # 자동 대표 기업 선정 (3~5사)
    picked: list[KeyCompany] = []
    used: set[str] = set()
    recent_cos = [c for c in co_facts_list if c["filed"] >= window_90]

    def _mk(c: dict[str, Any], role: str, note: str) -> KeyCompany:
        return KeyCompany(
            code=c["code"],
            name=c["name"],
            role=role,
            quarter=c["quarter"],
            rcept_no=c["accn"],
            op_dir=c["op_dir"],
            op_yoy=round(c["op_yoy"], 4) if c["op_yoy"] is not None else None,
            ni_dir=c["ni_dir"],
            ni_yoy=round(c["ni_yoy"], 4) if c["ni_yoy"] is not None else None,
            rev_yoy=round(c["rev_yoy"], 4) if c["rev_yoy"] is not None else None,
            cap_share=c["cap_share"],
            note=note,
        )

    if split_up_dn_ex7 is not None and split_up_dn_ex7 >= 0.10:
        splits = [c for c in recent_cos if not c["is_top"] and c["split"] == "영업↑순이익↓"]
        splits.sort(key=lambda c: c["mcap_est"], reverse=True)
        for c in splits[:2]:
            picked.append(_mk(c, "영업↑순이익↓", "Top-7 제외 영업이익 개선·순이익 감소 대형주"))
            used.add(c["code"])

    gainers = [c for c in recent_cos if not c["is_top"] and c["op_dir"] in ("증가", "흑자전환") and c["code"] not in used]
    gainers.sort(key=lambda c: c["mcap_est"], reverse=True)
    for c in gainers[:2]:
        picked.append(_mk(c, "기여상위", "Top-7 제외 영업이익 증가 대형주"))
        used.add(c["code"])

    laggards = [c for c in recent_cos if not c["is_top"] and c["op_dir"] in ("감소", "적자전환", "적자확대") and c["code"] not in used]
    laggards.sort(key=lambda c: c["mcap_est"], reverse=True)
    for c in laggards[:1]:
        picked.append(_mk(c, "부진상위", "Top-7 제외 영업이익 감소·적자 대형주"))
        used.add(c["code"])

    if len(picked) < 5:
        tops = [c for c in recent_cos if c["is_top"] and c["code"] not in used]
        tops.sort(key=lambda c: c["filed"], reverse=True)
        for c in tops[: max(0, 5 - len(picked))]:
            picked.append(_mk(c, "빅테크발표", "Top-7 집중 요인(상위 7사 제외 집계에서는 배제)"))
            used.add(c["code"])

    axis_metrics: dict[str, dict[str, Any]] = {
        "earnings": {
            "op_yoy_all": op_yoy_all,
            "op_yoy_ex_top": op_yoy_ex7,
            "improved_ex_top": improved_ex7,
            "opm_ex_top": opm_ex7,
            "n_firms_op_matched": n_op_ex7,
            "top7_tickers": ", ".join(top_tickers),
        },
        "quality": {
            "ni_yoy_ex_top": ni_yoy_ex7,
            "ni_op_gap_ex_top": ni_op_gap_ex7,
            "ni_up_ex_top": ni_up_ex7,
            "split_up_dn_ex_top": split_up_dn_ex7,
            "split_dn_up_ex_top": split_dn_up_ex7,
            "loss_ex_top": loss_ex7,
            "rev_yoy_ex_top": rev_yoy_ex7,
            "margin_chg_pp": margin_chg_pp,
            "ocf_to_ni_ex_top": ocf_to_ni,
            "fcf_margin_ex_top": fcf_margin,
            "debt_to_equity_ex_top": debt_to_eq,
        },
        "forward": {
            "llm_bigtech_earn_mean": unstruct.get("llm_bigtech_earn_mean"),
            "llm_outlook_ndx_mean": unstruct.get("llm_outlook_ndx_mean"),
            "llm_ai_capex_mean": unstruct.get("llm_ai_capex_mean"),
            "head_llm_dir_composite": nhead.get("head_llm_dir_composite"),
            "head_llm_risk_outlook": nhead.get("head_llm_risk_outlook"),
            "head_llm_uncert_outlook": nhead.get("head_llm_uncert_outlook"),
            "llm_n_outlook_docs": unstruct.get("llm_n_outlook_docs"),
        },
        "confidence": {
            "rolling_coverage": rolling_cov,
            "n_firms_active_180d": len(active),
            "n_firms_fresh_90d": n_firms_90d,
            "cnt_sec_8k_earn_t1": unstruct.get("cnt_sec_8k_earn_t1"),
            "cnt_sec_8k_earn_ah_share": unstruct.get("cnt_sec_8k_earn_ah_share"),
            "cnt_sec_8k_leaders_t1": unstruct.get("cnt_sec_8k_leaders_t1"),
        },
        "valuation": {
            "ixic_close": round(ix_asof, 2),
            "ixic_ret_20d": ix_ret_20d,
            "val_pctl_250d": ix_pctl_250d,
            "agg_pbr_est": agg_pbr,
            "agg_roe_ann_est": agg_roe_ann,
        },
    }

    raw_head: dict[str, float | int | None] = {
        "us_ern_op_yoy_all": op_yoy_all,
        "us_ern_op_yoy_ex7": op_yoy_ex7,
        "us_ern_improved_ex7": improved_ex7,
        "us_ern_opm_ex7": opm_ex7,
        "us_fct_ni_yoy_ex7": ni_yoy_ex7,
        "us_fct_ni_op_gap_ex7": ni_op_gap_ex7,
        "us_fct_ni_up_ex7": ni_up_ex7,
        "us_fct_split_up_dn_ex7": split_up_dn_ex7,
        "us_fct_split_dn_up_ex7": split_dn_up_ex7,
        "us_fct_loss_ex7": loss_ex7,
        "us_fct_rev_yoy_ex7": rev_yoy_ex7,
        "us_fct_margin_chg_pp": margin_chg_pp,
        "us_fs_ocf_to_ni_ex7": ocf_to_ni,
        "us_fs_fcf_margin_ex7": fcf_margin,
        "us_fs_debt_to_equity_ex7": debt_to_eq,
        "us_dis_rolling_cov_90d": rolling_cov,
        "us_dis_8k_earn_t1": unstruct.get("cnt_sec_8k_earn_t1"),
        "us_dis_8k_leaders_t1": unstruct.get("cnt_sec_8k_leaders_t1"),
        "us_fwd_bigtech_earn": unstruct.get("llm_bigtech_earn_mean"),
        "us_fwd_outlook_ndx": unstruct.get("llm_outlook_ndx_mean"),
        "us_fwd_ai_capex": unstruct.get("llm_ai_capex_mean"),
        "us_fwd_dir_composite": nhead.get("head_llm_dir_composite"),
        "us_val_ixic_pctl_250d": ix_pctl_250d,
        "us_val_agg_pbr_est": agg_pbr,
        "us_val_agg_roe_ann_est": agg_roe_ann,
    }

    catalog: dict[str, Any] = {**raw_head}
    for ax_d in axis_metrics.values():
        catalog.update(ax_d)

    caveats = [
        f"미국 상장사는 결산월이 혼재해 최근 90일·180일 롤링 SEC 10-Q/10-K 제출 기준으로 집계했으며, 시총 상위 7사({', '.join(top_tickers)})를 제외해 쏠림을 분리했습니다.",
        "미국 로컬 데이터에는 증권사 컨센서스 EPS 표가 없어 ③ 시장 기대치 축은 nasdaq_full_3y_v11 비정형 전망 지표를 연결했습니다(종목별 어닝 서프라이즈 판정 불가).",
        "개별 종목 종가(yfinance/stocks)는 2026-06-30까지 제공되어 하반기 시총 가중치는 직전 종가·SEC Public Float를 보수적으로 이월합니다.",
    ]

    return MarketSnapshot(
        market="NASDAQ",
        date=as_of,
        asof=asof_date,
        cutoff_rule="미국 장 전 09:00 ET 기준. SEC 공시는 filed < session_date(다음 거래일)부터 반영.",
        top_excluded_label=f"상위 7사({', '.join(top_tickers[:4])} 등)",
        season_stage=season_stage,
        season_label=season_label,
        forced_null_axes=forced_null,
        axis_metrics=axis_metrics,
        raw_head_features=raw_head,
        key_companies=picked[:5],
        caveats_code=caveats,
        evidence_catalog=catalog,
        source_meta={
            "sec": "sec_edgar/data/bulk/companyfacts.zip (Nasdaq XBRL 10-Q/10-K)",
            "prices": "yfinance (_IXIC + stocks)",
            "forward_unstructured": "outputs/nasdaq_full_3y_v11/daily_nasdaq_{unstructured,head_2026}.json",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true", help="SEC XBRL Parquet 캐시 재생성")
    p.add_argument("--date", default="2026-06-15", help="스냅샷 확인 날짜")
    args = p.parse_args()
    if args.extract:
        print("extract:", extract_nasdaq_sec_cache())
    snap = build_nasdaq_snapshot(args.date)
    print(json.dumps(snap.model_dump(exclude={"raw_head_features", "evidence_catalog"}), ensure_ascii=False, indent=2))
