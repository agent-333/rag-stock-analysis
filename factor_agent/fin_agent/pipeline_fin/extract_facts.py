"""OpenDART 정리본(fs_tidy.parquet + da_final.parquet)에서 회사×분기 시점정합 사실표 추출."""
from __future__ import annotations

import bisect
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ACC_IS = {
    "rev": "ifrs-full_Revenue",
    "op": "dart_OperatingIncomeLoss",
    "ni_owner": "ifrs-full_ProfitLossAttributableToOwnersOfParent",
    "ni": "ifrs-full_ProfitLoss",
}
ACC_BS = {
    "assets": "ifrs-full_Assets",
    "liab": "ifrs-full_Liabilities",
    "equity": "ifrs-full_Equity",
    "equity_owner": "ifrs-full_EquityAttributableToOwnersOfParent",
    "curr_assets": "ifrs-full_CurrentAssets",
    "curr_liab": "ifrs-full_CurrentLiabilities",
    "cash": "ifrs-full_CashAndCashEquivalents",
}
ACC_CF = {
    "ocf": "ifrs-full_CashFlowsFromUsedInOperatingActivities",
    "capex": "ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
}

PERIOD_TO_Q = {"1Q": 1, "H1": 2, "3Q": 3, "FY": 4}
REPRT_TO_PERIOD = {"11013": "1Q", "11012": "H1", "11014": "3Q", "11011": "FY"}


class KrxCalendar:
    """KRX 거래일 달력 (kospi_valuation.parquet 기반, 2016~2026)."""

    def __init__(self, trading_days: list[str]):
        # YYYYMMDD 정렬
        self.days = sorted({d.replace("-", "") for d in trading_days})
        self.pos = {d: i for i, d in enumerate(self.days)}

    @classmethod
    def from_valuation_parquet(cls, path: Path, extra_days: list[str] | None = None) -> "KrxCalendar":
        df = duckdb.sql(f"SELECT DISTINCT d FROM read_parquet('{path.as_posix()}') ORDER BY d").df()
        days = df["d"].astype(str).tolist()
        if extra_days:
            days.extend(extra_days)
        return cls(days)

    def next_after(self, ymd: str) -> str:
        """ymd(YYYYMMDD) 엄격히 다음 거래일(D+1). 공시일 당일은 절대 포함되지 않음."""
        ymd = str(ymd).replace("-", "")
        i = bisect.bisect_right(self.days, ymd)
        if i < len(self.days):
            return self.days[i]
        # 달력 마지막 날 이후면 다음 평일로 근사
        t = pd.Timestamp(ymd) + pd.Timedelta(days=1)
        while t.weekday() >= 5:
            t += pd.Timedelta(days=1)
        return t.strftime("%Y%m%d")

    def prev_before(self, ymd: str) -> str:
        ymd = str(ymd).replace("-", "")
        i = bisect.bisect_left(self.days, ymd)
        if i == 0:
            raise ValueError(f"No prior trading day before {ymd}")
        return self.days[i - 1]

    def sessions_between(self, start_date: str, end_date: str) -> list[str]:
        a = start_date.replace("-", "")
        b = end_date.replace("-", "")
        return [d for d in self.days if a <= d <= b]


def extract_quarterly_snapshots(
    fs_tidy_path: Path,
    da_final_path: Path,
    cal: KrxCalendar,
) -> tuple[pd.DataFrame, list[dict]]:
    """회사×분기 단위 시점정합 재무 스냅샷 테이블과 Q4 격리 로그를 반환한다.

    반환 DataFrame 주요 컬럼:
      corp_code, common_cd, name, bsns_year, period, quarter, q_ord, fs_div,
      rcept_no, first_rcept_dt, available_session, is_later_version,
      rev, rev_py, op, op_py, ni, ni_py, ni_owner, ni_owner_py,
      assets, liab, equity, equity_owner, curr_assets, curr_liab, cash,
      ocf_3m, capex_3m, da_3m, ocf_ytd, capex_ytd, da_ytd
    """
    all_accs = list({*ACC_IS.values(), *ACC_BS.values(), *ACC_CF.values()})
    acc_sql = ",".join(f"'{a}'" for a in all_accs)

    con = duckdb.connect()
    raw = con.execute(f"""
        SELECT corp_code, common_cd, name, bsns_year, period, fs_div, currency,
               sj_div, account_id, rcept_no, first_rcept_dt, is_later_version,
               thstrm_amount AS t, thstrm_add_amount AS ta,
               frmtrm_amount AS f, frmtrm_q_amount AS fq, frmtrm_add_amount AS fa
        FROM read_parquet('{fs_tidy_path.as_posix()}')
        WHERE account_id IN ({acc_sql})
          AND sj_div IN ('IS', 'CIS', 'BS', 'CF')
          AND currency = 'KRW'
          AND first_rcept_dt IS NOT NULL
    """).df()

    # 계정 매핑 및 재무제표 구분 필터링 (IS/CIS 계정과 BS/CF 계정 교차 오염 방지)
    is_inv = {v: k for k, v in ACC_IS.items()}
    bs_inv = {v: k for k, v in ACC_BS.items()}
    cf_inv = {v: k for k, v in ACC_CF.items()}

    def _map_item(row_sj: str, row_acc: str) -> str | None:
        if row_sj in ("IS", "CIS") and row_acc in is_inv:
            return is_inv[row_acc]
        if row_sj == "BS" and row_acc in bs_inv:
            return bs_inv[row_acc]
        if row_sj == "CF" and row_acc in cf_inv:
            return cf_inv[row_acc]
        return None

    raw["item"] = [_map_item(s, a) for s, a in zip(raw["sj_div"], raw["account_id"])]
    raw = raw[raw["item"].notna()].copy()

    # 회사·연도별로 단일 fs_div(CFS 우선) 선택 -> 4Q 차감 시 연결/별도 혼합 방지
    cfs_keys = set(zip(raw.loc[raw["fs_div"] == "CFS", "corp_code"], raw.loc[raw["fs_div"] == "CFS", "bsns_year"]))
    keep_mask = [
        (fd == "CFS") if (c, y) in cfs_keys else (fd == "OFS")
        for c, y, fd in zip(raw["corp_code"], raw["bsns_year"], raw["fs_div"])
    ]
    raw = raw[keep_mask].copy()

    # IS와 CIS에 동일 계정이 중복 존재하면 IS 우선, 그 외 중복 제거
    raw["sj_prio"] = raw["sj_div"].map({"IS": 0, "CIS": 1, "BS": 0, "CF": 0}).fillna(9)
    raw = raw.sort_values(["corp_code", "bsns_year", "period", "item", "sj_prio"]).drop_duplicates(
        ["corp_code", "bsns_year", "period", "item"], keep="first"
    )

    # D&A 로드 (누적값)
    da_df = con.execute(f"""
        SELECT corp_code, bsns_year, reprt_code, fs_div, da_final_cum
        FROM read_parquet('{da_final_path.as_posix()}')
        WHERE da_final_cum IS NOT NULL
    """).df()
    da_df["period"] = da_df["reprt_code"].map(REPRT_TO_PERIOD)
    da_map = {
        (r.corp_code, r.bsns_year, r.period, r.fs_div): float(r.da_final_cum)
        for r in da_df.itertuples(index=False)
        if r.period is not None and pd.notna(r.da_final_cum)
    }

    records: list[dict] = []
    q4_quarantine: list[dict] = []

    for (corp_code, yr), g in raw.groupby(["corp_code", "bsns_year"], sort=False):
        gi = {(r.period, r.item): r for r in g.itertuples(index=False)}
        meta_by_per = {}
        for per, pg in g.groupby("period", sort=False):
            first_row = pg.iloc[0]
            meta_by_per[per] = {
                "corp_code": corp_code,
                "common_cd": str(first_row["common_cd"]),
                "name": str(first_row["name"]),
                "bsns_year": str(yr),
                "period": per,
                "quarter": f"{yr}Q{PERIOD_TO_Q[per]}",
                "q_ord": int(yr) * 4 + PERIOD_TO_Q[per],
                "fs_div": str(first_row["fs_div"]),
                "rcept_no": str(first_row["rcept_no"]),
                "first_rcept_dt": str(first_row["first_rcept_dt"]),
                "available_session": cal.next_after(str(first_row["first_rcept_dt"])),
                "is_later_version": bool(pg["is_later_version"].any()),
            }

        # Q4 매출 이상치 검수 (회계사 검토 #6: 0.10*FY <= Q4 <= 0.45*FY)
        q4_ok = False
        fy_rev = gi.get(("FY", "rev"))
        q3_rev = gi.get(("3Q", "rev"))
        if fy_rev is not None and q3_rev is not None and pd.notna(fy_rev.t) and pd.notna(q3_rev.ta):
            q4_rev_val = float(fy_rev.t) - float(q3_rev.ta)
            if fy_rev.t > 0 and 0.10 * fy_rev.t <= q4_rev_val <= 0.45 * fy_rev.t:
                q4_ok = True
            else:
                q4_quarantine.append({
                    "corp_code": corp_code,
                    "common_cd": meta_by_per["FY"]["common_cd"],
                    "name": meta_by_per["FY"]["name"],
                    "year": str(yr),
                    "q4_rev": q4_rev_val,
                    "fy_rev": float(fy_rev.t),
                })

        # 기간별 스냅샷 조립
        for per in ("1Q", "H1", "3Q", "FY"):
            if per not in meta_by_per:
                continue
            rec = dict(meta_by_per[per])
            fd = rec["fs_div"]

            # 1) IS (단독 3M & 전년동기 3M)
            for item in ("rev", "op", "ni", "ni_owner"):
                r = gi.get((per, item))
                if per != "FY":
                    rec[item] = float(r.t) if (r is not None and pd.notna(r.t)) else np.nan
                    rec[f"{item}_py"] = float(r.fq) if (r is not None and pd.notna(r.fq)) else np.nan
                else:
                    r3 = gi.get(("3Q", item))
                    if q4_ok and r is not None and r3 is not None and pd.notna(r.t) and pd.notna(r3.ta):
                        rec[item] = float(r.t) - float(r3.ta)
                        if pd.notna(r.f) and pd.notna(r3.fa):
                            rec[f"{item}_py"] = float(r.f) - float(r3.fa)
                        else:
                            rec[f"{item}_py"] = np.nan
                    else:
                        rec[item] = np.nan
                        rec[f"{item}_py"] = np.nan

            # 지배주주순이익 없으면 당기순이익으로 대체
            if pd.isna(rec["ni_owner"]) and pd.notna(rec["ni"]):
                rec["ni_owner"] = rec["ni"]
            if pd.isna(rec["ni_owner_py"]) and pd.notna(rec["ni_py"]):
                rec["ni_owner_py"] = rec["ni_py"]

            # 2) BS (분기말 잔액)
            for item in ACC_BS:
                r = gi.get((per, item))
                rec[item] = float(r.t) if (r is not None and pd.notna(r.t)) else np.nan
            if pd.isna(rec["equity_owner"]) and pd.notna(rec["equity"]):
                rec["equity_owner"] = rec["equity"]

            # 3) CF (YTD 누적 & 단독 3M 차분)
            prev_per = {"1Q": None, "H1": "1Q", "3Q": "H1", "FY": "3Q"}[per]
            for item in ("ocf", "capex"):
                r = gi.get((per, item))
                ytd = float(r.t) if (r is not None and pd.notna(r.t)) else np.nan
                if item == "capex" and pd.notna(ytd):
                    ytd = abs(ytd)  # 설비투자는 양수 크기(지출액)로 통일
                rec[f"{item}_ytd"] = ytd
                if prev_per is None:
                    rec[f"{item}_3m"] = ytd
                else:
                    rp = gi.get((prev_per, item))
                    prev_ytd = float(rp.t) if (rp is not None and pd.notna(rp.t)) else np.nan
                    if item == "capex" and pd.notna(prev_ytd):
                        prev_ytd = abs(prev_ytd)
                    rec[f"{item}_3m"] = (ytd - prev_ytd) if (pd.notna(ytd) and pd.notna(prev_ytd)) else np.nan

            # 4) D&A (da_final.parquet 누적 & 단독 3M 차분)
            da_ytd = da_map.get((corp_code, yr, per, fd), np.nan)
            rec["da_ytd"] = da_ytd
            if prev_per is None:
                rec["da_3m"] = da_ytd
            else:
                prev_da = da_map.get((corp_code, yr, prev_per, fd), np.nan)
                rec["da_3m"] = (da_ytd - prev_da) if (pd.notna(da_ytd) and pd.notna(prev_da)) else np.nan

            records.append(rec)

    df = pd.DataFrame(records)
    df = df.sort_values(["available_session", "corp_code", "q_ord"]).reset_index(drop=True)
    return df, q4_quarantine
