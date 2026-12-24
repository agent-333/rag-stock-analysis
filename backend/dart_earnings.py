"""OpenDART 재무 수치로 상장사 이익을 집계합니다. EDA 페이지의 '08 기업 이익' 항목이 이 결과를 읽습니다.

실행: python backend/dart_earnings.py
입력: (DATA_DIR)/raw/dart/financials_pit.csv, industry_map.csv, (DATA_DIR)/processed/valuation_daily.csv
결과: (DATA_DIR)/processed/dart_earnings.json

단위를 잘못 적은 것으로 보이는 공시는 dart_valuation.py 가 붙여 둔 표시(unit_suspect)를 보고 집계에서 뺍니다.
"""
from __future__ import annotations

import json

import pandas as pd

from data_paths import DART_DIR, PROCESSED_DIR

FIN_FILE = DART_DIR / "financials_pit.csv"
MAP_FILE = DART_DIR / "industry_map.csv"
VAL_FILE = PROCESSED_DIR / "valuation_daily.csv"
OUT_FILE = PROCESSED_DIR / "dart_earnings.json"

MIN_FIRMS = 1500          # 최근 1년 순이익이 있는 회사가 이보다 적은 보고서 시점은 쓰지 않습니다
MONTH = {"11013": 3, "11012": 6, "11014": 9, "11011": 12}  # 보고서 코드 -> 기준 월 (12월 결산 회사)
MARKET = {"Y": "KOSPI", "K": "KOSDAQ"}
# 한국표준산업분류 앞 두 자리 -> 이름 (이익이 큰 업종만 적었습니다. 없는 코드는 '기타'로 묶습니다)
INDUSTRY = {"26": "전자부품·반도체·통신장비", "64": "금융·지주회사", "30": "자동차", "66": "금융 지원 서비스", "65": "보험",
            "31": "기타 운송장비(조선 등)", "20": "화학", "21": "의약품", "24": "1차 금속", "28": "전기장비", "29": "기계·장비",
            "35": "전기·가스", "41": "종합건설", "46": "도매", "47": "소매", "50": "해운", "51": "항공", "58": "출판·소프트웨어",
            "61": "통신", "62": "IT 서비스", "63": "정보서비스", "19": "석유정제", "10": "식료품", "27": "의료·정밀기기",
            "71": "전문서비스", "49": "육상운송", "52": "운송 지원", "25": "금속가공", "22": "고무·플라스틱", "23": "비금속광물"}


def load_clean() -> tuple[pd.DataFrame, list[dict]]:
    """재무 수치를 읽어 회사·보고서마다 한 줄로 정리합니다. (정리된 표, 단위 오류로 뺀 공시 목록) 을 돌려줍니다."""
    f = pd.read_csv(FIN_FILE, dtype={"stock_code": str, "corp_code": str, "bsns_year": str, "reprt_code": str,
                                     "rcept_dt": str, "period_end": str, "rcept_no": str})
    m = pd.read_csv(MAP_FILE, dtype=str).drop_duplicates("stock_code").set_index("stock_code")
    f = f[f.currency.fillna("KRW") == "KRW"].copy()
    # 1) 단위 오류 표시: dart_valuation.mark_unit_suspect 가 만든 열을 씁니다 (자기자본이 시가총액의 200배 초과).
    if "unit_suspect" not in f.columns:
        raise SystemExit("financials_pit.csv 에 unit_suspect 열이 없습니다. dart_valuation.py 를 먼저 다시 실행하세요.")
    f["unit_suspect"] = f.unit_suspect.astype(str).str.lower() == "true"
    # 2) 연결(CFS) 우선, 없으면 별도(OFS)
    f = f.sort_values("fs_div").drop_duplicates(["stock_code", "bsns_year", "reprt_code"])
    bad = f[f.unit_suspect]   # 이 공시와, 이 공시에 기댄 다음 해 분기의 ni_ttm 은 이미 비어 있습니다
    f["name"] = f.stock_code.map(m.stock_name)
    f["market"] = f.stock_code.map(m.corp_cls)
    f["industry"] = f.stock_code.map(m.induty_code).str[:2]
    f["acc_mt"] = f.stock_code.map(m.acc_mt)
    flagged = [{"code": r.stock_code, "name": r.name_, "year": r.bsns_year, "report": r.reprt_code, "equity_trillion": round(r.equity_owners / 1e12, 1)}
               for r in bad.assign(name_=bad.stock_code.map(m.stock_name)).itertuples()]
    f = f[~f.unit_suspect & f.market.isin(MARKET) & (f.acc_mt == "12")].copy()   # KOSPI·KOSDAQ, 12월 결산
    f["period"] = [f"{y}-{MONTH[r]:02d}" for y, r in zip(f.bsns_year, f.reprt_code)]
    f["lag"] = (pd.to_datetime(f.rcept_dt) - pd.to_datetime(f.period_end)).dt.days
    return f, flagged


def decomposition(clean: pd.DataFrame, flagged_keys: set[tuple[str, str, str]]) -> dict | None:
    """1년 사이 시가총액과 이익이 각각 몇 배가 됐는지 봅니다. 그날 알 수 있던 재무 수치(공시 접수 다음 날부터 적용)를 씁니다."""
    if not VAL_FILE.exists():
        return None
    cols = ["BAS_DD", "stock_code", "mktcap", "ni_ttm", "bsns_year", "reprt_code"]
    v = pd.read_csv(VAL_FILE, usecols=cols, dtype={"BAS_DD": str, "stock_code": str, "bsns_year": str, "reprt_code": str})
    days = sorted(v.BAS_DD.unique())
    d1 = days[-1]
    d0 = max(d for d in days if d <= f"{int(d1[:4]) - 1}{d1[4:]}")
    v = v[v.BAS_DD.isin([d0, d1]) & v.stock_code.isin(set(clean.stock_code)) & v.ni_ttm.notna()]
    v = v[[(c, y, r) not in flagged_keys for c, y, r in zip(v.stock_code, v.bsns_year, v.reprt_code)]]
    a, b = v[v.BAS_DD == d0].set_index("stock_code"), v[v.BAS_DD == d1].set_index("stock_code")
    both = a.index.intersection(b.index)
    a, b = a.loc[both], b.loc[both]
    return {"d0": d0, "d1": d1, "n": int(len(both)),
            "mcap0": float(a.mktcap.sum() / 1e12), "mcap1": float(b.mktcap.sum() / 1e12),
            "ni0": float(a.ni_ttm.sum() / 1e12), "ni1": float(b.ni_ttm.sum() / 1e12)}


def summarize() -> dict:
    """집계 결과를 한 묶음(dict)으로 만듭니다. 금액 단위는 조 원입니다."""
    f, flagged = load_clean()
    t = f.dropna(subset=["ni_ttm"])
    counts = t.groupby("period").size()
    periods = sorted(counts[counts >= MIN_FIRMS].index)
    wide = t[t.period.isin(periods)].pivot(index="stock_code", columns="period", values="ni_ttm")
    panel = wide.dropna()                                    # 모든 시점에 값이 있는 같은 회사들
    names = f.drop_duplicates("stock_code").set_index("stock_code")
    total = panel.sum() / 1e12
    top10 = [float(panel[p].nlargest(10).sum() / panel[p].sum() * 100) for p in periods]
    top2 = [float(panel[p].nlargest(2).sum() / 1e12) for p in periods]
    loss = [float((wide[p].dropna() < 0).mean() * 100) for p in periods]

    last = periods[-1]
    prev = f"{int(last[:4]) - 1}{last[4:]}"
    diff = ((panel[last] - panel[prev]) / 1e12).sort_values(ascending=False)
    label = lambda code: str(names.name.get(code, code))  # noqa: E731
    by_market = {}
    for key, market in MARKET.items():
        x = panel[names.market.reindex(panel.index) == key]
        by_market[market] = {"n": int(len(x)), "prev": float(x[prev].sum() / 1e12), "last": float(x[last].sum() / 1e12),
                             "loss": float((x[last] < 0).mean() * 100), "up": float((x[last] > x[prev]).mean() * 100)}
    ind = panel[last].groupby(names.industry.reindex(panel.index)).sum().sort_values(ascending=False) / 1e12
    sector = [(INDUSTRY.get(code, f"업종 코드 {code}"), float(val)) for code, val in ind.head(8).items()]
    sector.append(("그 밖의 업종", float(ind.iloc[8:].sum())))

    q = f[f.reprt_code.isin(["11013", "11012", "11014"]) & f.bsns_year.isin([last[:4], prev[:4]])]
    lag = q.lag.clip(lower=30, upper=51).value_counts().reindex(range(30, 52), fill_value=0)
    keys = {(x["code"], x["year"], x["report"]) for x in flagged}
    near = q.lag.between(43, 47)   # 마감일(기말 후 45일, 휴일이면 다음 영업일) 앞뒤
    return {
        "periods": periods, "n_panel": int(len(panel)), "total": [float(x) for x in total], "top10_share": top10, "top2": top2,
        "loss_share": loss, "n_each": [int(wide[p].notna().sum()) for p in periods],
        "yoy": {"prev": prev, "last": last, "prev_total": float(total[prev]), "last_total": float(total[last]),
                "up_share": float((panel[last] > panel[prev]).mean() * 100),
                "top": [(label(c), float(x)) for c, x in diff.head(5).items()],
                "bottom": [(label(c), float(x)) for c, x in diff.tail(3).items()]},
        "market": by_market, "sector": sector, "sector_total": float(ind.sum()),
        "lag": {"days": [int(d) for d in lag.index], "count": [int(c) for c in lag], "n": int(len(q)),
                "median": float(q.lag.median()), "near_share": float(near.mean() * 100)},
        "decomposition": decomposition(f, keys), "flagged": flagged,
    }


def main() -> None:
    result = summarize()
    OUT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {OUT_FILE}")
    print(f"  시점 {result['periods']}, 같은 회사 {result['n_panel']:,}개")
    print("  최근 1년 순이익 합계(조 원):", [round(x) for x in result["total"]])
    print("  단위 오류로 뺀 공시:", [(x["name"], x["year"], x["report"]) for x in result["flagged"]])


if __name__ == "__main__":
    main()
