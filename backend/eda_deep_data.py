"""깊이 있는 EDA(eda_deep.py)에 쓸 자료를 한 번에 모읍니다. 원본은 읽기만 합니다.

실행: python backend/eda_deep_data.py
(먼저 macro_collect.py 로 원자재·물가·고용 자료를 받아 둡니다)
결과: (DATA_DIR)/processed/eda_deep/ 의 group_ret.parquet, group_gap.parquet, group_value.parquet, group_cap.parquet,
      factors_daily.parquet, korea_monthly.csv, foreign_flow.csv, groups.csv

- 세부 묶음(GROUPS): KRX 업종은 너무 넓어(예: 전기전자 = 반도체 + 배터리 + 전력기기) 사업 내용이 비슷한 종목끼리 다시 묶었습니다.
  종목은 2026년 기준으로 사람이 골랐으므로, 과거 성과가 좋은 종목이 뽑혔을 가능성(사후 선택)이 있습니다.
- 묶음 수익률 = 전일 시가총액 비중으로 평균한 하루 등락률
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from data_paths import DATA_DIR, PROCESSED_DIR
from index_correlation import END, fix_vkospi, named_close
from market_features import KRX_WEB_DIR, read_krx_csv, to_num
from us_market import read_fred, read_market

OUT = PROCESSED_DIR / "eda_deep"

# 세부 묶음: 이름 -> (큰 갈래, 종목코드)
GROUPS: dict[str, tuple[str, str]] = {
    "메모리": ("반도체·전자", "005930 000660"),
    "반도체 장비": ("반도체·전자", "042700 240810 036930 039030 403870 084370 319660"),
    "반도체 소재": ("반도체·전자", "357780 005290 058470 183300 064760 074600 014680"),
    "파운드리·후공정": ("반도체·전자", "000990 067310 036540 108320"),
    "전자부품·기판": ("반도체·전자", "009150 011070 353200 007660 222800 090460"),
    "가전·디스플레이": ("반도체·전자", "066570 034220"),
    "배터리 셀": ("배터리·자동차", "373220 006400"),
    "배터리 소재": ("배터리·자동차", "247540 003670 066970 086520 005070 020150"),
    "완성차": ("배터리·자동차", "005380 000270"),
    "자동차 부품": ("배터리·자동차", "012330 204320 011210 018880 005850"),
    "타이어": ("배터리·자동차", "161390 073240 002350"),
    "전력기기·전선": ("전력·에너지", "010120 267260 298040 103590 033100 001440"),
    "원전": ("전력·에너지", "034020 052690 083650 051600"),
    "한국전력": ("전력·에너지", "015760"),
    "가스": ("전력·에너지", "036460 017390 004690"),
    "정유": ("전력·에너지", "096770 010950 078930"),
    "석유화학": ("소재", "051910 011170 009830 011780 006650"),
    "철강": ("소재", "005490 004020 001430 306200 460860"),
    "비철금속": ("소재", "010130 103140"),
    "시멘트·건자재": ("소재", "300720 183190 344820 002380 108670"),
    "건설": ("건설·기계·운송", "000720 006360 047040 375500 294870"),
    "건설기계": ("건설·기계·운송", "042670 267270 241560"),
    "조선": ("건설·기계·운송", "329180 042660 010140 009540"),
    "조선 기자재": ("건설·기계·운송", "082740 071970 033500 017960 014620 023160"),
    "방산": ("건설·기계·운송", "012450 079550 047810 064350 272210"),
    "해운": ("건설·기계·운송", "011200 028670"),
    "항공": ("건설·기계·운송", "003490 020560 089590 272450"),
    "은행": ("금융", "105560 055550 086790 316140 024110 138930"),
    "증권": ("금융", "006800 005940 016360 071050 039490"),
    "보험": ("금융", "032830 000810 005830 088350 001450"),
    "바이오": ("건강", "207940 068270 196170 028300 326030"),
    "제약": ("건강", "000100 128940 185750 069620 006280"),
    "화장품": ("소비", "090430 051900 192820 161890 278470 257720"),
    "음식료": ("소비", "097950 271560 004370 003230 000080 005300"),
    "유통": ("소비", "139480 023530 004170 069960 282330"),
    "면세·여행·카지노": ("소비", "008770 034230 035250 039130"),
    "의류": ("소비", "383220 111770 105630"),
    "담배": ("소비", "033780"),
    "인터넷": ("인터넷·통신", "035420 035720"),
    "게임": ("인터넷·통신", "259960 036570 251270 263750"),
    "엔터": ("인터넷·통신", "352820 041510 035900 122870"),
    "통신": ("인터넷·통신", "017670 030200 032640"),
}
BIG = ["반도체·전자", "배터리·자동차", "전력·에너지", "소재", "건설·기계·운송", "금융", "건강", "소비", "인터넷·통신"]

# 일별 변수: 이름 -> (라벨, 갈래, 출처, 바꾸는 방법). log = 로그 변화율, diff = 차이(%p), rel = S&P 500 을 뺀 상대 수익률
FACTORS: dict[str, tuple[str, str, str, str]] = {
    "spx": ("S&P 500", "해외 증시", "y:_GSPC", "log"), "sox": ("미국 반도체지수", "해외 증시", "m:_SOX", "rel"), "russell": ("미국 중소형주", "해외 증시", "m:_RUT", "rel"),
    "nikkei": ("일본 닛케이", "해외 증시", "m:_N225", "log"), "taiwan": ("대만 가권", "해외 증시", "m:_TWII", "log"),
    "hangseng": ("홍콩 항셍", "해외 증시", "m:_HSI", "log"), "shanghai": ("중국 상하이", "해외 증시", "m:000001.SS", "log"), "vix": ("VIX(미국 공포지수)", "해외 증시", "f:VIXCLS", "log"),
    "nvda": ("엔비디아", "해외 업종", "y:NVDA", "rel"), "mu": ("마이크론", "해외 업종", "y:MU", "rel"), "chip_equip": ("반도체 장비(ASML·AMAT)", "해외 업종", "y:ASML+AMAT", "rel"),
    "tsla": ("테슬라", "해외 업종", "y:TSLA", "rel"), "lit": ("리튬·배터리 ETF", "해외 업종", "y:LIT", "rel"), "grid": ("전력망 ETF", "해외 업종", "y:GRID", "rel"),
    "ura": ("우라늄 ETF", "해외 업종", "y:URA", "rel"), "ita": ("미국 방산 ETF", "해외 업종", "y:ITA", "rel"), "slx": ("철강 ETF", "해외 업종", "y:SLX", "rel"), "tan": ("태양광 ETF", "해외 업종", "y:TAN", "rel"),
    "usdkrw": ("원/달러", "환율", "k:미국달러선물지수", "log"), "jpykrw": ("원/엔", "환율", "k:엔선물지수", "log"), "eurkrw": ("원/유로", "환율", "k:유로선물지수", "log"),
    "dxy": ("달러 인덱스", "환율", "m:DX-Y.NYB", "log"), "usdcny": ("달러/위안", "환율", "y:CNY_X", "log"),
    "us10y": ("미국 10년 금리", "금리·신용", "f:DGS10", "diff"), "us2y": ("미국 2년 금리", "금리·신용", "f:DGS2", "diff"), "us_bei": ("미국 기대인플레이션", "금리·신용", "f:T10YIE", "diff"),
    "us_credit": ("미국 신용 스프레드", "금리·신용", "f:BAA10Y", "diff"), "ktb": ("한국 국고채 금리", "금리·신용", "b:KTB 지수", "diff"),
    "wti": ("WTI 유가", "에너지", "y:CL_F", "log"), "brent": ("브렌트 유가", "에너지", "y:BZ_F", "log"), "gasoline": ("휘발유", "에너지", "y:RB_F", "log"), "diesel": ("경유·난방유", "에너지", "y:HO_F", "log"),
    "natgas": ("미국 천연가스", "에너지", "y:NG_F", "log"), "ttf": ("유럽 천연가스", "에너지", "y:TTF_F", "log"), "jkm": ("아시아 LNG", "에너지", "y:JKM_F", "log"), "coal": ("석탄(2025년까지)", "에너지", "y:MTF_F", "log"),
    "gold": ("금", "금속", "y:GC_F", "log"), "silver": ("은", "금속", "y:SI_F", "log"), "copper": ("구리", "금속", "y:HG_F", "log"), "alum": ("알루미늄", "금속", "y:ALI_F", "log"),
    "iron": ("철광석", "금속", "y:TIO_F", "log"), "palladium": ("팔라듐", "금속", "y:PA_F", "log"), "platinum": ("백금", "금속", "y:PL_F", "log"),
    "wheat": ("밀", "농산물", "y:ZW_F", "log"), "corn": ("옥수수", "농산물", "y:ZC_F", "log"), "soy": ("대두", "농산물", "y:ZS_F", "log"),
    "coffee": ("커피", "농산물", "y:KC_F", "log"), "sugar": ("설탕", "농산물", "y:SB_F", "log"), "cotton": ("면화", "농산물", "y:CT_F", "log"),
    "bdry": ("건화물 운임 ETF", "해운 운임", "y:BDRY", "log"),
}
# 월별 지표: 이름 -> (라벨, 갈래, DBnomics 파일, 계열 코드, ECOS 파일, 바꾸는 방법, 발표가 끝나 있는 시점(다음 달 1일 + 며칠))
MONTHLY: dict[str, tuple[str, str, str, str, str | None, str, int]] = {
    "cpi": ("소비자물가 전체", "물가", "cpi", "KOR.M.N.CPI.IX._T.N._Z", "cpi_total", "yoy", 5),
    "cpi_core": ("근원물가(식품·에너지 제외)", "물가", "cpi", "KOR.M.N.CPI.IX._TXCP01_NRG.N._Z", None, "yoy", 5),
    "cpi_food": ("식료품 물가", "물가", "cpi", "KOR.M.N.CPI.IX.CP01.N._Z", "cpi_food", "yoy", 5),
    "cpi_elec": ("전기·가스 요금", "물가", "cpi", "KOR.M.N.CPI.IX.CP045.N._Z", "cpi_d05", "yoy", 5),
    "cpi_fuel": ("차량 연료비", "물가", "cpi", "KOR.M.N.CPI.IX.CP0722.N._Z", None, "yoy", 5),
    "cpi_dining": ("외식·숙박 물가", "물가", "cpi", "KOR.M.N.CPI.IX.CP11.N._Z", "cpi_dining", "yoy", 5),
    "cpi_rent": ("집세", "물가", "cpi", "KOR.M.N.CPI.IX.CP041.N._Z", None, "yoy", 5),
    "emp": ("취업자 수", "고용", "kei", "KOR.M.EMP.PS._T.Y._Z", "employed_sa", "yoy", 16),
    "unemp": ("실업률", "고용", "kei", "KOR.M.UNEMP.PT_LF._T.Y._Z", "unemp_sa", "diff12", 16),
    "emp_youth": ("청년 고용률(15~24세)", "고용", "labour", "KOR.EMP_WAP.PT_WAP_SUB._Z.Y._T.Y15T24._Z.M", None, "diff12", 16),
    "emp_mfg": ("제조업 취업자(2024년까지)", "고용", "labour", "KOR.EMP.PS._Z.Y._T._T.C.M", None, "yoy", 16),
    "emp_const": ("건설업 취업자(2024년까지)", "고용", "labour", "KOR.EMP.PS._Z.Y._T._T.F.M", None, "yoy", 16),
    "export": ("수출액", "무역·생산", "trade", "KOR.W.X.C.M.USD_EXC.N.N", "export", "yoy", 15),
    "import": ("수입액", "무역·생산", "trade", "KOR.W.M.C.M.USD_EXC.N.N", "import", "yoy", 15),
    "prod": ("제조업 생산", "무역·생산", "kei", "KOR.M.PRVM.IX.C.Y._Z", None, "yoy", 31),
    "constr": ("건설 생산", "무역·생산", "kei", "KOR.M.PRVM.IX.F.Y._Z", None, "yoy", 31),
    "retail": ("소매판매", "소비·심리", "kei", "KOR.M.TOVM.IX.G47.Y._Z", None, "yoy", 31),
    "csi": ("소비자심리", "소비·심리", "consumer", "KOR.M.CCICP.PB._Z.Y._Z._Z.N", "csi", "diff12", 1),
    "bsi": ("제조업 체감경기", "소비·심리", "business", "KOR.M.BCICP.PB.C.Y._Z._Z.N", None, "diff12", 1),
    "infl_exp": ("물가 상승 예상(소비자)", "소비·심리", "consumer", "KOR.M.IN.PB._Z.Y._Z.FT.N", None, "diff12", 1),
}
EXTRA = DATA_DIR / "raw" / "macro_extra"


def stock_tables(codes: list[str]) -> dict[str, pd.DataFrame]:
    """코스피·코스닥 종목의 날짜 × 종목 표. 가공 표가 끝난 뒤(12월)는 KRX 원본을 이어 붙입니다."""
    col = {"chg_rate": "FLUC_RT", "mktcap": "MKTCAP", "value": "ACC_TRDVAL", "open": "TDD_OPNPRC", "close": "TDD_CLSPRC"}
    d = pd.read_parquet(PROCESSED_DIR / "stock_daily.parquet", columns=["date", "code", "name", *col, "first_day"], filters=[("code", "in", codes)])
    d["code"] = d["code"].astype(str)
    start = f"{d.date.max() + pd.Timedelta(days=1):%Y%m%d}"
    for n in ("kospi_stk", "kosdaq_stk"):
        r = read_krx_csv(n, start, END)
        r = r[r["ISU_CD"].isin(codes)]
        d = pd.concat([d, pd.DataFrame({"date": pd.to_datetime(r["BAS_DD"]), "code": r["ISU_CD"], "name": r["ISU_NM"], "first_day": False,
                                        **{k: to_num(r[v]) for k, v in col.items()}})])
    d.loc[d["first_day"].astype(bool), "chg_rate"] = np.nan      # 상장 첫날은 공모가 대비라 뺍니다
    out = {k: d.pivot_table(index="date", columns="code", values=k) for k in col}
    out["name"] = d.sort_values("date").groupby("code")["name"].last()
    return out


def group_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """묶음별 하루 수익률(전체, 시가까지, 시가 이후), 거래대금, 시가총액."""
    r, cap = t["chg_rate"] / 100, t["mktcap"]
    w = cap.shift(1)
    intra = (t["close"] / t["open"].where(t["open"] > 0) - 1)
    gap = (1 + r) / (1 + intra) - 1
    out = {k: {} for k in ("ret", "gap", "value", "cap")}
    for g, (_, codes) in GROUPS.items():
        c = [x for x in codes.split() if x in r]
        for key, v in (("ret", r), ("gap", gap)):
            ok = v[c].notna() & w[c].notna()
            out[key][g] = np.log1p((v[c] * w[c]).where(ok).sum(axis=1, min_count=1) / w[c].where(ok).sum(axis=1))
        out["value"][g], out["cap"][g] = t["value"][c].sum(axis=1, min_count=1), cap[c].sum(axis=1, min_count=1)
    return {k: pd.DataFrame(v) for k, v in out.items()}


def yahoo(symbol: str) -> pd.Series:
    """macro_extra/yahoo 의 조정 종가. 0 이하(2020-04-20 원유 선물)는 뺍니다."""
    rows = json.loads((EXTRA / "yahoo" / f"{symbol}.json").read_text(encoding="utf-8"))["rows"]
    s = pd.Series({pd.Timestamp(r["date"]): r["adj_close"] for r in rows}, dtype=float).dropna()
    return s[s > 0]


def factor_levels() -> pd.DataFrame:
    """일별 변수의 수준값(각 시장의 현지 날짜). 가격은 로그, 금리는 %p 그대로입니다. rel 은 S&P 500 과의 로그 차이입니다."""
    spx = np.log(yahoo("_GSPC"))
    s: dict[str, pd.Series] = {}
    for k, (_, _, src, mode) in FACTORS.items():
        kind, name = src.split(":", 1)
        if kind == "y":
            v = pd.concat([np.log(yahoo(x)).diff() for x in name.split("+")], axis=1).mean(axis=1).cumsum()
        elif kind == "m":
            v = np.log(read_market(name + ".json")["adj_close"].dropna())
        elif kind == "f":
            v = read_fred(name).dropna()
            v = np.log(v) if mode == "log" else v
        elif kind == "k":
            v = np.log(named_close("drv_idx", "IDX_NM", name, "CLSPRC_IDX"))
        else:
            v = named_close("bond_idx", "BND_IDX_GRP_NM", name, "BND_IDX_AVG_YD")
        s[k] = (v - spx.reindex(v.index)).dropna() if mode == "rel" else v.dropna()
    s["ewy"], s["vkospi"] = np.log(read_market("EWY.json")["adj_close"].dropna()), np.log(
        fix_vkospi(named_close("drv_idx", "IDX_NM", "코스피 200 변동성지수", "CLSPRC_IDX"))[0].dropna())
    return pd.DataFrame(s).sort_index().loc["2015-12-01":]


def monthly_levels() -> pd.DataFrame:
    """한국 월별 지표의 수준값(월말 날짜). OECD 자료가 끝난 뒤는 한국은행 값을 겹치는 달의 비율(비율 지표는 차이)로 맞춰 잇습니다."""
    out = {}
    for k, (_, _, f, code, ecos, mode, _) in MONTHLY.items():
        docs = json.loads((EXTRA / "dbnomics" / f"{f}.json").read_text(encoding="utf-8"))["series"]["docs"]
        d = next(x for x in docs if x["series_code"] == code)
        s = pd.Series({pd.Period(p, "M"): v for p, v in zip(d["period"], d["value"]) if v not in (None, "NA")}, dtype=float).sort_index()
        if ecos:
            rows = json.loads((EXTRA / "ecos" / f"{ecos}.json").read_text(encoding="utf-8"))["StatisticSearch"]["row"]
            e = pd.Series({pd.Period(f"{r['TIME'][:4]}-{r['TIME'][4:]}", "M"): float(r["DATA_VALUE"]) for r in rows})
            both = s.index.intersection(e.index)
            e = e + (s[both] - e[both]).mean() if mode == "diff12" else e * (s[both] / e[both]).mean()
            s = pd.concat([s, e[e.index > s.index[-1]]])
        out[k] = s
    d = pd.DataFrame(out).sort_index().loc["2014-12":]
    d.index = d.index.to_timestamp("M").normalize()
    return d


def snapshots(prefix: str) -> dict[pd.Timestamp, pd.DataFrame]:
    """krx_web 의 '특정일 전 종목' JSON 을 날짜별로 읽습니다."""
    out = {}
    for p in KRX_WEB_DIR.rglob(f"{prefix}_*.json"):
        m = re.search(r"_(\d{8})$", p.stem)
        rows = next(v for v in json.loads(p.read_text(encoding="utf-8")).values() if isinstance(v, list))
        out[pd.Timestamp(m.group(1))] = pd.DataFrame(rows)
    return dict(sorted(out.items()))


def foreign_flow(cap: pd.DataFrame) -> pd.DataFrame:
    """외국인 보유 비율의 변화 × 시가총액으로 추정한 묶음별 순매수(원). 2025년까지는 분기, 2026년은 월 단위입니다.

    보유 주식 수를 상장 주식 수로 나눈 비율을 쓰므로 액면분할의 영향이 없습니다.
    """
    rate = {}
    for mk in ("kospi", "kosdaq"):
        for day, d in snapshots(f"foreign_holding_stock_{mk}").items():
            q = pd.Series((to_num(d["FORN_HD_QTY"]) / to_num(d["LIST_SHRS"])).to_numpy(), index=d["ISU_SRT_CD"])
            rate.setdefault(day, []).append(q)
    r = pd.DataFrame({k: pd.concat(v) for k, v in rate.items()}).T.sort_index()
    # '코스피 전체'는 같은 기간 공식 순매수와 맞는지 확인하는 용도입니다.
    c = cap.reindex(r.index, method="ffill")
    both = r.columns.intersection(c.columns)
    f = r[both].diff() * (c[both] + c[both].shift(1)) / 2
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    codes = sorted({c for _, v in GROUPS.values() for c in v.split()})
    t = stock_tables(codes)
    missing = [c for c in codes if c not in t["chg_rate"]]
    g = group_tables(t)
    for k, v in g.items():
        v.to_parquet(OUT / f"group_{k}.parquet")
    pd.DataFrame([{"group": k, "big": b, "code": c, "name": t["name"].get(c, ""), "start": t["chg_rate"][c].first_valid_index() if c in t["chg_rate"] else None,
                   "cap_last": t["mktcap"][c].iloc[-1] if c in t["mktcap"] else np.nan}
                  for k, (b, v) in GROUPS.items() for c in v.split()]).to_csv(OUT / "groups.csv", index=False, encoding="utf-8-sig")
    factor_levels().to_parquet(OUT / "factors_daily.parquet")
    monthly_levels().to_csv(OUT / "korea_monthly.csv", encoding="utf-8-sig", index_label="month")
    f = foreign_flow(t["mktcap"])
    pd.DataFrame({k: f[[c for c in v.split() if c in f]].sum(axis=1, min_count=1) for k, (_, v) in GROUPS.items()}).to_csv(
        OUT / "foreign_flow.csv", encoding="utf-8-sig", index_label="date")
    print(f"저장: {OUT} (묶음 {len(GROUPS)}개, 종목 {len(codes)}개, 없는 종목 {missing})")
    print(g["ret"].agg(["count", "std"]).T.assign(start=g["ret"].apply(lambda s: f"{s.first_valid_index():%Y-%m-%d}")).to_string())


if __name__ == "__main__":
    main()
