"""KRX 원본 데이터 7종을 살펴보고(EDA), 결과를 한 장짜리 웹 페이지로 만듭니다.

- 입력: raw/krx/ (KRX Open API), raw/krx_web/ (KRX 정보데이터시스템 JSON)
- 출력 1: processed/kospi_daily_2016_2026.csv  KOSPI 하루 단위 표 (예측 모델·export_forecast.py 가 읽음)
         파일이 없으면 원본에서 만들어 저장하고, 있으면 그대로 읽습니다. 원본 자료가 늘었으면 --rebuild 로 다시 만듭니다.
- 출력 2: docs/eda/krx_eda.html (화면 모양은 레포의 DESIGN.md 를 따릅니다. 틀은 eda_krx7_template.html)

실행: python backend/eda_krx7.py [--rebuild] [--table-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import BACKEND_DIR, PROCESSED_DIR
from market_features import (FEATURES, INVESTOR_COLS, KRX_WEB_DIR, add_features, build_daily_table, read_krx_csv,
                             read_web_json, to_num)

START, END = "20160101", "20261211"  # 분석 자료의 끝 (2026-12-11 까지 포함)
DAILY_CSV = PROCESSED_DIR / "kospi_daily_2016_2026.csv"
EARNINGS_JSON = PROCESSED_DIR / "dart_earnings.json"  # dart_earnings.py 가 만듭니다
OUT_HTML = BACKEND_DIR.parent / "docs" / "eda" / "krx_eda.html"
TEMPLATE = BACKEND_DIR / "eda_krx7_template.html"

# 7종 원본: (이름, 출처, 원본 파일, 대표 열)
SOURCES = [
    ("KOSPI 지수 일별 시세", "KRX Open API", "kospi_idx_*.csv", "close"),
    ("KOSDAQ 지수 일별 시세", "KRX Open API", "kosdaq_idx_*.csv", "kosdaq_close"),
    ("KOSPI 종목별 일별 시세", "KRX Open API", "kospi_stk_*.csv", "adv_ratio"),
    ("투자자별 순매수 금액", "KRX 정보데이터시스템", "investor_daily_kospi_net_value_*.json", "foreign_net"),
    ("지수 PER·PBR·배당수익률", "KRX 정보데이터시스템", "index_valuation_daily_kospi_*.json", "per"),
    ("외국인 보유 비중", "KRX 정보데이터시스템", "foreign_holding_daily_kospi_*.json", "foreign_hold"),
    ("공매도 거래대금", "KRX 정보데이터시스템", "short_investor_daily_kospi_value_*.json", "short_value"),
]


def save_daily() -> pd.DataFrame:
    """원본에서 KOSPI 하루 단위 표를 만들어 DAILY_CSV 에 저장하고 돌려줍니다."""
    d = add_features(build_daily_table(START, END))
    d.index = pd.to_datetime(d.index)
    d.index.name = "date"
    DAILY_CSV.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(DAILY_CSV, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(f"저장: {DAILY_CSV} ({len(d)}일, {d.index.min():%Y-%m-%d} ~ {d.index.max():%Y-%m-%d})")
    return d


def load_daily(rebuild: bool = False) -> pd.DataFrame:
    """하루 단위 표를 읽습니다. 저장된 파일이 없거나 rebuild 이면 원본에서 만들어 저장합니다."""
    if DAILY_CSV.exists() and not rebuild:
        return pd.read_csv(DAILY_CSV, parse_dates=["date"]).set_index("date")
    return save_daily()


def vals(s: pd.Series, dec: int = 2) -> list[float | None]:
    """숫자 열을 JSON 에 넣을 목록으로 바꿉니다. 빈 값은 None 이 됩니다."""
    return [None if pd.isna(v) else round(float(v), dec) for v in s]


def num(v: float, dec: int = 0) -> str:
    """천 단위 쉼표를 넣은 숫자 글자."""
    return f"{v:,.{dec}f}"


def signed(v: float, dec: int = 1, unit: str = "%") -> str:
    """부호를 붙인 숫자 글자 (+12.3%)."""
    return f"{v:+,.{dec}f}{unit}".replace("-", "−")


def ymd(ts: pd.Timestamp) -> str:
    """날짜를 '2026년 6월 22일' 처럼 적습니다."""
    return f"{ts.year}년 {ts.month}월 {ts.day}일"


def low_months(s: pd.Series, limit: float) -> str:
    """월평균이 limit 보다 낮은 달이 이어진 구간을 '2020년 4월~2021년 4월' 처럼 적습니다."""
    m = s.resample("MS").mean().dropna()
    low = m < limit
    runs, start, prev = [], None, None
    for ts, flag in low.items():
        if flag and start is None:
            start = ts
        if not flag and start is not None:
            runs.append((start, prev))
            start = None
        prev = ts
    if start is not None:
        runs.append((start, prev))
    return ", ".join(f"{a.year}년 {a.month}월~{b.year}년 {b.month}월" for a, b in runs if (b - a).days > 60)


def stat(value: str, label: str) -> str:
    """큰 숫자 카드 하나."""
    import re

    plain = re.sub(r"<[^>]+>", "", str(value))
    cls = "stat-num long" if len(plain) > 9 else "stat-num"   # 긴 글자는 작게 써서 카드 밖으로 나가지 않게 합니다
    return f'<div class="stat"><div class="{cls}">{value}</div><div class="stat-label">{label}</div></div>'


def fig(chart_id: str, title: str, note: str, wide: bool = False) -> str:
    """차트 카드 하나. 실제 그림은 페이지의 스크립트가 그립니다."""
    cls = "fig wide" if wide else "fig"
    return (f'<figure class="{cls}"><figcaption><span class="fig-title">{title}</span>'
            f'<span class="fig-note">{note}</span></figcaption><div class="chart" data-chart="{chart_id}"></div></figure>')


def tile(anchor: str, tone: str, no: str, title: str, tagline: str, stats: list[str], findings: list[str],
         figs: list[str]) -> str:
    """데이터 한 종류를 다루는 화면 한 칸."""
    items = "".join(f"<li>{f}</li>" for f in findings)
    return (f'<section class="tile {tone}" id="{anchor}"><div class="inner">'
            f'<p class="eyebrow">{no}</p><h2>{title}</h2><p class="lead">{tagline}</p>'
            f'<div class="stats">{"".join(stats)}</div><ul class="findings">{items}</ul>'
            f'<div class="figs">{"".join(figs)}</div></div></section>')


IDX_COLS = {
    "BAS_DD": "기준일 (YYYYMMDD)", "IDX_CLSS": "지수 계열", "IDX_NM": "지수 이름", "CLSPRC_IDX": "종가",
    "CMPPREVDD_IDX": "전일 대비 (포인트)", "FLUC_RT": "등락률 (%)", "OPNPRC_IDX": "시가", "HGPRC_IDX": "고가",
    "LWPRC_IDX": "저가", "ACC_TRDVOL": "거래량 (주)", "ACC_TRDVAL": "거래대금 (원)", "MKTCAP": "시가총액 (원)",
}
STK_COLS = {
    "BAS_DD": "기준일 (YYYYMMDD)", "ISU_CD": "종목코드", "ISU_NM": "종목 이름", "MKT_NM": "시장", "SECT_TP_NM": "소속부",
    "TDD_CLSPRC": "종가 (원)", "CMPPREVDD_PRC": "전일 대비 (원)", "FLUC_RT": "등락률 (%)", "TDD_OPNPRC": "시가 (원)",
    "TDD_HGPRC": "고가 (원)", "TDD_LWPRC": "저가 (원)", "ACC_TRDVOL": "거래량 (주)", "ACC_TRDVAL": "거래대금 (원)",
    "MKTCAP": "시가총액 (원)", "LIST_SHRS": "상장주식수 (주)",
}
INVESTOR_MEAN = {"TRD_DD": "거래일", **{k: f"{v} 순매수 (원)" for k, v in INVESTOR_COLS.items()}, "TRDVAL_TOT": "전체 합계 (항상 0)"}
VALUATION_COLS = {
    "TRD_DD": "거래일", "CLSPRC_IDX": "지수 종가", "FLUC_TP_CD": "등락 구분 (1 상승, 2 하락)", "PRV_DD_CMPR": "전일 대비 (포인트)",
    "FLUC_RT": "등락률 (%)", "WT_PER": "PER (배)", "WT_STKPRC_NETASST_RTO": "PBR (배)", "DIV_YD": "배당수익률 (%)",
}
FOREIGN_COLS = {
    "TRD_DD": "거래일", "MKTCAP": "전체 시가총액 (원)", "FORN_HD_MKTCAP": "외국인 보유 시가총액 (원)",
    "MKTCAP_RTO": "시가총액 기준 보유 비중 (%)", "LIST_SHRS": "상장주식수 (주)", "FORN_HD_SHRS": "외국인 보유 주식수 (주)",
    "LIST_SHRS_RTO": "주식수 기준 보유 비중 (%)",
}
SHORT_COLS = {
    "TRD_DD": "거래일", "STR_CONST_VAL1": "기관 공매도 거래대금 (원)", "STR_CONST_VAL2": "개인 공매도 거래대금 (원)",
    "STR_CONST_VAL3": "외국인 공매도 거래대금 (원)", "STR_CONST_VAL4": "기타 공매도 거래대금 (원)",
    "STR_CONST_VAL5": "공매도 거래대금 합계 (원)",
}
# (번호, 이름, 원본 파일, 형식, 열 사전, 분석에 쓴 열)
SCHEMAS = [
    ("01", "KOSPI 지수 일별 시세", "kospi_idx", "csv", IDX_COLS,
     {"BAS_DD", "IDX_NM", "CLSPRC_IDX", "OPNPRC_IDX", "HGPRC_IDX", "LWPRC_IDX", "ACC_TRDVOL", "ACC_TRDVAL", "MKTCAP"}),
    ("02", "KOSDAQ 지수 일별 시세", "kosdaq_idx", "csv", IDX_COLS, {"BAS_DD", "IDX_NM", "CLSPRC_IDX"}),
    ("03", "KOSPI 종목별 일별 시세", "kospi_stk", "csv", STK_COLS, {"BAS_DD", "ISU_CD", "FLUC_RT", "MKTCAP", "ACC_TRDVAL"}),
    ("04", "투자자별 순매수 금액", "investor_daily_kospi_net_value", "json", INVESTOR_MEAN,
     {"TRD_DD", *INVESTOR_COLS} - {"TRDVAL8"}),
    ("05", "지수 PER·PBR·배당수익률", "index_valuation_daily_kospi", "json", VALUATION_COLS,
     {"TRD_DD", "WT_PER", "WT_STKPRC_NETASST_RTO", "DIV_YD"}),
    ("06", "외국인 보유 비중", "foreign_holding_daily_kospi", "json", FOREIGN_COLS, {"TRD_DD", "MKTCAP_RTO"}),
    ("07", "공매도 거래대금", "short_investor_daily_kospi_value", "json", SHORT_COLS, {"TRD_DD", "STR_CONST_VAL5"}),
]


def schema_card(no: str, title: str, name: str, kind: str, cols: dict[str, str], used: set[str]) -> str:
    """원본 한 종류의 열 목록과 실제 값 예시 2행을 카드 하나로 만듭니다."""
    if kind == "csv":
        raw = read_krx_csv(name, "20261101", END)
        last = raw[raw["BAS_DD"] == raw["BAS_DD"].max()]
        key = "IDX_NM" if "IDX_NM" in raw else "ISU_NM"
        if key == "IDX_NM":
            picks = ["코스피", "전기전자"] if name == "kospi_idx" else ["코스닥", "코스닥 150"]
            rows = [last[last[key].str.strip() == n].iloc[0] for n in picks]
        else:
            rows = [r for _, r in last.assign(cap=to_num(last["MKTCAP"])).nlargest(2, "cap").iterrows()]
        unit = "지수" if key == "IDX_NM" else "종목"
        shape = f"하루에 {len(last):,}행 ({unit} 1개가 1행)"
        files = f"{name}_*.csv"
        heads = [str(r[key]).strip() for r in rows]
    else:
        raw = read_web_json(name).drop_duplicates("TRD_DD").sort_values("TRD_DD")
        rows = [raw.iloc[-1], raw.iloc[-2]]
        shape = "하루에 1행"
        files = f"{name}_*.json"
        heads = [str(r["TRD_DD"]) for r in rows]

    def show(v: object) -> str:
        return "(빈 값)" if pd.isna(v) or str(v).strip() == "" else str(v).strip()

    body = "".join(
        f"<tr><td><code>{c}</code></td><td class='mean'>{cols.get(c, '')}</td><td class='use'>{'●' if c in used else ''}</td>"
        f"<td class='ex r'>{show(rows[0][c])}</td><td class='ex r'>{show(rows[1][c])}</td></tr>" for c in raw.columns if c in cols)
    return (f'<div class="card schema"><span class="fig-title">{no} · {title}</span>'
            f'<div class="meta"><span>원본 파일 <code>{files}</code></span><span>{shape}</span><span>열 {len(cols)}개</span></div>'
            f'<div class="scroll"><table><thead><tr><th>열 이름</th><th>뜻</th><th>사용</th>'
            f'<th class="r">예시 1 ({heads[0]})</th><th class="r">예시 2 ({heads[1]})</th></tr></thead><tbody>{body}</tbody></table></div></div>')


def schema_tile() -> str:
    """7종 원본이 각각 어떤 열을 갖고 있는지 보여 주는 칸."""
    cards = "".join(schema_card(*spec) for spec in SCHEMAS)
    return ('<section class="tile light" id="schema"><div class="inner"><p class="eyebrow">데이터 구성</p>'
            '<h2>각 데이터에 무엇이 들어 있나</h2><p class="lead">원본 7종의 열 목록과 실제 값 예시입니다.</p>'
            '<ul class="findings">'
            '<li>Open API 자료(01~03)는 CSV 파일이고, 하루에 지수나 종목 수만큼 행이 있습니다.</li>'
            '<li>정보데이터시스템 자료(04~07)는 JSON 파일이고, 하루에 1행입니다. 숫자에 쉼표가 들어 있어 읽을 때 지웁니다.</li>'
            '<li>"사용" 열에 ●가 있는 열만 이 페이지의 분석과 모델 입력 변수에 썼습니다.</li>'
            f'</ul><div class="figs">{cards}</div></div></section>')


def read_snapshot(prefix: str, date: str) -> pd.DataFrame:
    """raw/krx_web 에서 {prefix}_{날짜}.json 한 개를 찾아 표로 읽습니다."""
    paths = sorted(KRX_WEB_DIR.rglob(f"{prefix}_{date}.json"))
    if not paths:
        raise FileNotFoundError(f"{KRX_WEB_DIR} 에 {prefix}_{date}.json 이 없습니다.")
    body = json.loads(paths[0].read_text(encoding="utf-8"))
    rows = next(v for v in body.values() if isinstance(v, list))
    return pd.DataFrame(rows)


def sector_table(date: str) -> tuple[pd.DataFrame, pd.Series]:
    """섹터별 기업 수, 시가총액, KRX 업종지수 PER·PBR 을 한 표로 만듭니다. (섹터 표, KOSPI 전체 값) 을 돌려줍니다."""
    stk = read_snapshot("sector_kospi", date)
    stk["cap"] = to_num(stk["MKTCAP"]) / 1e12
    stk["is_common"] = stk["ISU_SRT_CD"].str[-1] == "0"  # 끝자리가 0 이면 보통주
    idx = read_snapshot("index_valuation_all_kospi", date)
    idx["sector"] = idx["IDX_NM"].str.strip().replace({"전기전자": "전기·전자"})
    idx["per"], idx["pbr"] = to_num(idx["WT_PER"]), to_num(idx["WT_STKPRC_NETASST_RTO"])
    idx = idx.drop_duplicates("sector").set_index("sector")
    out = stk.groupby("IDX_IND_NM").agg(firms=("is_common", "sum"), issues=("cap", "size"), cap=("cap", "sum"))
    out["share"] = out["cap"] / out["cap"].sum() * 100
    out = out.join(idx[["per", "pbr"]]).sort_values("firms", ascending=False)
    return out, idx.loc["코스피", ["per", "pbr"]]


def sector_tile(charts: dict[str, dict], date: str) -> str:
    """섹터별 현황 칸을 만들고, 차트 데이터를 charts 에 넣습니다."""
    sec, total = sector_table(date)
    day = pd.Timestamp(date)

    def hbar(col: str, lim: float, dec: int, unit: str, tip: str, ref: float | None = None) -> dict:
        ordered = sec[col].sort_values(ascending=False, na_position="last")
        spec = {"type": "hbar", "pos": True, "cats": list(ordered.index), "v": vals(ordered, dec), "lim": lim,
                "dec": dec, "vdec": dec, "tdec": 0, "unit": unit, "tip": tip}
        if ref is not None:
            spec["ref"] = round(float(ref), 2)
        return spec

    charts["sec_firms"] = hbar("firms", 120, 0, "개", "기업 수")
    charts["sec_share"] = hbar("share", 60, 1, "%", "시가총액 비중")
    charts["sec_per"] = hbar("per", 40, 2, "배", "PER", total["per"])
    charts["sec_pbr"] = hbar("pbr", 4, 2, "배", "PBR", total["pbr"])

    def cell(v: float, dec: int) -> str:
        return "–" if pd.isna(v) else num(v, dec)

    rows = "".join(
        f"<tr><td class='name'>{name}</td><td class='r'>{int(r.firms)}</td><td class='r'>{int(r.issues)}</td>"
        f"<td class='r'>{num(r.cap, 1)}</td><td class='r'>{r.share:.1f}%</td>"
        f"<td class='r'>{cell(r.per, 2)}</td><td class='r'>{cell(r.pbr, 2)}</td></tr>" for name, r in sec.iterrows())
    rows += (f"<tr><td class='name'>KOSPI 전체</td><td class='r'>{int(sec.firms.sum())}</td><td class='r'>{int(sec.issues.sum())}</td>"
             f"<td class='r'>{num(sec.cap.sum(), 1)}</td><td class='r'>100.0%</td>"
             f"<td class='r'>{total['per']:.2f}</td><td class='r'>{total['pbr']:.2f}</td></tr>")
    table = ('<div class="card table-card in-figs"><table><thead><tr><th>섹터</th><th class="r">기업 수</th>'
             '<th class="r">종목 수(우선주 포함)</th><th class="r">시가총액(조 원)</th><th class="r">비중</th>'
             f'<th class="r">PER</th><th class="r">PBR</th></tr></thead><tbody>{rows}</tbody></table></div>')

    top = sec["share"].idxmax()
    per_ok = sec["per"].dropna()
    per_usual = per_ok[per_ok < 100]
    odd = per_ok[per_ok >= 100]
    no_index = sec.index[sec["per"].isna() & sec["pbr"].isna()]
    low_pbr = int((sec["pbr"] < 1).sum())
    odd_note = (f" {', '.join(odd.index)}의 PER({', '.join(num(v, 1) for v in odd)}배)은 섹터 전체 이익이 0에 가까워서 나온 값이라 "
                "의미를 두기 어렵습니다. 차트에서는 막대를 끝에서 잘랐습니다.") if len(odd) else ""
    return tile(
        "sector", "parchment", "추가 · KRX 정보데이터시스템", "섹터별 기업 수와 PER·PBR",
        f"{ymd(day)} 기준, KOSPI {len(sec)}개 섹터를 나눠 봤습니다.",
        [stat(f"{len(sec)}개", "섹터 수"),
         stat(f"{int(sec.firms.sum())}개", f"기업 수 (우선주 포함 {int(sec.issues.sum())}종목)"),
         stat(f"{sec.loc[top, 'share']:.1f}%", f"시가총액 비중이 가장 큰 섹터 ({top})"),
         stat(f"{total['per']:.2f}배 · {total['pbr']:.2f}배", "KOSPI 전체 PER · PBR")],
        [f"기업 수가 가장 많은 섹터는 {sec.index[0]}({int(sec.firms.iloc[0])}개)이지만, 시가총액은 {top} 한 섹터가 {sec.loc[top, 'share']:.1f}%를 차지합니다.",
         f"PER이 가장 높은 섹터는 {per_usual.idxmax()}({per_usual.max():.1f}배), 가장 낮은 섹터는 {per_usual.idxmin()}({per_usual.min():.1f}배)입니다.{odd_note}",
         f"PBR이 1배보다 낮은 섹터가 {low_pbr}개입니다. 가장 높은 섹터는 {sec['pbr'].idxmax()}({sec['pbr'].max():.2f}배)입니다.",
         "여기서 PER·PBR은 종목별 값의 단순 평균이 아닙니다. 섹터 전체 시가총액을 섹터 전체 이익(또는 자본)으로 나눈 값이라, 큰 기업의 영향이 큽니다.",
         f"빈칸(–)은 KRX가 값을 내지 않은 곳입니다. 섹터 전체가 적자이면 PER이 비고, {', '.join(no_index)}은 해당 업종지수가 없어 둘 다 비어 있습니다."],
        [fig("sec_firms", "섹터별 기업 수", "보통주 기준"),
         fig("sec_share", "섹터별 시가총액 비중", "KOSPI 전체 대비, 우선주 포함"),
         fig("sec_per", "섹터별 PER", "점선은 KOSPI 전체. 40배를 넘는 막대는 끝에서 자름"),
         fig("sec_pbr", "섹터별 PBR", "점선은 KOSPI 전체"),
         table],
    )


def earnings_tile(charts: dict[str, dict]) -> str:
    """OpenDART 재무 수치로 본 기업 이익 칸. 집계 파일이 없으면 빈 글자를 돌려줍니다."""
    if not EARNINGS_JSON.exists():
        return ""
    e = json.loads(EARNINGS_JSON.read_text(encoding="utf-8"))
    periods = [f"{p[2:4]}.{p[5:]}" for p in e["periods"]]            # '2026-09' -> '26.09'
    y, dc, lag, mk = e["yoy"], e["decomposition"], e["lag"], e["market"]
    i_prev = e["periods"].index(y["prev"])
    grew = y["last_total"] - y["prev_total"]
    two = sum(v for _, v in y["top"][:2])
    charts["earn_total"] = {"type": "bar", "cats": periods, "v": [round(v, 1) for v in e["total"]], "dec": 0, "unit": "조"}
    charts["earn_top10"] = {"type": "bar", "cats": periods, "v": [round(v, 1) for v in e["top10_share"]], "dec": 0, "unit": "%"}
    charts["earn_loss"] = {"type": "bar", "cats": periods, "v": [round(v, 1) for v in e["loss_share"]], "dec": 0, "unit": "%"}
    movers = y["top"] + y["bottom"]
    lim = float(np.ceil(max(abs(v) for _, v in movers) / 50) * 50)
    charts["earn_movers"] = {"type": "hbar", "cats": [n for n, _ in movers], "v": [round(v, 1) for _, v in movers], "lim": lim,
                             "dec": 0, "vdec": 1, "tdec": 0, "unit": "조", "tip": "최근 1년 순이익의 1년 전 대비 변화"}
    share = [(n, v / e["sector_total"] * 100) for n, v in e["sector"]]
    charts["earn_sector"] = {"type": "hbar", "pos": True, "cats": [n for n, _ in share], "v": [round(v, 1) for _, v in share],
                             "lim": float(np.ceil(share[0][1] / 20) * 20), "dec": 0, "vdec": 1, "tdec": 0, "unit": "%", "tip": "순이익 비중"}
    charts["earn_lag"] = {"type": "bar", "dense": True, "cats": [f"{d}" for d in lag["days"]], "v": lag["count"], "dec": 0, "unit": "건",
                          "tick_every": 5, "tips": [f"기말 후 {d}일" + (" 이전" if d == lag["days"][0] else " 이후" if d == lag["days"][-1] else "")
                                                    for d in lag["days"]]}
    findings = [
        f"같은 회사 {e['n_panel']:,}개의 최근 1년 순이익 합계는 1년 사이 {y['prev_total']:.0f}조 원에서 {y['last_total']:.0f}조 원이 됐습니다. "
        f"늘어난 {grew:.0f}조 원 가운데 {two:.0f}조 원이 {y['top'][0][0]}({signed(y['top'][0][1], 0, '조')})와 "
        f"{y['top'][1][0]}({signed(y['top'][1][1], 0, '조')}) 두 회사에서 나왔습니다.",
        f"상위 10개 회사가 전체 순이익에서 차지하는 비중은 {e['top10_share'][0]:.0f}%에서 {e['top10_share'][-1]:.0f}%로 커졌습니다. "
        "03번에서 본 시가총액 쏠림과 같은 방향입니다.",
        f"순이익이 1년 전보다 늘어난 회사는 {y['up_share']:.0f}%뿐이고, 적자 회사 비율은 내내 {min(e['loss_share']):.0f}~{max(e['loss_share']):.0f}%입니다. "
        f"시장별 적자 회사 비율은 KOSPI {mk['KOSPI']['loss']:.0f}%, KOSDAQ {mk['KOSDAQ']['loss']:.0f}%입니다.",
        f"분기·반기보고서의 {lag['near_share']:.0f}%가 기말 후 43~47일 사이에 접수됩니다(마감은 45일). 1년에 몇 번, 새 재무 정보가 며칠 사이에 한꺼번에 나온다는 뜻입니다.",
        "지주회사의 순이익에는 자회사 이익이 겹쳐 들어갑니다(예: SK스퀘어와 SK하이닉스). 그래서 합계는 실제보다 크게 나오고, 흐름을 보는 용도로만 씁니다.",
        f"단위를 잘못 적은 것으로 보이는 공시 {len(e['flagged'])}건({', '.join(sorted({x['name'] for x in e['flagged']}))})은 뺐습니다. "
        "자기자본이 시가총액의 200배를 넘게 적힌 경우입니다. 12월 결산 회사만 봤고, 재무 자료는 2023년 사업보고서부터 있습니다.",
    ]
    stats = [stat(f"{y['prev_total']:.0f} → {y['last_total']:.0f}조", f"최근 1년 순이익 합계 ({periods[i_prev]} → {periods[-1]}, 같은 회사 {e['n_panel']:,}개)"),
             stat(f"{two / grew * 100:.0f}%", f"늘어난 이익 중 {y['top'][0][0]}·{y['top'][1][0]}의 몫"),
             stat(f"{e['top10_share'][0]:.0f} → {e['top10_share'][-1]:.0f}%", f"상위 10개 회사의 순이익 비중 ({periods[0]} → {periods[-1]})"),
             stat(f"{e['loss_share'][-1]:.0f}%", f"적자 회사 비율 ({periods[-1]})")]
    if dc:
        d0, d1 = pd.Timestamp(dc["d0"]), pd.Timestamp(dc["d1"])
        findings.insert(1, (
            f"같은 기간 주가보다 이익이 더 빨리 늘었습니다. {ymd(d0)}부터 {ymd(d1)}까지 {dc['n']:,}개 회사의 시가총액 합계는 {dc['mcap1'] / dc['mcap0']:.2f}배"
            f"({dc['mcap0']:,.0f}조 → {dc['mcap1']:,.0f}조 원), 그날 알 수 있던 최근 1년 순이익 합계는 {dc['ni1'] / dc['ni0']:.2f}배가 됐습니다. "
            f"시가총액을 순이익으로 나눈 값은 {dc['mcap0'] / dc['ni0']:.1f}배에서 {dc['mcap1'] / dc['ni1']:.1f}배로 내려갔습니다. 05번에서 PER이 낮아진 이유입니다."))
    return tile(
        "earnings", "light", "08 · OpenDART", "기업 이익",
        "지수가 오른 이유를 상장사의 순이익에서 찾아봤습니다. 모델 입력이 아니라 설명을 위한 자료입니다.",
        stats, findings,
        [fig("earn_total", "최근 1년 순이익 합계", f"같은 회사 {e['n_panel']:,}개, 단위 조 원. 가로축은 보고서 기준 시점(연.월)", wide=True),
         fig("earn_movers", "1년 사이 순이익이 크게 변한 회사", f"{periods[i_prev]} → {periods[-1]}, 늘어난 5곳과 줄어든 3곳"),
         fig("earn_sector", "업종별 순이익 비중", f"{periods[-1]} 기준, 한국표준산업분류"),
         fig("earn_top10", "상위 10개 회사의 순이익 비중", "전체 순이익 합계 대비, 단위 %", wide=True),
         fig("earn_loss", "적자 회사 비율", "최근 1년 순이익이 0보다 작은 회사, 단위 %", wide=True),
         fig("earn_lag", "분기·반기보고서가 접수된 날", "기말부터 접수일까지의 날짜 수. 양 끝 칸은 그 바깥을 포함", wide=True)],
    )


def build(d: pd.DataFrame | None = None) -> tuple[dict, str]:
    """차트 데이터와 본문 HTML 을 만듭니다. d 를 주지 않으면 하루 단위 표를 읽습니다."""
    d = load_daily() if d is None else d
    r = d["ret"].dropna()
    by_year = d.groupby(d.index.year)
    years = [str(y) for y in by_year.groups]
    charts: dict[str, dict] = {}

    # ---------- 1. KOSPI 지수 ----------
    close = d["close"]
    drawdown = close / close.cummax() - 1
    yr_kospi = (np.exp(by_year["ret"].sum()) - 1) * 100
    vol20 = d["ret"].rolling(20).std() * np.sqrt(252) * 100
    big = r.abs() > 0.03
    edges = np.arange(-6.0, 6.01, 0.5)
    clipped = (r * 100).clip(-5.99, 5.99)
    counts, _ = np.histogram(clipped, bins=edges)
    charts["kospi_close"] = {"type": "line", "log": True, "ticks": [1500, 2000, 3000, 4500, 6500, 9000], "dec": 0,
                             "series": [{"name": "KOSPI 종가", "role": "accent", "v": vals(close, 1)}]}
    charts["kospi_year"] = {"type": "bar", "cats": years, "v": vals(yr_kospi, 1), "dec": 1, "unit": "%", "sign": True}
    charts["kospi_hist"] = {
        "type": "bar", "dense": True, "cats": [f"{e:g}" for e in edges[:-1]], "v": [int(c) for c in counts],
        "dec": 0, "unit": "일", "tick_every": 4,
        "tips": [f"{a:+.1f}% ~ {b:+.1f}%" for a, b in zip(edges[:-1], edges[1:])],
    }
    charts["kospi_vol"] = {"type": "line", "dec": 1, "unit": "%",
                           "series": [{"name": "20일 변동성(연 환산)", "role": "accent", "v": vals(vol20, 1)}]}
    worst_year, best_year = yr_kospi.idxmin(), yr_kospi.idxmax()
    t1 = tile(
        "kospi", "dark", "01 · KRX Open API", "KOSPI 지수 일별 시세",
        "10년 동안 조용하다가, 2025~2026년에 크게 움직였습니다.",
        [stat(f"{num(close.iloc[0])} → {num(close.iloc[-1])}", f"{d.index[0].year}년 첫날 → {d.index[-1].year}년 {d.index[-1].month}월 말 종가"),
         stat(num(close.max()), f"최고 종가 ({ymd(close.idxmax())})"),
         stat(signed(drawdown.min() * 100), f"고점 대비 최대 낙폭 ({ymd(drawdown.idxmin())})"),
         stat(f"{int(big.sum())}일", f"하루 3% 넘게 움직인 날 (그중 2026년 {int(big[big.index.year == 2026].sum())}일)")],
        [f"가장 많이 오른 해는 {best_year}년({signed(yr_kospi[best_year])}), 가장 많이 내린 해는 {worst_year}년({signed(yr_kospi[worst_year])})입니다.",
         f"하루 수익률은 대부분 ±2% 안에 모여 있지만, 가끔 아주 큰 값이 나옵니다. 하루 최대 하락은 {signed(r.min() * 100)}({ymd(r.idxmin())}), 최대 상승은 {signed(r.max() * 100)}({ymd(r.idxmax())})입니다.",
         f"크게 움직인 다음 날도 크게 움직이는 경향이 있습니다(수익률 크기의 하루 뒤 상관 {r.abs().autocorr(1):.2f}). 방향은 이어지지 않습니다(상관 {signed(r.autocorr(1), 2, '')})."],
        [fig("kospi_close", "KOSPI 종가", "세로축은 로그 눈금 (같은 비율 변화가 같은 높이)", wide=True),
         fig("kospi_year", "연도별 수익률", "2026년은 11월 말까지"),
         fig("kospi_hist", "하루 수익률 분포", "0.5%p 간격, 양 끝 칸은 ±6% 밖을 포함"),
         fig("kospi_vol", "20일 변동성", "하루 수익률 표준편차를 1년 기준으로 환산", wide=True)],
    )

    # ---------- 2. KOSDAQ 지수 ----------
    kq = d["kosdaq_close"]
    yr_kq = (np.exp(by_year["kosdaq_ret"].sum()) - 1) * 100
    gap = yr_kq - yr_kospi
    charts["kq_index"] = {"type": "line", "dec": 0, "ref": 100, "series": [
        {"name": "KOSDAQ", "role": "accent", "v": vals(kq / kq.iloc[0] * 100, 1)},
        {"name": "KOSPI", "role": "ink", "v": vals(close / close.iloc[0] * 100, 1)}]}
    charts["kq_gap"] = {"type": "bar", "cats": years, "v": vals(gap, 1), "dec": 1, "unit": "%p", "sign": True}
    corr_kq = d["ret"].corr(d["kosdaq_ret"])
    t2 = tile(
        "kosdaq", "light", "02 · KRX Open API", "KOSDAQ 지수 일별 시세",
        "평소에는 KOSPI와 같이 움직이지만, 최근 2년은 따로 갔습니다.",
        [stat(f"{num(kq.iloc[0])} → {num(kq.iloc[-1])}", "첫날 → 마지막 날 종가"),
         stat(f"{corr_kq:.2f}", "KOSPI와 하루 수익률 상관"),
         stat(signed((kq.iloc[-1] / kq.iloc[0] - 1) * 100), "전체 기간 KOSDAQ 수익률"),
         stat(signed((close.iloc[-1] / close.iloc[0] - 1) * 100), "전체 기간 KOSPI 수익률")],
        [f"하루 단위로는 두 지수가 같은 방향으로 움직이는 날이 많습니다(상관 {corr_kq:.2f}).",
         f"그러나 한 해 단위로는 차이가 큽니다. 2025년에는 KOSDAQ 수익률이 KOSPI보다 {abs(gap[2025]):.1f}%p, 2026년에는 {abs(gap[2026]):.1f}%p 낮았습니다.",
         "두 지수의 차이는 대형주 중심 상승인지, 시장 전체 상승인지를 가르는 신호로 쓸 수 있습니다."],
        [fig("kq_index", "KOSDAQ과 KOSPI", "2016년 첫 거래일을 100으로 맞춘 값", wide=True),
         fig("kq_gap", "연도별 수익률 차이 (KOSDAQ − KOSPI)", "0보다 위면 KOSDAQ이 더 오른 해", wide=True)],
    )

    # ---------- 3. 종목별 시세 ----------
    top10 = d["top10_share"] * 100
    adv = d["adv_ratio"] * 100
    adv_counts, adv_edges = np.histogram(adv, bins=np.arange(0, 101, 5))
    up_days = d["ret"] > 0
    narrow = int((up_days & (d["adv_ratio"] < 0.5)).sum())
    charts["stk_top10"] = {"type": "line", "dec": 1, "unit": "%",
                           "series": [{"name": "상위 10종목 비중", "role": "accent", "v": vals(top10, 1)}]}
    charts["stk_adv"] = {"type": "bar", "dense": True, "cats": [f"{int(e)}" for e in adv_edges[:-1]],
                         "v": [int(c) for c in adv_counts], "dec": 0, "unit": "일", "tick_every": 2,
                         "tips": [f"오른 종목 {int(a)}~{int(b)}%" for a, b in zip(adv_edges[:-1], adv_edges[1:])]}
    charts["stk_disp"] = {"type": "line", "dec": 2, "unit": "%p", "series": [
        {"name": "종목 간 흩어짐(20일 평균)", "role": "accent", "v": vals(d["dispersion"].rolling(20).mean(), 2)}]}
    t3 = tile(
        "stocks", "dark", "03 · KRX Open API", "KOSPI 종목별 일별 시세",
        "지수는 올랐지만, 오른 종목은 절반이 안 되는 날이 많았습니다.",
        [stat(f"{int(d['n_stocks'].min())}~{int(d['n_stocks'].max())}개", "하루에 거래된 종목 수"),
         stat(f"{adv.mean():.1f}%", "하루 평균 오른 종목 비율"),
         stat(f"{top10.iloc[0]:.1f}% → {top10.iloc[-1]:.1f}%", "상위 10종목 시가총액 비중"),
         stat(f"{narrow}일", f"지수는 올랐는데 오른 종목이 절반 미만인 날 (오른 날 {int(up_days.sum()):,}일 중)")],
        [f"상위 10종목 비중은 {ymd(top10.idxmax())}에 {top10.max():.1f}%로 가장 높았습니다. 몇 종목이 지수를 끌고 간 정도가 크게 커졌습니다.",
         f"오른 종목 비율의 평균이 {adv.mean():.0f}%로 50%보다 낮습니다. 지수는 시가총액이 큰 종목의 영향을 크게 받기 때문입니다.",
         "이 원본에서 만든 변수는 3개입니다: 오른 종목 비율, 종목 간 수익률 흩어짐, 상위 10종목 비중 변화."],
        [fig("stk_top10", "상위 10종목 시가총액 비중", "KOSPI 전체 시가총액에서 차지하는 비율", wide=True),
         fig("stk_adv", "오른 종목 비율 분포", "5%p 간격, 날짜 수"),
         fig("stk_disp", "종목 간 수익률 흩어짐", "하루 등락률의 종목 간 표준편차, 20일 평균")],
    )

    # ---------- 4. 투자자별 순매수 ----------
    jo = 1e12
    inv = {"foreign_net": "외국인", "indiv_net": "개인", "inst_net": "기관"}
    yr_net = by_year[list(inv)].sum() / jo
    same_day = d[["foreign_net_r", "indiv_net_r", "inst_net_r"]].corrwith(d["ret"])
    charts["inv_cum"] = {"type": "line", "dec": 1, "unit": "조", "ref": 0, "series": [
        {"name": "외국인", "role": "accent", "v": vals(d["foreign_net"].cumsum() / jo, 1)},
        {"name": "개인", "role": "ink", "v": vals(d["indiv_net"].cumsum() / jo, 1)},
        {"name": "기관", "role": "muted", "v": vals(d["inst_net"].cumsum() / jo, 1)}]}
    for col, name in inv.items():
        charts[f"inv_{col}"] = {"type": "bar", "cats": years, "v": vals(yr_net[col], 1), "dec": 1, "unit": "조",
                                "sign": True, "h": 260, "short_cats": True}
    t4 = tile(
        "investor", "parchment", "04 · KRX 정보데이터시스템", "투자자별 순매수 금액",
        "외국인이 판 만큼 개인과 기관이 샀습니다. 2026년에 규모가 가장 컸습니다.",
        [stat(f"{signed(yr_net.loc[2026, 'foreign_net'], 1, '조')}", "2026년 외국인 순매수 (11월 말까지)"),
         stat(f"{signed(yr_net.loc[2026, 'indiv_net'], 1, '조')}", "2026년 개인 순매수"),
         stat(signed(same_day['foreign_net_r'], 2, ''), "외국인 순매수와 당일 수익률 상관"),
         stat(signed(same_day['indiv_net_r'], 2, ''), "개인 순매수와 당일 수익률 상관")],
        ["순매수는 '산 금액 − 판 금액'입니다. 세 주체의 합은 거의 0이 되므로, 한쪽이 팔면 다른 쪽이 삽니다.",
         f"같은 날 기준으로 외국인이 사는 날에는 지수가 오르고(상관 {signed(same_day['foreign_net_r'], 2, '')}), 개인이 사는 날에는 내리는 경향이 있습니다(상관 {signed(same_day['indiv_net_r'], 2, '')}).",
         "다만 이것은 같은 날의 관계입니다. 다음 날 수익률과의 관계는 아래 '변수와 이후 수익률'에서 따로 봅니다."],
        [fig("inv_cum", "누적 순매수", "2016년 첫 거래일부터 더한 값, 단위 조 원", wide=True),
         fig("inv_foreign_net", "외국인 연도별 순매수", "단위 조 원"),
         fig("inv_indiv_net", "개인 연도별 순매수", "단위 조 원"),
         fig("inv_inst_net", "기관 연도별 순매수", "단위 조 원", wide=True)],
    )

    # ---------- 5. PER·PBR·배당수익률 ----------
    per, pbr, dy = d["per"], d["pbr"], d["div_yield"]
    charts["val_per"] = {"type": "line", "dec": 2, "unit": "배", "ref": round(float(per.median()), 2),
                         "series": [{"name": "PER", "role": "accent", "v": vals(per)}]}
    charts["val_pbr"] = {"type": "line", "dec": 2, "unit": "배", "ref": 1,
                         "series": [{"name": "PBR", "role": "accent", "v": vals(pbr)}]}
    charts["val_dy"] = {"type": "line", "dec": 2, "unit": "%",
                        "series": [{"name": "배당수익률", "role": "accent", "v": vals(dy)}]}
    t5 = tile(
        "valuation", "dark", "05 · KRX 정보데이터시스템", "지수 PER·PBR·배당수익률",
        "주가가 이익과 자산에 비해 얼마나 비싼지를 보여 주는 값입니다.",
        [stat(f"{per.min():.1f}~{per.max():.1f}배", f"PER 범위 (중간값 {per.median():.1f}배)"),
         stat(f"{pbr.min():.2f}~{pbr.max():.2f}배", f"PBR 범위 (중간값 {pbr.median():.2f}배)"),
         stat(f"{dy.min():.2f}~{dy.max():.2f}%", "배당수익률 범위"),
         stat(f"{per.iloc[-1]:.1f}배", f"마지막 날 PER ({ymd(d.index[-1])})")],
        [f"PER은 {ymd(per.idxmax())}에 {per.max():.1f}배로 가장 높았고, {ymd(per.idxmin())}에 {per.min():.1f}배로 가장 낮았습니다.",
         f"PBR은 {ymd(pbr.idxmin())}에 {pbr.min():.2f}배로 가장 낮았고, 배당수익률은 {ymd(dy.idxmax())}에 {dy.max():.2f}%로 가장 높았습니다. 주가가 급락하면 두 값이 함께 움직입니다.",
         "PER은 주가뿐 아니라 이익이 바뀔 때도 움직입니다. 그래서 모델에는 PER 자체가 아니라 '최근 20일 평균 대비 PER'을 넣었습니다."],
        [fig("val_per", "KOSPI PER", "점선은 전체 기간 중간값", wide=True),
         fig("val_pbr", "KOSPI PBR", "점선은 1배 (주가 = 장부상 자산)"),
         fig("val_dy", "KOSPI 배당수익률", "단위 %")],
    )

    # ---------- 6. 외국인 보유 비중 ----------
    fh = d["foreign_hold"]
    fh_year_end = by_year["foreign_hold"].last()
    fh_chg = fh_year_end.diff()
    fh_chg.iloc[0] = fh_year_end.iloc[0] - fh.iloc[0]
    charts["fh_line"] = {"type": "line", "dec": 2, "unit": "%",
                         "series": [{"name": "외국인 보유 비중", "role": "accent", "v": vals(fh)}]}
    charts["fh_chg"] = {"type": "bar", "cats": years, "v": vals(fh_chg, 2), "dec": 2, "unit": "%p", "sign": True}
    t6 = tile(
        "foreign", "light", "06 · KRX 정보데이터시스템", "외국인 보유 비중",
        "KOSPI 시가총액 중 외국인이 가진 몫입니다. 천천히 움직입니다.",
        [stat(f"{fh.min():.1f}%", f"가장 낮았던 날 ({ymd(fh.idxmin())})"),
         stat(f"{fh.max():.1f}%", f"가장 높았던 날 ({ymd(fh.idxmax())})"),
         stat(f"{fh.iloc[-1]:.1f}%", f"마지막 날 ({ymd(d.index[-1])})"),
         stat(f"{d['foreign_hold_chg'].abs().median():.2f}%p", "하루 변화 크기의 중간값")],
        ["보유 비중은 외국인이 사고판 양뿐 아니라, 외국인이 많이 가진 종목의 주가가 오르내릴 때도 바뀝니다.",
         f"2026년에는 외국인이 크게 순매도했는데도 보유 비중은 한때 {fh.max():.1f}%까지 올랐습니다. 외국인 보유가 많은 대형주의 주가가 더 많이 올랐기 때문으로 보입니다(이 부분은 추정입니다).",
         "하루 변화가 아주 작아서, 모델에는 수준이 아니라 '하루 변화'를 넣었습니다."],
        [fig("fh_line", "외국인 보유 비중", "KOSPI 시가총액 대비", wide=True),
         fig("fh_chg", "연도별 변화", "연말 값의 전년 대비 차이, 2026년은 11월 말까지", wide=True)],
    )

    # ---------- 7. 공매도 거래대금 ----------
    sr = (d["short_r"] * 100).where(d["short_value"] > 0)
    first = sr.first_valid_index()
    i0 = int(d.index.get_loc(first))
    sr20 = sr.rolling(20, min_periods=5).mean()
    yr_short = sr.groupby(sr.index.year).mean().reindex(by_year.groups.keys())
    low_spans = low_months(sr, 1.0)
    charts["sh_line"] = {"type": "line", "dec": 2, "unit": "%", "from": i0,
                         "series": [{"name": "공매도 비중(20일 평균)", "role": "accent", "v": vals(sr20)}]}
    charts["sh_year"] = {"type": "bar", "cats": years, "v": vals(yr_short, 2), "dec": 2, "unit": "%"}
    t7 = tile(
        "short", "dark", "07 · KRX 정보데이터시스템", "공매도 거래대금",
        "전체 거래대금 중 공매도가 차지하는 비중입니다. 비어 있는 기간이 있습니다.",
        [stat(f"{sr.mean():.1f}%", "하루 평균 공매도 비중"),
         stat(f"{sr.max():.1f}%", f"가장 높았던 날 ({ymd(sr.idxmax())})"),
         stat(f"{ymd(first)}", "값이 시작되는 날"),
         stat(f"{int((~(d['short_value'] > 0)).sum())}일", "값이 없는 거래일 수")],
        [f"공매도 자료는 {ymd(first)}부터 있습니다. 그 전 기간은 비어 있어서, 공매도 변수를 쓰는 모델(Ridge, LightGBM)은 이 날 이후로만 학습했습니다.",
         f"월평균 비중이 1% 아래로 떨어진 기간이 있습니다: {low_spans}. 공매도가 제한된 시기로, 이 기간의 값은 다른 기간과 뜻이 다릅니다.",
         "그 밖의 기간에는 대체로 4~7% 사이에서 움직였습니다."],
        [fig("sh_line", "공매도 비중", "공매도 거래대금 ÷ 전체 거래대금, 20일 평균", wide=True),
         fig("sh_year", "연도별 평균 공매도 비중", "값이 있는 날만 평균", wide=True)],
    )

    # ---------- 변수와 이후 수익률 ----------
    feats = list(FEATURES)
    nxt1 = d["ret"].shift(-1)
    nxt20 = d["ret"].rolling(20).sum().shift(-20)
    c1, c20 = d[feats].corrwith(nxt1), d[feats].corrwith(nxt20)
    order = c20.sort_values(ascending=False).index
    labels = [FEATURES[f] for f in order]
    charts["rel_1"] = {"type": "hbar", "cats": labels, "v": vals(c1[order], 3), "dec": 3, "lim": 0.2}
    charts["rel_20"] = {"type": "hbar", "cats": labels, "v": vals(c20[order], 3), "dec": 3, "lim": 0.2}
    t8 = tile(
        "relation", "light", "종합", "변수와 이후 수익률",
        "7종에서 만든 15개 변수가 다음 수익률을 얼마나 설명하는지 봤습니다.",
        [stat(f"{c1.abs().max():.2f}", f"다음 날 수익률과 가장 큰 상관 ({FEATURES[c1.abs().idxmax()]})"),
         stat(f"{c20.abs().max():.2f}", f"이후 20일 수익률과 가장 큰 상관 ({FEATURES[c20.abs().idxmax()]})"),
         stat(f"{int((c1.abs() < 0.05).sum())}개", "다음 날 수익률과 상관이 0.05 미만인 변수 (15개 중)"),
         stat(f"{len(d):,}일", "분석한 거래일 수")],
        ["상관계수는 −1에서 +1 사이 값이고, 0에 가까우면 관계가 거의 없다는 뜻입니다.",
         f"다음 날 수익률과의 상관은 모든 변수가 ±{c1.abs().max():.2f} 안에 있습니다. 하루 뒤 방향을 맞히기 어렵다는 것을 보여 줍니다.",
         "이후 20일 수익률과는 몇 변수가 조금 더 큰 값을 보이지만, 20일 수익률은 날짜가 겹쳐서 계산되므로 실제보다 크게 보일 수 있습니다. 검증 결과는 예측 문서에 있습니다."],
        [fig("rel_1", "다음 날 수익률과의 상관", "막대가 길수록 관계가 큼"),
         fig("rel_20", "이후 20일 수익률과의 상관", "같은 순서로 정렬")],
    )

    # ---------- 개요 표 ----------
    rows = []
    for i, (name, source, files, col) in enumerate(SOURCES, 1):
        s = d[col] if col != "short_value" else d[col].where(d[col] > 0)
        a, b = s.first_valid_index(), s.last_valid_index()
        rows.append(f"<tr><td class='no'>{i:02d}</td><td><strong>{name}</strong><span class='file'>{files}</span></td>"
                    f"<td>{source}</td><td>{a:%Y-%m-%d} ~ {b:%Y-%m-%d}</td><td class='r'>{int(s.notna().sum()):,}일</td>"
                    f"<td class='r'>{int(s.isna().sum()):,}일</td></tr>")
    overview = (
        '<section class="tile parchment" id="overview"><div class="inner"><p class="eyebrow">개요</p>'
        '<h2>어떤 데이터를 봤나</h2><p class="lead">모델에 들어간 KRX 원본 7종입니다.</p>'
        '<div class="card table-card overview-table"><table><thead><tr><th></th><th>데이터</th><th>출처</th><th>기간</th>'
        '<th class="r">값이 있는 날</th><th class="r">빈 날</th></tr></thead><tbody>' + "".join(rows) +
        '</tbody></table></div><ul class="findings">'
        f'<li>분석 기간은 {ymd(d.index[0])}부터 {ymd(d.index[-1])}까지, 거래일 {len(d):,}일입니다.</li>'
        '<li>모든 값은 그날 장이 끝난 뒤에 알 수 있는 값입니다.</li>'
        '<li>3번(종목별 시세)은 종목 수가 많아, 하루 단위로 요약한 값(오른 종목 비율 등)으로 봤습니다.</li>'
        '<li>7종 외에 OpenDART 재무 수치로 본 기업 이익(08)을 덧붙였습니다. 모델에는 넣지 않았습니다.</li>'
        '</ul></div></section>')

    hero = (
        '<section class="tile light hero"><div class="inner"><h1>KRX 원본 데이터 7종</h1>'
        f'<p class="lead">KOSPI 예측 모델에 쓴 데이터를 {d.index[0].year}년부터 {d.index[-1].year}년 {d.index[-1].month}월까지 살펴봤습니다.</p>'
        '<p class="cta"><a class="btn-primary" href="#overview">데이터 목록 보기</a></p>'
        f'<div class="stats">{stat("7종", "원본 데이터")}{stat(f"{len(d):,}일", "거래일")}'
        f'{stat("15개", "모델 입력 변수")}{stat(f"{d.index[0].year}–{d.index[-1].year}", "분석 기간")}</div></div></section>')

    t_sector = sector_tile(charts, END)
    body = hero + overview + schema_tile() + t1 + t2 + t3 + t4 + t5 + t6 + t7 + earnings_tile(charts) + t_sector + t8
    data = {"dates": [f"{ts:%Y-%m-%d}" for ts in d.index], "charts": charts}
    return data, body


SUBNAV = '''  <span class="name">1 · KRX 7종 데이터와 EDA</span>
  <span class="links">
    <a class="plain" href="#kospi">KOSPI</a><a class="plain" href="#kosdaq">KOSDAQ</a><a class="plain" href="#stocks">종목</a>
    <a class="plain" href="#investor">투자자</a><a class="plain" href="#valuation">PER·PBR</a><a class="plain" href="#foreign">외국인 보유</a>
    <a class="plain" href="#short">공매도</a><a class="plain" href="#earnings">기업 이익</a><a class="plain" href="#sector">섹터</a><a class="btn-primary" href="#relation">종합</a>
  </span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>출처: 한국거래소(KRX) Open API, KRX 정보데이터시스템, 금융감독원 OpenDART(08 기업 이익).</li>
    <li>08 기업 이익은 <code>backend/dart_earnings.py</code> 가 재무 수치를 집계한 결과를 읽습니다.</li>
    <li>만든 방법: <code>backend/eda_krx7.py</code> 가 하루 단위 표를 읽어 이 페이지를 만듭니다.</li>
    <li>차트 위에 마우스를 올리면 그날의 값을 볼 수 있습니다.</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''


def main() -> None:
    """하루 단위 표를 준비하고(없으면 만들어 저장), 페이지를 만들어 저장합니다."""
    parser = argparse.ArgumentParser(description="KOSPI 하루 단위 표와 KRX 원본 7종 EDA 페이지")
    parser.add_argument("--rebuild", action="store_true", help="저장된 하루 단위 표가 있어도 원본에서 다시 만들어 저장")
    parser.add_argument("--table-only", action="store_true", help="하루 단위 표만 만들고 페이지는 만들지 않음")
    args = parser.parse_args()
    d = load_daily(rebuild=args.rebuild)
    if args.table_only:
        if not args.rebuild:
            print(f"하루 단위 표: {DAILY_CSV} ({len(d)}일)")
        return
    data, body = build(d)
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "KRX 원본 데이터 7종 EDA").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"저장: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
