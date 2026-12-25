"""DART 잠정실적(공정공시) 원문 파서.

원문 zip 안 XML을 UTF-8로 먼저 풀고(v1.1 4.3절), 태그를 지운 글자에서
'당해실적' 줄의 숫자를 읽는다. 월간 판매 공시('영업(잠정)실적')는 분기 실적이 아니라 뺀다.
"""
from __future__ import annotations

import html
import json
import re
import zipfile
from pathlib import Path

UNIT = {"원": 1, "천원": 1e3, "백만원": 1e6, "억원": 1e8, "조원": 1e12}
ITEMS = {
    "revenue": r"매출액",
    "op": r"영업이익",
    "ni": r"당기순이익",
    "ni_owner": r"지배기업\s*소유주지분\s*순이익",
}
NUM = r"(-?[\d,]+(?:\.\d+)?|-)"


def _text(raw: bytes) -> str:
    t = raw.decode("utf-8")
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t))


def _num(s: str, mult: float):
    if s in ("-", ""):
        return None
    return float(s.replace(",", "")) * mult


def parse_text(t: str) -> dict:
    m = re.search(r"당기실적\s+(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", t)
    if not m:
        raise ValueError("실적기간 없음")
    start, end = m.groups()
    # 표는 '1. (연결)실적내용 단위 : X'로 시작한다. 정정 문서는 정정 전·후 표가 같이 있어 마지막 표를 읽는다(v1.1 4.2절).
    # 문서 끝 안내문이 표 제목을 인용하는 경우가 있어 제목 글자만으로 찾지 않는다.
    heads = list(re.finditer(r"1\.\s*(?:연결)?실적내용\s*단위\s*:\s*(조원|억원|백만원|천원|원)", t))
    if heads:
        body, unit = t[heads[-1].start():], heads[-1].group(1)
    else:
        u = re.search(r"단위\s*:\s*(조원|억원|백만원|천원|원)", t)
        if not u:
            raise ValueError("단위 없음")
        body, unit = t, u.group(1)
    mult = UNIT[unit]
    out = {"period_start": start, "period_end": end, "unit": unit}
    for key, lab in ITEMS.items():
        # 흑자적자전환여부 칸은 '-' 또는 '흑자전환'·'적자지속' 같은 글자라 아무 토큰이나 받는다
        flag = r"(\S+)"
        mm = re.search(lab + r"\s+당해실적\s+" + r"\s+".join([NUM, NUM, NUM, flag, NUM, NUM, flag]), body)
        if not mm:
            out[key] = None
            out[key + "_yoy_base"] = None
            continue
        g = mm.groups()
        # 순서: 당기, 전기, 전기대비%, 흑적, 전년동기, 전년동기대비%, 흑적
        out[key] = _num(g[0], mult)
        out[key + "_yoy_base"] = _num(g[4], mult)
    if out["revenue"] is None and out["op"] is None:
        raise ValueError("매출·영업이익 모두 못 읽음")
    return out


def quarter_of(end: str) -> str:
    y, mth = end[:4], int(end[5:7])
    return f"{y}Q{(mth - 1) // 3 + 1}"


def load(drive_root: Path, months: list[str], stock_codes: set[str]) -> list[dict]:
    """목록 JSON에서 대상 회사의 분기 잠정실적만 골라 원문을 읽는다."""
    base = drive_root / "OpenDART 공시 (2026.01.01~2026.11.30)"
    rows = []
    for ym in months:
        for r in json.loads((base / "목록" / f"{ym}.json").read_text(encoding="utf-8")):
            nm = r["report_nm"].strip()
            if r.get("stock_code") not in stock_codes or "잠정" not in nm:
                continue
            if "연결재무제표기준" not in nm and "재무제표기준" not in nm:
                continue  # 현대차·기아 월간 판매 공시 제외
            zp = base / "원문" / ym / f"{r['rcept_no']}.zip"
            rec = {
                "stock_code": r["stock_code"],
                "corp_name": r["corp_name"],
                "rcept_no": r["rcept_no"],
                "rcept_dt": r["rcept_dt"],
                "report_nm": nm,
                "is_correction": nm.startswith("["),
            }
            try:
                with zipfile.ZipFile(zp) as z:
                    raw = z.read(z.namelist()[0])
                rec.update(parse_text(_text(raw)))
                rec["quarter"] = quarter_of(rec["period_end"])
                # 3개월 실적만 쓴다
                s, e = rec["period_start"], rec["period_end"]
                rec["is_3m"] = (int(e[5:7]) - int(s[5:7])) == 2
                rec["parse_error"] = None
            except Exception as ex:  # 격리하고 계속
                rec["parse_error"] = f"{type(ex).__name__}: {ex}"
            rows.append(rec)
    return rows
