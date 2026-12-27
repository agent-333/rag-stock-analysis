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


# ---------------------------------------------------------------- 옛 양식 (2025-09 까지)
# 2025-10 부터의 양식에는 '실적기간 당기실적 2025-07-01 ~ 2025-09-30' 줄과 '흑자적자전환여부' 칸이 있다.
# 그 전 양식에는 기간 줄이 없고, 회사가 표 머리글 괄호에 "'24.1Q", "2024년 1분기" 처럼 자유롭게 적었다.
# 줄 모양도 다르다: 당기, 전기, 전기대비증감율, 전년동기, 전년동기대비증감율 (다섯 칸).
_QSPAN = {1: ("01-01", "03-31"), 2: ("04-01", "06-30"), 3: ("07-01", "09-30"), 4: ("10-01", "12-31")}
_MDAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _yr(s: str) -> int:
    return int(s) if len(s) == 4 else 2000 + int(s)


def _label_period(lab: str) -> tuple[str, str] | None:
    """머리글의 당기 표기 한 조각을 (시작일, 끝일)로. 읽지 못하면 None."""
    s = lab.strip()
    m = re.search(r"'?(\d{2,4})\.\s*(\d{1,2})\.\s*(\d{1,2})\s*~\s*(?:'?(\d{2,4})\.)?\s*(\d{1,2})\.\s*(\d{1,2})", s)
    if m:   # 2024.1.1~2024.3.31, '23.10.01 ~ '23.12.31
        y1 = _yr(m.group(1))
        y2 = _yr(m.group(4)) if m.group(4) else y1
        return f"{y1}-{int(m.group(2)):02d}-{int(m.group(3)):02d}", f"{y2}-{int(m.group(5)):02d}-{int(m.group(6)):02d}"
    m = re.search(r"(\d{4})\.(\d{1,2})\s*~\s*(\d{1,2})(?!\.\d)", s)
    if m:   # 2024.01~03
        y, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y}-{a:02d}-01", f"{y}-{b:02d}-{_MDAYS[b - 1]}"
    q = re.search(r"(?<!\d)([1-4])\s*(?:Q|분기|/\s*4)|Q\s*([1-4])", s, flags=re.I)
    if q:   # '24.1Q, 2024년 1분기, 1Q24, Q4.'23
        rest = s[:q.start()] + " " + s[q.end():]
        y = re.search(r"(20\d{2})", rest) or re.search(r"(?<!\d)(\d{2})(?!\d)", rest)
        if not y:
            return None
        a, b = _QSPAN[int(q.group(1) or q.group(2))]
        return f"{_yr(y.group(1))}-{a}", f"{_yr(y.group(1))}-{b}"
    m = re.search(r"'?(\d{2,4})\s*(?:년|\.)\s*(\d{1,2})\s*월", s)
    if m:   # 2024년1월 (월간 실적)
        y, mo = _yr(m.group(1)), int(m.group(2))
        return f"{y}-{mo:02d}-01", f"{y}-{mo:02d}-{_MDAYS[mo - 1]}"
    m = re.fullmatch(r"(20\d{2})\s*년?", s)
    if m:   # 2023년 (연간)
        return f"{m.group(1)}-01-01", f"{m.group(1)}-12-31"
    return None


def old_period(t: str, rcept_dt: str | None = None) -> tuple[str, str, str] | None:
    """옛 양식의 당기 기간 (시작일, 끝일, 근거). 근거: 'label'(머리글 표기) 또는 'filed'(접수일로 추정).

    머리글 표기는 접수일과 맞을 때만 믿는다(기간 끝이 접수일보다 앞서고 150일 안). 표기가 비었거나 못 읽으면
    접수일 바로 앞 분기로 본다(잠정실적은 분기 말 뒤 한두 달 안에 낸다).
    """
    h = list(re.finditer(r"전년동기대비\s*증감(?:율|액)?\s*\(", t))
    seg = ""
    if h:
        end = t.find("매출액", h[-1].end())
        seg = t[h[-1].end(): end if 0 <= end - h[-1].end() <= 260 else h[-1].end() + 260]
    labs = re.findall(r"\(([^)]*)\)", seg)
    # 괄호 표기가 있으면 첫 괄호(당기)만 본다. 당기 칸이 비었는데 뒤의 전기·전년동기 표기를 당기로 읽지 않기 위해서다.
    # 괄호가 하나도 없을 때만 머리글 뒤 글자 전체에서 찾는다.
    cands = [labs[0]] if labs else [seg]
    for c in cands:
        pe = _label_period(c)
        if pe is None:
            continue
        try:   # 회사가 '2.30' 처럼 없는 날짜를 적은 표기는 버린다
            _days(pe[0].replace("-", ""))
            end = _days(pe[1].replace("-", ""))
        except ValueError:
            continue
        if rcept_dt and not 0 < _days(rcept_dt) - end <= 150:
            continue
        return pe[0], pe[1], "label"
    if rcept_dt:
        y, md = int(rcept_dt[:4]), rcept_dt[4:]
        qy, qn = (y - 1, 4) if md <= "0331" else (y, 1) if md <= "0630" else (y, 2) if md <= "0930" else (y, 3)
        a, b = _QSPAN[qn]
        return f"{qy}-{a}", f"{qy}-{b}", "filed"
    return None


def _days(ymd: str) -> int:
    from datetime import date
    return date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])).toordinal()


def _is_num(s: str) -> bool:
    return bool(re.fullmatch(NUM, s))


def _parse_old(t: str, rcept_dt: str | None) -> dict:
    pe = old_period(t, rcept_dt)
    if pe is None:
        raise ValueError("실적기간 없음")
    # 정정 문서는 정정 전·후 표가 같이 있어 마지막 표를 읽는다 (새 양식과 같은 규칙)
    heads = list(re.finditer(r"1\.\s*(?:연결)?실적내용\s*단위\s*:\s*(조원|억원|백만원|천원|원)", t))
    if heads:
        body, unit = t[heads[-1].start():], heads[-1].group(1)
    else:
        us = list(re.finditer(r"단위\s*:\s*(조원|억원|백만원|천원|원)", t))
        if not us:
            raise ValueError("단위 없음")
        body, unit = t[us[-1].start():], us[-1].group(1)
    mult = UNIT[unit]
    out = {"period_start": pe[0], "period_end": pe[1], "unit": unit, "period_basis": pe[2]}
    for key, lab in ITEMS.items():
        out[key] = None
        out[key + "_yoy_base"] = None
        mm = re.search(lab + r"\s+당해실적\s+(.{1,160}?)\s+누계실적", body)
        if not mm:
            continue
        tok = mm.group(1).split()
        # 다섯 칸: 당기, 전기, 전기대비%, 전년동기, 전년동기대비% / 일곱 칸: 증감액 뒤에 (증감율)이 따로 붙는 양식
        base = tok[3] if len(tok) == 5 else tok[4] if len(tok) == 7 and tok[3].startswith("(") else None
        if base is None or not _is_num(tok[0]) or not _is_num(base):
            continue
        out[key] = _num(tok[0], mult)
        out[key + "_yoy_base"] = _num(base, mult)
    if out["revenue"] is None and out["op"] is None:
        raise ValueError("매출·영업이익 모두 못 읽음")
    return out


def parse_text(t: str, rcept_dt: str | None = None) -> dict:
    m = re.search(r"당기실적\s+(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", t)
    if not m:
        return _parse_old(t, rcept_dt)   # 2025-09 까지의 옛 양식. rcept_dt 가 없으면 머리글 표기를 못 읽을 때 '실적기간 없음'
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
