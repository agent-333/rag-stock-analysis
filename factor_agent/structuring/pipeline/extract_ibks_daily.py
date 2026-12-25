"""IBKS Daily(IBK투자증권 일간 리포트) 1쪽 '업종지수' 표의 코스피 행에서 2026년 예상 PER 을 읽는다.

KRX 자료에는 지난 실적 기준 PER 만 있어, 예상 이익 기준 PER 은 이 리포트 1쪽이 유일한 일별 원천이다.
공유 드라이브의 원본 PDF 를 읽어 작업 폴더에 표(csv)를 만들고, load_ibks_forward 와 달력이 그 표를 읽는다.

읽는 법
- 행의 숫자를 순서로 세지 않고, 머리글(-1D -1W -1M -1Y 2025 2026 (%) (배) (%))의 가로 위치에 맞춰 칸을 정한다.
  칸이 비어 있는 날(예: 2026-07-24, 2026-07-30)에 옆 칸 숫자를 잘못 읽지 않기 위해서다.
- 기준일은 표 제목대로 '전일 종가 기준', 곧 발간일 직전 거래일이다.
- 예상 EPS 는 표의 현재가 ÷ PER2026 이다.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .config import H1_DRIVE_SUBDIR, H2_DRIVE_SUBDIR

COLUMNS = ["mcap", "r1d", "r1w", "r1m", "r1y", "per2025", "per2026", "deps_pct", "psr", "roe"]
HEADER_TOKENS = ["(조원)", "-1D", "-1W", "-1M", "-1Y", "2025", "2026", "(%)", "(배)", "(%)"]
CSV_FIELDS = [
    "report_date", "report_idx", "KOSPI_basis_date", "KOSPI_per2026",
    "KOSPI_dEPS_pct", "KOSPI_eps26_implied", "KOSPI_flags",
]
_NUM = re.compile(r"^-?[\d,]+(\.\d+)?$")
_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_.*ibks daily.*_(\d+)\.pdf$", re.IGNORECASE)


def _lines(words: list[dict[str, Any]], tol: float = 3.0) -> list[list[dict[str, Any]]]:
    """낱말을 세로 위치가 같은 것끼리 줄로 묶는다."""
    rows: list[list[dict[str, Any]]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if rows and abs(rows[-1][0]["top"] - w["top"]) <= tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]


def parse_ibks_daily_page1(pdf_path: Path) -> dict[str, Any]:
    """코스피 행을 칸별로 돌려준다. 못 읽은 칸은 None."""
    import pdfplumber

    out: dict[str, Any] = {"price": None, **{c: None for c in COLUMNS}, "n": 0, "status": "parse_fail"}
    try:
        with pdfplumber.open(pdf_path) as pdf:
            words = pdf.pages[0].extract_words(keep_blank_chars=False, use_text_flow=False)
    except Exception:
        return out
    lines = _lines(words)

    header = None
    for ln in lines:
        texts = [w["text"] for w in ln]
        if "-1D" in texts and "-1Y" in texts and "2026" in texts:
            tail = ln[-len(HEADER_TOKENS):]
            if [w["text"] for w in tail] == HEADER_TOKENS:
                header = tail
                break
    if header is None:
        return out
    # 숫자는 오른쪽 맞춤이라 칸의 오른쪽 끝으로 맞춘다
    rights = [w["x1"] for w in header]
    width = min(b - a for a, b in zip(rights, rights[1:]))

    row = None
    h_top = header[0]["top"]
    for ln in lines:
        if ln[0]["top"] > h_top and any(w["text"] == "코스피" for w in ln):
            row = ln
            break
    if row is None:
        return out

    nums = [w for w in row if _NUM.match(w["text"])]
    out["n"] = len(nums)
    for w in nums:
        val = float(w["text"].replace(",", ""))
        dist = [abs(w["x1"] - r) for r in rights]
        j = min(range(len(rights)), key=dist.__getitem__)
        if dist[j] <= width * 0.45:
            out[COLUMNS[j]] = val
        elif w["x1"] < rights[0] - width * 0.45 and out["price"] is None:
            out["price"] = val
    out["status"] = "ok" if out["price"] is not None else "parse_fail"
    return out


def find_ibks_daily_pdfs(drive_root: Path) -> list[tuple[str, str, Path]]:
    """(발간일, 문서번호, 경로) 목록. 파일 이름이 `날짜_증권사_…IBKS Daily…_번호.pdf` 인 것."""
    found: dict[str, tuple[str, str, Path]] = {}
    for base in (drive_root / H1_DRIVE_SUBDIR, drive_root / H2_DRIVE_SUBDIR / "2_리포트 PDF"):
        if not base.exists():
            continue
        for p in base.rglob("*.pdf"):
            m = _NAME.match(p.name)
            if m:
                found.setdefault(m.group(2), (m.group(1), m.group(2), p))
    return sorted(found.values())


def _trading_days(ks11_json: Path, extra: list[str]) -> list[str]:
    days = set(extra)
    if ks11_json.exists():
        for r in json.loads(ks11_json.read_text(encoding="utf-8")).get("rows", []):
            d = str(r.get("date", "")).strip()
            if len(d) == 10:
                days.add(d)
    return sorted(days)


def build_ibks_forward_csv(drive_root: Path, out_csv: Path, ks11_json: Path, extra_days: list[str]) -> dict[str, int]:
    """원본 PDF 를 모두 읽어 표를 만든다. 예상 PER 을 못 읽은 날도 행은 남긴다(달력에 쓰인다)."""
    days = _trading_days(ks11_json, extra_days)
    rows: list[dict[str, str]] = []
    ok = 0
    for rdate, ridx, path in find_ibks_daily_pdfs(drive_root):
        r = parse_ibks_daily_page1(path)
        prev = [d for d in days if d < rdate]
        row = {k: "" for k in CSV_FIELDS}
        row.update(report_date=rdate, report_idx=ridx, KOSPI_basis_date=prev[-1] if prev else "")
        if r["deps_pct"] is not None:
            row["KOSPI_dEPS_pct"] = f"{r['deps_pct']:g}"
        if r["price"] and r["per2026"]:
            row["KOSPI_per2026"] = f"{r['per2026']:g}"
            row["KOSPI_eps26_implied"] = f"{r['price'] / r['per2026']:.2f}"
            ok += 1
        else:
            row["KOSPI_flags"] = f"no_per2026;n={r['n']}"
        rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return {"pdfs": len(rows), "with_per2026": ok}


def ensure_ibks_forward_csv(drive_root: Path | None, out_csv: Path, ks11_json: Path, extra_days: list[str]) -> None:
    """표가 없고 공유 드라이브가 보이면 원본 PDF 에서 만든다(215건, 몇 분). 이미 있으면 그대로 쓴다."""
    if out_csv.exists() or drive_root is None or not drive_root.exists():
        return
    print(f"IBKS Daily 원본 PDF 에서 예상 PER 표를 만듭니다 -> {out_csv}")
    print(build_ibks_forward_csv(drive_root, out_csv, ks11_json, extra_days))
