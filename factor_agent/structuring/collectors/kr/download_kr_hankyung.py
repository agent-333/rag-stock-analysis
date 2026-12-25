"""한경컨센서스 리포트 목록 + v1.1 선별 PDF 수집기 (2023-12 ~ 2025-12).

기존 KOSPI v1.1 파이프라인(`pipeline/catalog.py`, `pipeline/cli.py`, `pipeline/config.py`)과
100% 호환되는 H2 정규 스키마 CSV(`hk_list_2024_2025.csv`) 및 로컬 PDF 캐시/매니페스트를 생성한다.

단계:
  list : 5개 대분류(시장·기업·산업·파생·경제) 월별 목록 전체 수집 -> hk_list_2024_2025.csv
  pdfs : v1.1 대상(표 전용 3종 + 데일리 시황 4종 + 경제/파생 국내) PDF만 선별 다운로드 -> pdfs/ + pdf_manifest_2024_2025.json
  all  : list -> pdfs 순차 실행 (기본값)

저장 위치(기본): FACTOR_DATA_DIR/kr_2024_2025/hankyung/
중단 후 재실행 시 이미 받은 월/PDF는 자동으로 건너뛴다.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

# Ensure factor_agent root is importable for pipeline.config
FACTOR_AGENT_ROOT = Path(__file__).resolve().parents[2]  # structuring (pipeline 묶음이 있는 곳)
if str(FACTOR_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTOR_AGENT_ROOT))

from pipeline.config import TABLE_SOURCE_PATTERNS, classify_text_series  # noqa: E402

BASE_URL = "https://consensus.hankyung.com"
LIST_URL = f"{BASE_URL}/analysis/list"
DEFAULT_OUT = (Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "kr_2024_2025/hankyung")
LIST_SLEEP = float(os.environ.get("HK_LIST_SLEEP", "1.0"))
PDF_SLEEP = float(os.environ.get("HK_PDF_SLEEP", "0.8"))

SKINS = [
    ("market", "시장"),
    ("business", "기업"),
    ("industry", "산업"),
    ("derivative", "파생"),
    ("economy", "경제"),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": f"{BASE_URL}/",
}

REPORT_IDX_RE = re.compile(r"report_idx=(\d+)")
STOCK_TITLE_RE = re.compile(r"^(.+?)\((\d{6})\)")
SAFE_FN_RE = re.compile(r'[\\/:*?"<>|\r\n\t]+')

CSV_COLS = [
    "report_idx",
    "작성일",
    "대분류",
    "분류",
    "제목",
    "종목명",
    "종목코드",
    "목표주가",
    "투자의견",
    "작성자",
    "증권사",
    "원본파일명",
    "PDF_URL",
    "PDF_드라이브경로",
]


def month_range(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def _safe_filename(s: str, max_len: int = 80) -> str:
    cleaned = SAFE_FN_RE.sub(" ", s or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_len].strip()


def _parse_page_rows(html_text: str, skin: str, big_cat: str) -> list[dict[str, str]]:
    soup = BeautifulSoup(html_text, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return []
    trs = tbl.find_all("tr")[1:]
    rows: list[dict[str, str]] = []
    for tr in trs:
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue
        dt_str = tds[0].get_text(" ", strip=True)
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", dt_str):
            continue

        a_title = tr.select_one("td.text_l a")
        if a_title is None:
            a_title = tr.find("a", href=REPORT_IDX_RE)
        if a_title is None:
            continue
        href = a_title.get("href", "")
        m_id = REPORT_IDX_RE.search(href)
        if not m_id:
            a_pdf = tr.find("a", href=REPORT_IDX_RE)
            m_id = REPORT_IDX_RE.search(a_pdf.get("href", "")) if a_pdf else None
        if not m_id:
            continue
        ridx = m_id.group(1)
        title = a_title.get_text(" ", strip=True)

        subcat = big_cat
        target_price = ""
        opinion = ""
        author = ""
        broker = ""
        stock_name = ""
        stock_code = ""

        if skin == "market":
            # [작성일, 제목, 작성자, 제공출처, 차트, 첨부파일]
            author = tds[2].get_text(" ", strip=True)
            broker = tds[3].get_text(" ", strip=True)
        elif skin == "business":
            # [작성일, 제목, 적정가격, 투자의견, 작성자, 제공출처, 기업정보, 차트, 첨부파일]
            tp_raw = tds[2].get_text(" ", strip=True).replace(",", "")
            target_price = tp_raw if tp_raw.isdigit() and int(tp_raw) > 0 else ""
            opinion = tds[3].get_text(" ", strip=True)
            author = tds[4].get_text(" ", strip=True)
            broker = tds[5].get_text(" ", strip=True)
            m_st = STOCK_TITLE_RE.match(title)
            if m_st:
                stock_name = m_st.group(1).strip()
                stock_code = m_st.group(2).strip()
        elif skin == "industry":
            # [작성일, 제목, 투자의견, 작성자, 제공출처, 차트, 첨부파일]
            opinion = tds[2].get_text(" ", strip=True)
            author = tds[3].get_text(" ", strip=True)
            broker = tds[4].get_text(" ", strip=True)
        elif skin in ("derivative", "economy"):
            # [작성일, 분류, 제목, 작성자, 제공출처, 첨부파일]
            subcat = tds[1].get_text(" ", strip=True) or big_cat
            author = tds[3].get_text(" ", strip=True)
            broker = tds[4].get_text(" ", strip=True)

        rows.append(
            {
                "report_idx": ridx,
                "작성일": dt_str,
                "대분류": big_cat,
                "분류": subcat,
                "제목": title,
                "종목명": stock_name,
                "종목코드": stock_code,
                "목표주가": target_price,
                "투자의견": opinion,
                "작성자": author,
                "증권사": broker,
                "원본파일명": "",
                "PDF_URL": f"{BASE_URL}/analysis/downpdf?report_idx={ridx}",
                "PDF_드라이브경로": "",
            }
        )
    return rows


def fetch_skin_month(
    sess: requests.Session, skin: str, big_cat: str, year: int, month: int
) -> list[dict[str, str]]:
    last_day = calendar.monthrange(year, month)[1]
    sdate = f"{year:04d}-{month:02d}-01"
    edate = f"{year:04d}-{month:02d}-{last_day:02d}"

    all_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    page = 1

    while page <= 500:
        params = {
            "skinType": skin,
            "sdate": sdate,
            "edate": edate,
            "order_type": "",
            "now_page": str(page),
        }
        html_text = ""
        for attempt in range(7):
            try:
                r = sess.get(LIST_URL, params=params, headers=HEADERS, timeout=25)
                if r.status_code == 429:
                    retry_after = int(r.headers.get("Retry-After") or 0)
                    wait_s = max(retry_after, 30 * (attempt + 1))
                    print(f"[429] {skin} {year}-{month:02d} p{page} — sleeping {wait_s}s", flush=True)
                    time.sleep(wait_s)
                    continue
                time.sleep(LIST_SLEEP)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                r.encoding = "utf-8"
                html_text = r.text
                break
            except Exception as exc:
                if attempt == 6:
                    raise RuntimeError(f"{skin} {year}-{month:02d} p{page}: {exc}") from exc
                time.sleep(2 ** attempt * 3)
        if not html_text:
            raise RuntimeError(f"{skin} {year}-{month:02d} p{page}: empty after retries (429)")

        page_rows = _parse_page_rows(html_text, skin, big_cat)
        if not page_rows:
            break
        new_in_page = 0
        for row in page_rows:
            rid = row["report_idx"]
            if rid not in seen_ids:
                seen_ids.add(rid)
                all_rows.append(row)
                new_in_page += 1
        if new_in_page == 0:
            break
        if len(page_rows) < 20:
            break
        page += 1

    return all_rows


def is_v11_pdf_target(row: dict[str, Any]) -> bool:
    title = str(row.get("제목", ""))
    cat = str(row.get("대분류", ""))
    subcat = str(row.get("분류", ""))
    for pat in TABLE_SOURCE_PATTERNS.values():
        if pat.search(title):
            return True
    _, inc_llm, _ = classify_text_series(title, cat, subcat)
    return inc_llm


def step_list(out_dir: Path, start_ym: str, end_ym: str, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / "hk_list_raw.jsonl"
    done_path = out_dir / "_list_done.txt"
    done: set[str] = set()
    if done_path.exists() and not force:
        done = set(done_path.read_text(encoding="utf-8").splitlines())
    elif force and raw_jsonl.exists():
        raw_jsonl.unlink()
        if done_path.exists():
            done_path.unlink()

    months = month_range(start_ym, end_ym)
    sess = requests.Session()
    added_total = 0

    with raw_jsonl.open("a", encoding="utf-8") as fout, done_path.open("a", encoding="utf-8") as dlog:
        for y, m in months:
            ym = f"{y:04d}-{m:02d}"
            for skin, big_cat in SKINS:
                key = f"{skin}|{ym}"
                if key in done:
                    continue
                rows = fetch_skin_month(sess, skin, big_cat, y, m)
                for row in rows:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                dlog.write(key + "\n")
                fout.flush()
                dlog.flush()
                done.add(key)
                added_total += len(rows)
                print(f"[LIST] {ym} {big_cat:2s}({skin:10s}): {len(rows):4d} rows", flush=True)

    # Deduplicate and export canonical H2-compatible CSV
    by_id: dict[str, dict[str, str]] = {}
    if raw_jsonl.exists():
        for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            rid = str(obj["report_idx"])
            if rid not in by_id:
                by_id[rid] = obj

    ordered = sorted(by_id.values(), key=lambda x: (x["작성일"], int(x["report_idx"])))
    csv_path = out_dir / "hk_list_2024_2025.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in ordered:
            w.writerow({c: r.get(c, "") for c in CSV_COLS})

    n_pdf_targets = sum(1 for r in ordered if is_v11_pdf_target(r))
    print(
        f"[LIST DONE] added={added_total:,}, unique={len(ordered):,}, "
        f"v1.1 PDF targets={n_pdf_targets:,} -> {csv_path}",
        flush=True,
    )
    return csv_path


def step_pdfs(out_dir: Path, csv_path: Path, limit: int | None = None) -> Path:
    pdf_root = out_dir / "pdfs"
    pdf_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "pdf_manifest_2024_2025.json"
    failed_path = out_dir / "_pdf_failed.txt"

    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    targets = [r for r in all_rows if is_v11_pdf_target(r)]
    if limit is not None:
        targets = targets[:limit]

    sess = requests.Session()
    n_ok = n_skip = n_fail = 0
    total = len(targets)
    print(f"[PDF START] {total:,} v1.1 target PDFs (manifest already has {len(manifest):,})", flush=True)

    for idx, r in enumerate(targets, 1):
        rid = str(r["report_idx"]).strip()
        if rid in manifest and Path(manifest[rid]["local_path"]).exists():
            n_skip += 1
            continue

        dt_str = r["작성일"].strip()
        ym = dt_str[:7]
        cat = _safe_filename(r["대분류"], 20) or "기타"
        broker = _safe_filename(r["증권사"], 30) or "미상"
        title = _safe_filename(r["제목"], 70) or rid

        rel_dir = Path(cat) / ym
        dest_dir = pdf_root / rel_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{dt_str}_{broker}_{title}_{rid}.pdf"
        dest = dest_dir / fname

        if dest.exists() and dest.stat().st_size > 1000:
            manifest[rid] = {
                "local_path": str(dest),
                "doc_date": dt_str,
                "broker": r["증권사"],
                "category": r["대분류"],
                "title": r["제목"],
            }
            n_skip += 1
            continue

        pdf_url = r["PDF_URL"] or f"{BASE_URL}/analysis/downpdf?report_idx={rid}"
        ok = False
        err_msg = ""
        for attempt in range(6):
            try:
                resp = sess.get(pdf_url, headers=HEADERS, timeout=45)
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After") or 0)
                    wait_s = max(retry_after, 30 * (attempt + 1))
                    print(f"[429 PDF] {rid} — sleeping {wait_s}s", flush=True)
                    time.sleep(wait_s)
                    continue
                time.sleep(PDF_SLEEP)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                content = resp.content
                if not content.startswith(b"%PDF"):
                    raise RuntimeError(f"Not PDF (len={len(content)}, head={content[:24]!r})")
                tmp = dest.with_suffix(".pdf.tmp")
                tmp.write_bytes(content)
                tmp.replace(dest)
                manifest[rid] = {
                    "local_path": str(dest),
                    "doc_date": dt_str,
                    "broker": r["증권사"],
                    "category": r["대분류"],
                    "title": r["제목"],
                    "size_bytes": len(content),
                }
                ok = True
                break
            except Exception as exc:
                err_msg = str(exc)
                time.sleep(2 ** attempt * 3)

        if ok:
            n_ok += 1
        else:
            n_fail += 1
            with failed_path.open("a", encoding="utf-8") as ff:
                ff.write(f"{rid}\t{dt_str}\t{err_msg}\n")

        if (n_ok + n_fail) > 0 and (idx % 50 == 0 or idx == total):
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[PDF] {idx:,}/{total:,} (downloaded={n_ok:,}, skipped={n_skip:,}, failed={n_fail:,})",
                flush=True,
            )

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PDF DONE] downloaded={n_ok:,}, skipped={n_skip:,}, failed={n_fail:,} -> {manifest_path}", flush=True)
    return manifest_path


def main() -> None:
    p = argparse.ArgumentParser(description="한경컨센서스 2024~2025 목록 + v1.1 선별 PDF 수집기")
    p.add_argument("step", choices=["list", "pdfs", "all"], nargs="?", default="all")
    p.add_argument("--start", default="2023-12", help="시작 월 YYYY-MM (기본 2023-12)")
    p.add_argument("--end", default="2025-12", help="종료 월 YYYY-MM (기본 2025-12)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--limit", type=int, default=None, help="PDF 시험 다운로드 상한")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    csv_path = out_dir / "hk_list_2024_2025.csv"
    if args.step in ("list", "all"):
        csv_path = step_list(out_dir, args.start, args.end, force=args.force)
    if args.step in ("pdfs", "all"):
        step_pdfs(out_dir, csv_path, limit=args.limit)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
