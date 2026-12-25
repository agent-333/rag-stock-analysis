"""SEC EDGAR 다운로드 (전체 회사 대상).

회사를 고르지 않는다. SEC가 제공하는 전체 일괄 파일과, 기간 안의 모든 실적 8-K를 받는다.

부분 (--parts):
- bulk     : 전체 회사 일괄 파일 2개 (매일 밤 SEC가 갱신).                 → data/bulk/
             submissions.zip  (약 1.6GB) 회사별 공시 목록 전체. 접수 시각 acceptanceDateTime 포함
             companyfacts.zip (약 1.4GB) 회사별 XBRL 재무 데이터 전체. 항목마다 제출일 filed 포함
- insider  : 내부자 거래(Form 3·4·5) 분기별 전체 데이터셋. 기본 2016Q3 ~ 2026Q2 (40개). → data/insider/
             zip 안의 NONDERIV_TRANS.tsv(주식 거래), SUBMISSION.tsv(발행회사·제출일),
             REPORTINGOWNER.tsv(보고자)를 ACCESSION_NUMBER로 묶어서 쓴다.
- earnings : 문서 기간(기본 2023-12-10 ~ 2026-12-09, 3년치)의 모든 실적 8-K(Item 2.02)에 붙은
             EX-99 첨부(보도자료 등).                                       → data/8k_earnings/<접수일>/
             목록은 data/8k_earnings/manifest.jsonl (한 줄 = 첨부 1개)

일괄 파일은 받는 시점의 최신 상태다. 종료일 이후 공시도 들어 있으므로 쓸 때
filed / filingDate / acceptanceDateTime 으로 기간을 잘라 쓴다.
as_of 기준: 8-K는 accepted_et(SEC 접수 시각, 미국 동부시간), 내부자 거래는 FILING_DATE.

사용법 (이 폴더의 상위 폴더에서):
    python sec_edgar/download_edgar.py
    python sec_edgar/download_edgar.py --parts earnings --doc-start 2026-06-01

SEC는 연락처가 들어간 User-Agent를 요구한다 (예: "4team-kospi 홍길동 me@example.com").
환경변수 SEC_USER_AGENT 또는 상위 폴더/이 폴더의 .env에 넣는다. 요청은 초당 10회 이하.
끊겨도 다시 실행하면 이어 받는다. 표준 라이브러리만 사용한다.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REQUEST_INTERVAL = 0.15   # SEC 한도 초당 10회
ALL_PARTS = ["bulk", "insider", "earnings"]

BULK_FILES = {
    "submissions.zip": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
    "companyfacts.zip": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
}
INSIDER_PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
SEARCH = "https://efts.sec.gov/LATEST/search-index"

_last_request = 0.0
USER_AGENT = ""


# ---------------------------------------------------------------- HTTP
def load_user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        for env_file in (HERE.parent / ".env", HERE / ".env"):
            if env_file.exists():
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    m = re.match(r"\s*SEC_USER_AGENT\s*=\s*['\"]?(.+?)['\"]?\s*$", line)
                    if m and m.group(1):
                        ua = m.group(1)
                        break
            if ua:
                break
    if not ua:
        sys.exit("SEC_USER_AGENT가 없습니다. .env에 SEC_USER_AGENT=팀이름 이름 이메일 형식으로 넣으세요.")
    if "@" not in ua:
        sys.exit("SEC_USER_AGENT에 연락처 이메일이 있어야 합니다 (SEC 정책).")
    return ua


def _open(url: str, gzip_ok: bool = True):
    """SEC GET 응답 객체. 초당 10회 이하로 간격을 두고, 403·429·5xx는 재시도."""
    global _last_request
    for attempt in range(5):
        wait = REQUEST_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        headers = {"User-Agent": USER_AGENT}
        if gzip_ok:
            headers["Accept-Encoding"] = "gzip"
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(url) from None
            if e.code in (403, 429) or e.code >= 500:
                pause = 2 ** attempt * 10
                print(f"    HTTP {e.code}, {pause}초 후 재시도")
                time.sleep(pause)
                continue
            raise
        except urllib.error.URLError as e:
            pause = 2 ** attempt * 5
            print(f"    연결 오류({e.reason}), {pause}초 후 재시도")
            time.sleep(pause)
    raise RuntimeError(f"재시도 5번 모두 실패: {url}")


def get(url: str) -> bytes:
    with _open(url) as resp:
        body = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        return body


def get_json(url: str) -> Any:
    return json.loads(get(url).decode("utf-8"))


def download_file(url: str, path: Path) -> None:
    """큰 파일을 조각내어 받는다. 서버 크기와 같은 파일이 이미 있으면 건너뛴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(url, gzip_ok=False) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        if path.exists() and total and path.stat().st_size == total:
            print(f"    이미 있음: {path.name} ({total / 1e6:,.0f}MB)")
            return
        tmp = path.with_suffix(path.suffix + ".part")
        got, next_report = 0, 0.1
        with tmp.open("wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total > 50e6 and got / total >= next_report:
                    print(f"      {path.name} {got / total:.0%}")
                    next_report += 0.1
        if total and got != total:
            raise RuntimeError(f"{path.name}: {got:,} / {total:,} 바이트만 받음. 다시 실행하세요.")
        if path.suffix == ".zip":
            # 크기가 맞아도 내용이 깨졌을 수 있어 압축 검사(CRC)를 한다.
            try:
                with zipfile.ZipFile(tmp) as z:
                    bad = z.testzip()
            except zipfile.BadZipFile:
                bad = "(zip 형식 아님)"
            if bad:
                tmp.unlink()
                raise RuntimeError(f"{path.name}: 압축 검사 실패 ({bad}). 다시 실행하세요.")
        tmp.replace(path)
        print(f"    받음: {path.name} ({got / 1e6:,.1f}MB)")


# ---------------------------------------------------------------- bulk / insider
def do_bulk(out: Path) -> None:
    for name, url in BULK_FILES.items():
        download_file(url, out / "bulk" / name)


def quarters(start: date, end: date) -> list[str]:
    out, y, q = [], start.year, (start.month - 1) // 3 + 1
    while (y, q) <= (end.year, (end.month - 1) // 3 + 1):
        out.append(f"{y}q{q}")
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def do_insider(start: date, end: date, out: Path) -> None:
    # 분기 파일 주소 형식이 시기마다 달라서 SEC 목록 페이지에서 링크를 읽는다.
    html = get(INSIDER_PAGE).decode("utf-8", "replace")
    links = {m.group(2): urllib.parse.urljoin(INSIDER_PAGE, m.group(1))
             for m in re.finditer(r'href="([^"]*?/(\d{4}q[1-4])_form345\.zip)"', html)}
    wanted = quarters(start, end)
    missing = [q for q in wanted if q not in links]
    print(f"    insider: {len(wanted)}개 분기 ({wanted[0]} ~ {wanted[-1]})")
    for q in wanted:
        if q in links:
            download_file(links[q], out / "insider" / f"{q}_form345.zip")
    if missing:
        raise RuntimeError(f"SEC 목록에 없는 분기: {missing}")


# ---------------------------------------------------------------- 실적 8-K
def search_8k(day: date) -> list[dict]:
    """그날 접수된 8-K(정정 포함) 전부. 검색 API는 한 번에 100건씩 준다."""
    hits: list[dict] = []
    while True:
        q = urllib.parse.urlencode({"q": "", "forms": "8-K", "dateRange": "custom",
                                    "startdt": day.isoformat(), "enddt": day.isoformat(),
                                    "from": len(hits)})
        page = get_json(f"{SEARCH}?{q}")["hits"]
        hits += page["hits"]
        if not page["hits"] or len(hits) >= page["total"]["value"]:
            return hits


_quarter_listing: dict[str, set[str]] = {}


def daily_index_count(day: date) -> int | None:
    """SEC 일일 색인(form.idx)에 적힌 그날의 8-K·8-K/A 건수. 색인이 없으면(휴일) None.
    없는 색인 파일에 SEC는 404 대신 403을 준다(2026-12-12 확인: 2026-01-01).
    차단의 403과 구분하려고 분기 폴더 목록(index.json)에 파일이 있는지 먼저 본다."""
    base = f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{(day.month - 1) // 3 + 1}/"
    if base not in _quarter_listing:
        items = get_json(base + "index.json")["directory"]["item"]
        _quarter_listing[base] = {it["name"] for it in items}
    listing = _quarter_listing[base]
    name = next((n for n in (f"form.{day:%Y%m%d}.idx", f"form.{day:%Y%m%d}.idx.gz") if n in listing), None)
    if name is None:
        return None
    body = get(base + name)
    if name.endswith(".gz"):
        body = gzip.decompress(body)
    return len(re.findall(r"^8-K(?:/A)?\s", body.decode("latin-1"), re.M))


def list_8k(day: date) -> list[dict]:
    """검색 결과를 일일 색인 건수와 대조한다. 검색 API가 가끔 일부만 돌려주기 때문이다
    (2026-12-12 확인: 6월 한 달 조회가 65건으로 나옴, 실제는 하루 200건 이상)."""
    expected = daily_index_count(day)
    if expected is None:
        return []
    for attempt in range(4):
        hits = [h["_source"] for h in search_8k(day)]
        found = len({h["adsh"] for h in hits})
        if found >= expected * 0.9:
            return hits
        print(f"      {day}: 검색 {found}건 < 색인 {expected}건, 다시 조회")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{day}: 검색 결과가 일일 색인({expected}건)보다 적음. 나중에 다시 실행하세요.")


def filing_index(cik: str, accession: str) -> tuple[str | None, list[dict]]:
    """공시 인덱스 페이지에서 접수 시각과 EX-99 첨부 목록을 읽는다."""
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"
    html = get(url).decode("utf-8", "replace")
    m = re.search(r'Accepted</div>\s*<div class="info">([^<]+)<', html)
    docs = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>", "", c).replace("&nbsp;", " ").strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) >= 4 and cells[3].startswith("EX-99") and cells[2]:
            docs.append({"type": cells[3], "description": cells[1], "filename": cells[2].split()[0]})
    return (m.group(1).strip() if m else None), docs


def do_earnings(start: date, end: date, out: Path) -> None:
    root = out / "8k_earnings"
    root.mkdir(parents=True, exist_ok=True)
    manifest_path, days_path, acc_path = root / "manifest.jsonl", root / "_days_done.txt", root / "_filings_done.txt"
    days_done = set(days_path.read_text(encoding="utf-8").split()) if days_path.exists() else set()
    acc_done = set(acc_path.read_text(encoding="utf-8").split()) if acc_path.exists() else set()
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    todo = [d for d in days if d.weekday() < 5 and d.isoformat() not in days_done]
    print(f"    earnings: {len(todo)}일 남음 ({start} ~ {end})")
    n_files = 0
    with manifest_path.open("a", encoding="utf-8") as man, acc_path.open("a", encoding="utf-8") as alog, \
            days_path.open("a", encoding="utf-8") as dlog:
        for d in todo:
            hits = list_8k(d)
            earn = {h["adsh"]: h for h in hits if "2.02" in (h.get("items") or [])}
            n_day = 0
            for acc, h in earn.items():
                if acc in acc_done:
                    continue
                cik = h["ciks"][0]
                try:
                    accepted, docs = filing_index(cik, acc)
                except FileNotFoundError:
                    print(f"      인덱스 없음: {acc}")
                    continue
                folder = root / d.isoformat()
                folder.mkdir(exist_ok=True)
                for ex in docs:
                    local = f"{acc}_{ex['type']}_{ex['filename']}"
                    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{ex['filename']}"
                    try:
                        (folder / local).write_bytes(get(url))
                    except FileNotFoundError:
                        continue
                    man.write(json.dumps({
                        "accession": acc, "form": h.get("form"), "items": h.get("items"),
                        "cik": cik, "company": (h.get("display_names") or [None])[0],
                        "sic": (h.get("sics") or [None])[0],
                        "filing_date": h.get("file_date"), "period_ending": h.get("period_ending"),
                        "accepted_et": accepted,
                        "exhibit_type": ex["type"], "description": ex["description"],
                        "file": f"{d.isoformat()}/{local}", "url": url,
                    }, ensure_ascii=False) + "\n")
                    n_day += 1
                alog.write(acc + "\n")
                acc_done.add(acc)
            dlog.write(d.isoformat() + "\n")
            man.flush(); alog.flush(); dlog.flush()
            n_files += n_day
            print(f"      {d}: 8-K {len(hits)}건 중 실적 {len(earn)}건, 첨부 {n_day}개")
    print(f"    earnings: 첨부 {n_files:,}개 추가")


# ---------------------------------------------------------------- main
def main() -> None:
    global USER_AGENT
    p = argparse.ArgumentParser(description="SEC EDGAR 다운로드 (전체 회사)")
    p.add_argument("--parts", nargs="*", default=ALL_PARTS, choices=ALL_PARTS)
    p.add_argument("--start", default="2016-07-01", help="내부자 거래 시작일 (10년치)")
    p.add_argument("--end", default="2026-06-30", help="기획 기준 종료일")
    p.add_argument("--doc-start", default="2023-12-10", help="실적 보도자료(문서) 시작일, 3년치")
    p.add_argument("--doc-end", default="2026-12-09", help="실적 보도자료(문서) 종료일")
    p.add_argument("--out", default=str(HERE / "data"))
    args = p.parse_args()

    USER_AGENT = load_user_agent()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    doc_start = date.fromisoformat(args.doc_start)
    doc_end = date.fromisoformat(args.doc_end)
    out = Path(args.out)

    failed = []
    for part in args.parts:
        print(f"[{part}]")
        try:
            if part == "bulk":
                do_bulk(out)
            elif part == "insider":
                do_insider(start, end, out)
            elif part == "earnings":
                do_earnings(doc_start, doc_end, out)
        except Exception as e:  # 한 부분 실패가 나머지를 멈추지 않게
            print(f"    실패: {type(e).__name__}: {e}")
            failed.append(part)

    if failed:
        print(f"\n실패: {' '.join(failed)}\n다시: python sec_edgar/download_edgar.py --parts {' '.join(failed)}")
        sys.exit(1)
    print("\n완료")


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력할 수 없는 문자가 서버 메시지에 섞여도 멈추지 않게
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()
