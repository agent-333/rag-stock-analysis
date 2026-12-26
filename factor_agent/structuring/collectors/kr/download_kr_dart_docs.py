"""OpenDART 잠정실적 공시 원문 수집기 (KOSPI 유가증권 corp_cls=Y).

재무 에이전트의 공시·실적·사실 블록은 잠정실적 공시 원문에서 당기 기간과 값을 읽는다.
공유 드라이브에는 2026년 원문만 있어, 목록만 받아 둔 2023-12 ~ 2025-12 분의 원문을 받는다.

- 읽는 목록: FACTOR_DATA_DIR/kr_2024_2025/dart/목록/YYYY-MM.json (download_kr_dart_list.py 가 만든 것)
- 대상: corp_cls == "Y" 이고 제목이 잠정실적 공시인 것 (fin.disclosure_block.filing_kind 와 같은 규칙)
- 저장: FACTOR_DATA_DIR/kr_2024_2025/dart/원문/YYYY-MM/<접수번호>.zip  (드라이브 2026년 원문과 같은 모양)
- 키: .env 의 OPENDART_API_KEY (값은 출력·저장하지 않음)
- 이미 받은 파일은 건너뛴다. 원문이 없는 공시(첨부정정 등)는 원문_실패.txt 에 적고 넘어간다.

사용: python download_kr_dart_docs.py [--from 2023-12] [--to 2025-12] [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_URL = "https://opendart.fss.or.kr/api/document.xml"
DEFAULT_ROOT = Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "kr_2024_2025/dart"
SLEEP = float(os.environ.get("DART_SLEEP", "0.15"))


def load_api_key() -> str:
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        here = Path(__file__).resolve()
        for cand in [p / ".env" for p in here.parents[:5]]:
            if cand.exists():
                for line in cand.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("OPENDART_API_KEY="):
                        k = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            if k:
                break
    if not k:
        sys.exit("OPENDART_API_KEY가 환경변수 또는 .env에 없습니다.")
    return k


def is_prelim(report_nm: str) -> bool:
    """fin.disclosure_block.filing_kind(...) == "prelim" 과 같은 규칙."""
    nm = re.sub(r"^(\[[^\]]+\])+", "", report_nm.strip())
    if "자회사" in nm or "종속회사" in nm:
        return False
    return "잠정" in nm and "실적" in nm


def targets(list_dir: Path, ym_from: str, ym_to: str) -> list[dict]:
    out = []
    for f in sorted(list_dir.glob("20*.json")):
        if not (ym_from <= f.stem <= ym_to):
            continue
        for r in json.loads(f.read_text(encoding="utf-8")):
            if r.get("corp_cls") == "Y" and is_prelim(r["report_nm"]):
                out.append({"rcept_no": r["rcept_no"], "rcept_dt": r["rcept_dt"]})
    return out


def fetch(key: str, rec: dict, doc_dir: Path) -> tuple[str, str]:
    ym = f"{rec['rcept_dt'][:4]}-{rec['rcept_dt'][4:6]}"
    dst = doc_dir / ym / f"{rec['rcept_no']}.zip"
    if dst.exists() and dst.stat().st_size > 0:
        return rec["rcept_no"], "있음"
    last = ""
    for attempt in range(4):
        try:
            res = requests.get(BASE_URL, params={"crtfc_key": key, "rcept_no": rec["rcept_no"]}, timeout=60)
            body = res.content
            if body[:2] == b"PK":
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(body)
                with zipfile.ZipFile(tmp) as z:
                    z.namelist()
                tmp.replace(dst)
                time.sleep(SLEEP)
                return rec["rcept_no"], "받음"
            m = re.search(rb"<status>(\d+)</status>\s*<message>([^<]*)", body)
            code = m.group(1).decode() if m else str(res.status_code)
            last = f"status {code}"
            if code == "020":  # 요청 제한 초과
                time.sleep(30 * (attempt + 1))
                continue
            if code in ("013", "014"):  # 자료 없음, 파일 없음
                return rec["rcept_no"], f"없음({code})"
        except (requests.RequestException, zipfile.BadZipFile) as ex:
            last = type(ex).__name__
        time.sleep(2 * (attempt + 1))
    return rec["rcept_no"], f"실패({last})"


def main() -> None:
    ap = argparse.ArgumentParser(description="KOSPI 잠정실적 공시 원문 받기")
    ap.add_argument("--from", dest="ym_from", default="2023-12")
    ap.add_argument("--to", dest="ym_to", default="2025-12")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    key = load_api_key()
    recs = targets(args.root / "목록", args.ym_from, args.ym_to)
    print(f"대상 {len(recs)}건 ({args.ym_from} ~ {args.ym_to})", flush=True)
    doc_dir = args.root / "원문"
    count: dict[str, int] = {}
    fails: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (no, st) in enumerate(ex.map(lambda r: fetch(key, r, doc_dir), recs), 1):
            k = st.split("(")[0]
            count[k] = count.get(k, 0) + 1
            if k in ("없음", "실패"):
                fails.append(f"{no}\t{st}")
            if i % 200 == 0:
                print(f"  {i}/{len(recs)} {count}", flush=True)
    if fails:
        (args.root / "원문_실패.txt").write_text("\n".join(fails) + "\n", encoding="utf-8")
    print(f"끝 {count}", flush=True)


if __name__ == "__main__":
    main()
