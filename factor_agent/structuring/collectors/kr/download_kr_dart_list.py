"""OpenDART 월별 공시 목록 수집기 (KOSPI 유가증권 corp_cls=Y, 2023-12 ~ 2025-12 + 2026-12).

기존 KOSPI v1.1 파이프라인(`pipeline/extract_code.py:compute_dart_counts`)이 읽는
`YYYY-MM.json` 포맷과 100% 동일하게 저장한다.

저장 위치(기본): FACTOR_DATA_DIR/kr_2024_2025/dart/목록/YYYY-MM.json
키: .env 의 OPENDART_API_KEY (값은 출력·저장하지 않음).
중단 후 재실행 시 이미 완료된 월은 건너뛴다.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import sys
import time
from pathlib import Path

import requests

BASE_URL = "https://opendart.fss.or.kr/api/list.json"
DEFAULT_OUT = (Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "kr_2024_2025/dart/목록")
SLEEP = float(os.environ.get("DART_SLEEP", "0.15"))


def load_api_key() -> str:
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        here = Path(__file__).resolve()
        for cand in (
            here.parent.parent / ".env",
            here.parent.parent.parent / ".env",
        ):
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


def fetch_month(key: str, year: int, month: int, corp_cls: str = "Y") -> list[dict]:
    last_day = calendar.monthrange(year, month)[1]
    bgn_de = f"{year:04d}{month:02d}01"
    end_de = f"{year:04d}{month:02d}{last_day:02d}"

    rows: list[dict] = []
    seen_rcept: set[str] = set()
    page = 1
    total_page = 1

    while page <= total_page:
        params = {
            "crtfc_key": key,
            "bgn_de": bgn_de,
            "end_de": end_de,
            "corp_cls": corp_cls,
            "page_no": page,
            "page_count": 100,
        }
        data = None
        for attempt in range(5):
            try:
                r = requests.get(BASE_URL, params=params, timeout=30)
                time.sleep(SLEEP)
                data = r.json()
                break
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"{year}-{month:02d} p{page} failed: {exc}") from exc
                time.sleep(2 ** attempt * 2)

        status = data.get("status")
        if status == "020":
            raise SystemExit("OpenDART 일일 한도 초과(020) — 내일 재실행하면 이어받습니다.")
        if status == "013":  # 조회된 데이터 없음
            break
        if status != "000":
            raise RuntimeError(f"OpenDART error {year}-{month:02d} p{page}: {status} {data.get('message')}")

        total_page = int(data.get("total_page", 1))
        for item in data.get("list", []):
            rno = str(item.get("rcept_no", "")).strip()
            if rno and rno not in seen_rcept:
                seen_rcept.add(rno)
                rows.append(item)
        page += 1

    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="OpenDART 월별 공시 목록 수집 (KOSPI Y)")
    p.add_argument("--start", default="2023-12", help="시작 월 YYYY-MM (기본 2023-12)")
    p.add_argument("--end", default="2025-12", help="종료 월 YYYY-MM (기본 2025-12)")
    p.add_argument("--extra-months", nargs="*", default=["2026-12"], help="추가 수집할 월 (기본 2026-12)")
    p.add_argument("--corp-cls", default="Y", help="법인구분 (기본 Y=유가증권)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    key = load_api_key()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    months = month_range(args.start, args.end)
    for em in args.extra_months or []:
        y, m = map(int, em.split("-"))
        if (y, m) not in months:
            months.append((y, m))

    total_rows = 0
    for y, m in months:
        ym = f"{y:04d}-{m:02d}"
        out_path = out_dir / f"{ym}.json"
        if out_path.exists() and not args.force:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, list) and len(existing) > 0:
                print(f"[SKIP] {ym}.json already exists ({len(existing):,} rows)", flush=True)
                total_rows += len(existing)
                continue

        rows = fetch_month(key, y, m, corp_cls=args.corp_cls)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out_path)
        total_rows += len(rows)
        print(f"[OK]   {ym}.json: {len(rows):,} rows (corp_cls={args.corp_cls})", flush=True)

    print(f"DONE: {len(months)} months, total {total_rows:,} rows -> {out_dir}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
