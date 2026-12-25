"""KRX Open API 일별 데이터 수집 스크립트.

사용 예:
    python krx_collect.py --start 20260101 --end 20260630 --datasets krx_idx,kospi_idx,kospi_stk
    python krx_collect.py --end 20260630 --datasets kospi_info,kosdaq_info

- 인증키는 backend/.env 의 KRX_API_KEY (팀 공통 이름) 에서 읽습니다. 예전 이름 KRX_AUTH_KEY 도 받습니다.
- 데이터 폴더는 data_paths.py 가 정합니다 (기본: 사용자 홈의 rag-stock-data, OneDrive 밖).
- 하루치 원본 JSON은 <데이터 폴더>/raw/krx/_cache/ 에 저장해 두고, 다시 실행하면 받은 날짜는 건너뜁니다.
- 결과 CSV는 <데이터 폴더>/raw/krx/ 에 저장됩니다. 값은 KRX가 준 문자열 그대로 둡니다(가공 없음).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

from data_paths import BACKEND_DIR, KRX_DIR

BASE_URL = "https://data-dbg.krx.co.kr/svc/apis"
OUT_DIR = KRX_DIR
CACHE_DIR = OUT_DIR / "_cache"
CALL_INTERVAL_SEC = 0.2
MAX_RETRIES = 3


@dataclass(frozen=True)
class Dataset:
    """수집 대상 하나(=KRX Open API 서비스 하나)의 정보."""

    path: str  # BASE_URL 뒤에 붙는 경로
    api_name: str  # KRX Open API 사이트에서 이용 신청할 때 보이는 이름
    daily: bool  # True: 기간 내 매일 호출 / False: 기준일 하루만 호출


DATASETS: dict[str, Dataset] = {
    "krx_idx": Dataset("idx/krx_dd_trd", "지수 > KRX 시리즈 일별시세정보", True),
    "kospi_idx": Dataset("idx/kospi_dd_trd", "지수 > KOSPI 시리즈 일별시세정보", True),
    "kosdaq_idx": Dataset("idx/kosdaq_dd_trd", "지수 > KOSDAQ 시리즈 일별시세정보", True),
    "bond_idx": Dataset("idx/bon_dd_trd", "지수 > 채권지수 시세정보", True),
    "drv_idx": Dataset("idx/drvprod_dd_trd", "지수 > 파생상품지수 시세정보", True),
    "kospi_stk": Dataset("sto/stk_bydd_trd", "주식 > 유가증권 일별매매정보", True),
    "kosdaq_stk": Dataset("sto/ksq_bydd_trd", "주식 > 코스닥 일별매매정보", True),
    "kospi_info": Dataset("sto/stk_isu_base_info", "주식 > 유가증권 종목기본정보", False),
    "kosdaq_info": Dataset("sto/ksq_isu_base_info", "주식 > 코스닥 종목기본정보", False),
}


class AuthError(Exception):
    """인증 실패(401/403). 키가 틀렸거나 해당 API 이용 신청이 안 된 경우."""


def parse_yyyymmdd(text: str) -> date:
    """'20260101' 형식의 문자열을 날짜로 바꿉니다."""
    return datetime.strptime(text, "%Y%m%d").date()


def weekdays(start: date, end: date) -> list[date]:
    """start~end 사이의 평일(월~금) 목록. 공휴일은 API가 빈 결과를 돌려주므로 따로 거르지 않습니다."""
    days: list[date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def fetch_day(session: requests.Session, ds: Dataset, bas_dd: str) -> list[dict]:
    """기준일 하루치 데이터를 API에서 받아 행 목록으로 돌려줍니다."""
    url = f"{BASE_URL}/{ds.path}"
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, params={"basDd": bas_dd}, timeout=30)
        except requests.RequestException as exc:  # 네트워크 오류 → 재시도
            last_error = exc
            time.sleep(2 * attempt)
            continue
        if resp.status_code in (401, 403):
            raise AuthError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            time.sleep(2 * attempt)
            continue
        resp.raise_for_status()
        try:
            body = resp.json()
        except ValueError:  # 가끔 빈 응답·HTML이 옴 → 재시도
            last_error = RuntimeError(f"JSON이 아닌 응답: {resp.text[:100]!r}")
            time.sleep(2 * attempt)
            continue
        if "OutBlock_1" not in body:
            raise RuntimeError(f"예상과 다른 응답 형식: {str(body)[:200]}")
        return body["OutBlock_1"]
    raise RuntimeError(f"{ds.path} {bas_dd} 수집 실패: {last_error}")


def load_or_fetch(session: requests.Session, name: str, ds: Dataset, day: date) -> list[dict]:
    """캐시에 있으면 캐시를, 없으면 API를 호출해 하루치 행을 돌려줍니다."""
    bas_dd = day.strftime("%Y%m%d")
    cache_file = CACHE_DIR / name / f"{bas_dd}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    rows = fetch_day(session, ds, bas_dd)
    time.sleep(CALL_INTERVAL_SEC)
    # 오늘/미래 날짜의 빈 결과는 아직 데이터가 안 올라온 것일 수 있으니 캐시하지 않습니다.
    if rows or day < date.today():
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """행 목록을 CSV로 저장합니다(엑셀에서 한글이 깨지지 않도록 utf-8-sig)."""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def collect(session: requests.Session, name: str, start: date | None, end: date) -> Path | None:
    """데이터셋 하나를 수집해 CSV로 저장하고 파일 경로를 돌려줍니다."""
    ds = DATASETS[name]
    if ds.daily:
        if start is None:
            raise SystemExit(f"{name} 은(는) --start 가 필요합니다.")
        days = weekdays(start, end)
        out = OUT_DIR / f"{name}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    else:
        days = [end]
        out = OUT_DIR / f"{name}_{end:%Y%m%d}.csv"

    rows: list[dict] = []
    trading_days = 0
    for i, day in enumerate(days, 1):
        day_rows = load_or_fetch(session, name, ds, day)
        if day_rows:
            trading_days += 1
            rows.extend(day_rows)
        if i % 20 == 0 or i == len(days):
            print(f"  [{name}] {i}/{len(days)}일 처리, 누적 {len(rows):,}행", flush=True)
    if not rows:
        print(f"  [{name}] 받은 데이터가 없습니다 (휴장일이거나 기간 확인 필요).")
        return None
    write_csv(out, rows)
    print(f"  [{name}] 저장: {out} ({len(rows):,}행, 거래일 {trading_days}일)")
    return out


def main() -> int:
    """명령줄 인자를 읽어 요청한 데이터셋을 차례로 수집합니다."""
    parser = argparse.ArgumentParser(description="KRX Open API 일별 데이터 수집")
    parser.add_argument("--start", help="시작일 YYYYMMDD (일별 데이터셋에 필요)")
    parser.add_argument("--end", required=True, help="종료일(기준일) YYYYMMDD")
    parser.add_argument(
        "--datasets", required=True, help="쉼표로 구분: " + ",".join(DATASETS)
    )
    args = parser.parse_args()

    names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error(f"모르는 데이터셋: {unknown} (가능: {list(DATASETS)})")
    start = parse_yyyymmdd(args.start) if args.start else None
    end = parse_yyyymmdd(args.end)
    if start and start > end:
        parser.error("--start 가 --end 보다 늦습니다.")

    load_dotenv(BACKEND_DIR / ".env")
    auth_key = (os.getenv("KRX_API_KEY") or os.getenv("KRX_AUTH_KEY") or "").strip()
    if not auth_key:
        print("KRX_API_KEY 가 backend/.env 에 없습니다. 키를 입력한 뒤 다시 실행하세요.")
        return 1

    session = requests.Session()
    session.headers.update({"AUTH_KEY": auth_key})

    auth_failed: list[str] = []
    other_failed: list[str] = []
    for name in names:
        print(f"[{name}] 수집 시작 - {DATASETS[name].api_name}")
        try:
            collect(session, name, start, end)
        except AuthError as exc:
            print(f"  [{name}] 인증 오류: {exc}")
            auth_failed.append(name)
        except Exception as exc:  # 한 데이터셋이 실패해도 나머지는 계속 진행
            print(f"  [{name}] 실패: {exc}")
            other_failed.append(name)

    if auth_failed:
        print("\n인증 오류가 난 API (KRX Open API 사이트에서 '이용 신청' 후 승인 필요):")
        for name in auth_failed:
            ds = DATASETS[name]
            print(f"  - {name}: {ds.api_name}  ({ds.path})")
        if len(auth_failed) == len(names):
            print("  ※ 전부 실패했다면 키 값 자체가 틀렸을 수도 있습니다.")
    if other_failed:
        print(f"\n그 밖의 오류로 실패: {other_failed}")
    return 2 if (auth_failed or other_failed) else 0


if __name__ == "__main__":
    sys.exit(main())
