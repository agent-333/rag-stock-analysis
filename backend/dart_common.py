"""OpenDART 호출 공통 기능: 인증키, 호출 간격, 하루 호출 수 관리, 결과 캐싱.

- 인증키는 backend/.env 의 DART_API_KEY 에서 읽습니다.
- 호출 사이에 최소 0.15초를 쉽니다 (OpenDART 하루 20,000건 한도). 여러 호출을 동시에 보내도 시작 간격은 지킵니다.
- 한 번 받은 결과는 data/raw/dart/_cache/ 에 저장해 다시 호출하지 않습니다.
- 오늘 호출한 횟수를 파일에 적어 두고, 상한(기본 19,000건)에 닿으면 멈춥니다.
  '오늘'은 한국 날짜입니다 (OpenDART 한도는 한국 시각 자정에 새로 시작합니다).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from data_paths import BACKEND_DIR, DART_DIR, KRX_DIR

CACHE_DIR = DART_DIR / "_cache"
BASE_URL = "https://opendart.fss.or.kr/api"
MIN_INTERVAL_SEC = 0.15
RETRY_WAIT_SEC = (2, 5, 15, 30, 60)  # 통신 오류 때 다시 시도하기 전 기다리는 시간(초). 시도마다 호출 수 1건으로 셉니다
DEFAULT_MAX_CALLS_PER_DAY = 19_000
KST = timezone(timedelta(hours=9))


def kst_today() -> date:
    """한국 시각 기준 오늘 날짜. 컴퓨터가 다른 시간대에 있어도 OpenDART 한도와 같은 날짜로 셉니다."""
    return datetime.now(KST).date()


class DartLimitReached(Exception):
    """오늘 호출 상한에 도달했습니다. 내일 같은 명령을 다시 실행하면 이어서 받습니다."""


class DartClient:
    """호출 간격·일일 호출 수·캐시를 관리하는 OpenDART 클라이언트."""

    def __init__(self, max_calls_per_day: int = DEFAULT_MAX_CALLS_PER_DAY) -> None:
        load_dotenv(BACKEND_DIR / ".env")
        self.api_key = (os.getenv("DART_API_KEY") or "").strip()
        if not self.api_key:
            raise SystemExit("DART_API_KEY 가 backend/.env 에 없습니다. 키를 입력한 뒤 다시 실행하세요.")
        self.max_calls = max_calls_per_day
        self.session = requests.Session()
        self._last_call = 0.0
        self._lock = threading.Lock()  # 여러 호출을 동시에 보낼 때 간격·호출 수를 한 번에 하나씩만 고칩니다
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._load_counter()

    def _load_counter(self) -> None:
        """한국 날짜 기준 오늘의 호출 수 파일을 읽습니다."""
        self._counter_day = kst_today()
        self._counter_file = CACHE_DIR / f"calls_{self._counter_day:%Y%m%d}.txt"
        self.calls_today = (
            int(self._counter_file.read_text().strip() or 0) if self._counter_file.exists() else 0
        )

    def _request(self, endpoint: str, params: dict[str, str]) -> requests.Response:
        """실제 네트워크 호출. 간격을 지키고 호출 수를 기록합니다."""
        last_error: Exception | None = None
        for attempt in range(1, len(RETRY_WAIT_SEC) + 1):
            with self._lock:  # 호출을 시작하는 시점만 0.15초 간격으로 줄 세웁니다 (응답은 동시에 기다림)
                if kst_today() != self._counter_day:  # 실행 중에 한국 날짜가 바뀌면 호출 수를 새로 셉니다
                    self._load_counter()
                if self.calls_today >= self.max_calls:
                    raise DartLimitReached(f"오늘 {self.calls_today:,}건 호출 - 상한 {self.max_calls:,}건 도달")
                wait = MIN_INTERVAL_SEC - (time.monotonic() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
                self._last_call = time.monotonic()
                self.calls_today += 1
                self._counter_file.write_text(str(self.calls_today))
            try:
                resp = self.session.get(
                    f"{BASE_URL}/{endpoint}",
                    params={"crtfc_key": self.api_key, **params},
                    timeout=30,
                )
                if resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_error = exc
                if isinstance(exc, requests.ConnectionError):
                    # 인터넷이 끊겨 서버에 닿지도 못한 시도는 OpenDART 쪽 호출 수에 잡히지 않으므로 세지 않습니다
                    with self._lock:
                        self.calls_today = max(0, self.calls_today - 1)
                        self._counter_file.write_text(str(self.calls_today))
                time.sleep(RETRY_WAIT_SEC[attempt - 1])
        # 오류 문구에는 요청 주소가 통째로 들어가므로, 인증키를 가린 뒤에만 밖으로 내보냅니다
        safe_error = str(last_error).replace(self.api_key, "***")
        raise RuntimeError(f"{endpoint} {params} 호출 실패: {safe_error}") from None

    def get_json(
        self, endpoint: str, params: dict[str, str], cache_empty: bool = True
    ) -> dict:
        """JSON API를 호출합니다. 캐시에 있으면 네트워크를 쓰지 않습니다.

        cache_empty=False 이면 '자료 없음(013)' 응답은 캐시하지 않습니다
        (아직 공시되지 않은 보고서일 수 있을 때 사용).
        """
        key = "_".join(f"{v}" for _, v in sorted(params.items()))
        cache_file = CACHE_DIR / endpoint.replace(".json", "") / f"{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        body = self._request(endpoint, params).json()
        status = body.get("status")
        if status == "020":
            raise DartLimitReached("OpenDART가 '요청 제한 초과(020)'를 응답했습니다.")
        if status not in ("000", "013"):
            raise RuntimeError(f"OpenDART 오류 {status}: {body.get('message')} ({endpoint} {params})")
        if status == "000" or cache_empty:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        return body

    def corp_codes(self) -> pd.DataFrame:
        """상장사의 종목코드(6자리) ↔ DART 고유번호(8자리) 대응표를 돌려줍니다."""
        cache_file = CACHE_DIR / "corp_codes.csv"
        if cache_file.exists():
            return pd.read_csv(cache_file, dtype=str)
        resp = self._request("corpCode.xml", {})
        if not resp.content.startswith(b"PK"):  # zip이 아니면 오류 메시지
            raise RuntimeError(f"corpCode.xml 오류: {resp.text[:200]}")
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            root = ET.fromstring(zf.read(zf.namelist()[0]))
        rows = [
            {
                "corp_code": (el.findtext("corp_code") or "").strip(),
                "corp_name": (el.findtext("corp_name") or "").strip(),
                "stock_code": (el.findtext("stock_code") or "").strip(),
            }
            for el in root.iter("list")
        ]
        df = pd.DataFrame(rows)
        df = df[df["stock_code"].str.len() == 6].reset_index(drop=True)
        df.to_csv(cache_file, index=False, encoding="utf-8-sig")
        return df


def to_number(series: pd.Series) -> pd.Series:
    """'1,234.5' 같은 문자열을 숫자로 바꿉니다. 빈 값이나 '-' 는 NaN 이 됩니다."""
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def short_code(series: pd.Series) -> pd.Series:
    """종목코드를 6자리 단축코드로 맞춥니다 (KR7005930003 → 005930)."""
    s = series.astype(str).str.strip()
    return s.where(s.str.len() != 12, s.str[3:9])


def latest_krx_file(prefix: str) -> Path | None:
    """data/raw/krx 에서 prefix 로 시작하는 CSV 중 가장 최근 파일을 찾습니다."""
    files = sorted(KRX_DIR.glob(f"{prefix}_*.csv"))
    return files[-1] if files else None


def load_universe(client: DartClient) -> pd.DataFrame:
    """DART에 종목코드가 등록된 회사 목록에 KRX 종목기본정보의 종목명·시장을 붙입니다.

    우선주처럼 DART에 별도 회사로 등록되지 않은 종목코드는 들어가지 않습니다.
    """
    paths = [latest_krx_file(name) for name in ("kospi_info", "kosdaq_info")]
    if any(p is None for p in paths):
        # KRX 종목기본정보가 아직 없으면 DART에 종목코드가 등록된 모든 회사를 대상으로 합니다
        # (상장폐지·코넥스 포함). 시장 구분은 기업개황의 corp_cls 로 나중에 가려냅니다.
        print("KRX 종목기본정보 CSV가 없어 DART 종목코드 목록 전체를 사용합니다.")
        df = client.corp_codes().drop_duplicates("stock_code")
        df = df.assign(stock_name=df["corp_name"], market="")
        return df[["stock_code", "stock_name", "market", "corp_code", "corp_name"]].sort_values("stock_code").reset_index(drop=True)
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype=str)
        frames.append(
            pd.DataFrame(
                {
                    "stock_code": short_code(df["ISU_SRT_CD"]),
                    "stock_name": df["ISU_ABBRV"],
                    "market": df["MKT_TP_NM"],
                }
            )
        )
    krx = pd.concat(frames, ignore_index=True).drop_duplicates("stock_code")
    # DART 목록 전체를 기준으로 두고 KRX의 종목명·시장만 붙입니다.
    # (KRX 기준일 목록만 쓰면 기간 중 상장폐지된 종목이 빠져 생존 편향이 생깁니다.)
    merged = client.corp_codes().drop_duplicates("stock_code").merge(krx, on="stock_code", how="left")
    merged["stock_name"] = merged["stock_name"].fillna(merged["corp_name"])
    merged["market"] = merged["market"].fillna("")
    cols = ["stock_code", "stock_name", "market", "corp_code", "corp_name"]
    return merged[cols].sort_values("stock_code").reset_index(drop=True)
