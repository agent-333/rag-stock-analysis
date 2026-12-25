"""데이터 저장 위치를 한곳에서 정합니다.

받은 데이터는 용량이 커서(1~2GB) 레포·OneDrive 밖에 둡니다.
- 기본 위치: 다운로드 폴더의 rag-stock-data  (예: C:\\Users\\이름\\Downloads\\rag-stock-data)
- 바꾸려면 backend/.env 에 DATA_DIR=원하는경로 를 적습니다.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR") or Path.home() / "Downloads" / "rag-stock-data")
KRX_DIR = DATA_DIR / "raw" / "krx"
DART_DIR = DATA_DIR / "raw" / "dart"
PROCESSED_DIR = DATA_DIR / "processed"
