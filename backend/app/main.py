"""FastAPI 시작점. 화면(프론트엔드)이 여기로 리포트를 요청합니다.

실행: cd backend && .venv/bin/uvicorn app.main:app --reload
확인: 브라우저에서 http://127.0.0.1:8000/docs
"""
from datetime import date
from functools import lru_cache

import anthropic
from fastapi import FastAPI, HTTPException, Query

from app.config import ANTHROPIC_API_KEY, DATABASE_URL, require
from app.report.graph import generate_report
from app.report.snapshot import build_snapshot

require("DATABASE_URL", DATABASE_URL)  # 키가 없으면 요청 중이 아니라 서버 켤 때 바로 알려 줌
require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)

app = FastAPI(title="RAG Stock Analysis")


@app.get("/health")
def health() -> dict:
    """서버가 켜져 있는지 확인."""
    return {"status": "ok"}


@lru_cache(maxsize=64)
def _cached_report(as_of: date) -> dict:
    """같은 기준일은 한 번만 만듭니다 (Claude 요금 절약).

    shortcut: 서버 메모리에만 저장해 재시작하면 사라짐, 배포하거나 여러 서버를 쓸 때 DB 테이블로 옮기기.
    """
    return generate_report(as_of)


@app.get("/report")
def report(as_of: date = Query(description="기준일 YYYY-MM-DD. 이 날까지 공개된 숫자·문서만 씁니다")) -> dict:
    """기준일의 시황 리포트 JSON (처음 요청은 30초 안팎 걸림)."""
    if as_of > date.today():
        raise HTTPException(400, "기준일은 오늘 이후일 수 없습니다.")
    if not build_snapshot(as_of)["indices"]:
        raise HTTPException(404, "그 기준일에는 시장 데이터가 없습니다.")
    try:
        return _cached_report(as_of)
    except (RuntimeError, anthropic.APIError) as e:
        raise HTTPException(502, f"리포트 생성에 실패했습니다 ({type(e).__name__}). 잠시 뒤 다시 시도해 주세요.") from e
