"""FastAPI 시작점. 화면(프론트엔드)이 여기로 리포트를 요청합니다.

실행: cd backend && .venv/bin/uvicorn app.main:app --reload
확인: 브라우저에서 http://127.0.0.1:8000/docs
"""
from datetime import date

import anthropic
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import ANTHROPIC_API_KEY, DATABASE_URL, FRONTEND_ORIGINS, require
from app.report.graph import generate_report
from app.report.snapshot import build_snapshot, has_close
from app.report.store import load_report, save_report

require("DATABASE_URL", DATABASE_URL)  # 키가 없으면 요청 중이 아니라 서버 켤 때 바로 알려 줌
require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)

app = FastAPI(title="RAG Stock Analysis")
# 다른 주소에서 뜨는 화면(Next.js 등)이 이 API 를 부를 수 있게 허용 (읽기만)
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["GET"])


@app.get("/health")
def health() -> dict:
    """서버가 켜져 있는지 확인."""
    return {"status": "ok"}


def _cached_report(as_of: date) -> dict:
    """같은 기준일은 한 번만 만들어 DB(reports)에 저장합니다 (Claude 요금 절약).

    오늘 날짜는 간밤 미국 장 자료가 아직 다 안 들어왔을 수 있어 저장하지 않고, 검수를 통과한 리포트만 저장합니다.
    """
    if body := load_report(as_of):
        return body
    body = generate_report(as_of)
    if as_of < date.today() and body.get("check", {}).get("passed"):
        save_report(as_of, body)
    return body


@app.get("/report")
def report(as_of: date = Query(description="리포트 날짜 YYYY-MM-DD. 그날 아침 장 시작 전 기준 (어제 장 마감·간밤 미국 장까지)")) -> dict:
    """그날 아침 장 시작 전 전망 리포트 JSON (처음 요청은 1분 안팎 걸림)."""
    if as_of > date.today():
        raise HTTPException(400, "기준일은 오늘 이후일 수 없습니다.")
    if as_of.weekday() >= 5:
        raise HTTPException(400, "주말에는 한국 장이 열리지 않아 아침 리포트가 없습니다.")
    # 지난 날짜는 그날 종가가 있어야 함: 휴장일이거나 자료가 아직 안 들어왔으면 '어제'를 잘못 잡아 저장하게 됨
    if as_of < date.today() and not has_close(as_of):
        raise HTTPException(404, "그 날짜는 한국 장이 열리지 않았거나 아직 시장 자료가 들어오지 않았습니다.")
    if not build_snapshot(as_of)["korea"]:
        raise HTTPException(404, "그 날짜 아침 리포트에 쓸 시장 데이터가 없습니다.")
    try:
        return _cached_report(as_of)
    except (RuntimeError, anthropic.APIError) as e:
        raise HTTPException(502, f"리포트 생성에 실패했습니다 ({type(e).__name__}). 잠시 뒤 다시 시도해 주세요.") from e
