"""FastAPI 시작점. 화면(프론트엔드)이 여기로 리포트를 요청합니다.

실행: cd backend && .venv/bin/uvicorn app.main:app --reload
확인: 브라우저에서 http://127.0.0.1:8000/docs
"""
from datetime import date, datetime, timedelta, timezone

import anthropic
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import ANTHROPIC_API_KEY, DATABASE_URL, FRONTEND_ORIGINS, require
from app.report.charts import build_charts
from app.report.graph import generate_report
from app.report.predict import last_us_close, predict, predict_us, track_record
from app.report.scores import daily_scores
from app.report.snapshot import build_snapshot, has_close
from app.report.store import load_report, save_report

require("DATABASE_URL", DATABASE_URL)  # 키가 없으면 요청 중이 아니라 서버 켤 때 바로 알려 줌
require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)

KST = timezone(timedelta(hours=9))  # 한국은 서머타임이 없어 +9시간 고정
PREVIEW_HOUR = 19  # 다음 날 리포트 미리보기를 여는 시각: 저녁 6시 자동 수집이 끝난 뒤
app = FastAPI(title="RAG Stock Analysis")
# 다른 주소에서 뜨는 화면(Next.js 등)이 이 API 를 부를 수 있게 허용 (읽기만)
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["GET"])


@app.get("/health")
def health() -> dict:
    """서버가 켜져 있는지 확인."""
    return {"status": "ok"}


def _now() -> datetime:
    """한국 시각 (서버가 다른 시간대에 있어도 한국 아침 기준)."""
    return datetime.now(KST)


def _today() -> date:
    return _now().date()


def _cached_report(as_of: date) -> dict:
    """같은 기준일은 한 번만 만들어 DB(reports)에 저장합니다 (Claude 요금 절약).

    오늘 날짜와 미리보기는 자료가 아직 다 안 들어왔을 수 있어 저장하지 않고, 검수를 통과한 리포트만 저장합니다.
    """
    if body := load_report(as_of):
        return body
    body = generate_report(as_of)
    if as_of < _today() and body.get("check", {}).get("passed"):
        save_report(as_of, body)
    return body


def _numbers_only(as_of: date) -> dict:
    """AI 글 없이 코드로 계산되는 칸만 (시장 숫자·예측). 리포트와 칸 이름이 같고 one_line 이 없습니다. Claude 요금 없음."""
    snap = build_snapshot(as_of)
    base = date.fromisoformat(snap["base_date"])
    return {"format": "numbers", "as_of": as_of.isoformat(), "base_date": snap["base_date"],
            **{k: snap[k] for k in ("korea", "flows", "macro", "overnight", "filings")},
            "prediction": predict(base, "KOSPI"), "evidence": {"record": track_record(base)}}


def extras(as_of: date) -> dict:
    """저장된 리포트에도 붙이는 칸: 다음 미국 장 NASDAQ 예측과 AI 점수. 자료가 없는 날은 None. Claude 요금 없음."""
    us = last_us_close(as_of)
    return {"prediction_us": predict_us(us), "scores": daily_scores(as_of, us and us[0])}


def check_date(as_of: date) -> None:
    """그 날짜 아침 리포트를 만들 수 있는지 봅니다. 안 되면 이유를 담은 HTTPException (app.daily 도 같이 씀)."""
    today = _today()
    if as_of.weekday() >= 5:
        raise HTTPException(400, "주말에는 한국 장이 열리지 않아 아침 리포트가 없습니다.")
    if as_of > today:  # 미리보기: 다음 평일 하루만, 오늘 장 자료가 들어온 뒤에만
        if as_of > today + timedelta(days=7 - today.weekday() if today.weekday() >= 4 else 1):
            raise HTTPException(400, "아직 만들 수 없는 날짜입니다. 다음 평일 아침 리포트까지만 미리 볼 수 있습니다.")
        # shortcut: 휴장일 목록이 없어 공휴일 낮에도 저녁까지 기다리게 함 → 거래소 휴장일 목록을 넣으면 정확해짐
        if today.weekday() < 5 and _now().hour < PREVIEW_HOUR:
            raise HTTPException(400, f"내일 리포트는 오늘 장 자료가 들어온 뒤(저녁 {PREVIEW_HOUR - 12}시부터) 미리 볼 수 있습니다.")
    # 지난 날짜는 그날 종가가 있어야 함: 휴장일이거나 자료가 아직 안 들어왔으면 '어제'를 잘못 잡아 저장하게 됨
    if as_of < today and not has_close(as_of):
        raise HTTPException(404, "그 날짜는 한국 장이 열리지 않았거나 아직 시장 자료가 들어오지 않았습니다.")
    snap = build_snapshot(as_of)
    if not snap["korea"]:
        raise HTTPException(404, "그 날짜 아침 리포트에 쓸 시장 데이터가 없습니다.")
    # shortcut: 오늘은 휴장일 목록 없이 '어제' 종가와의 날짜 차이로만 자료가 묵었는지 봄.
    # 설·추석·연말 연휴 다음 첫 거래일 아침엔 거절됨 → 거래소 휴장일 목록을 넣으면 정확해짐
    if as_of >= today and (as_of - date.fromisoformat(snap["base_date"])).days > 4:
        raise HTTPException(503, f"시장 자료가 {snap['base_date']}까지만 있어 오늘 아침 리포트를 만들 수 없습니다. "
                                 "자료를 업데이트한 뒤 다시 시도해 주세요.")


@app.get("/report")
def report(as_of: date = Query(description="리포트 날짜 YYYY-MM-DD. 그날 아침 장 시작 전 기준 (어제 장 마감·간밤 미국 장까지)"),
           make: bool = Query(True, description="false 면 새로 만들지 않습니다: 저장된 리포트를 주고, 없으면 숫자 칸만 줍니다 (Claude 요금 없음)")) -> dict:
    """그날 아침 장 시작 전 전망 리포트 JSON (처음 요청은 1분 안팎 걸림)."""
    check_date(as_of)
    if not make:
        return {**(load_report(as_of) or _numbers_only(as_of)), **extras(as_of)}
    try:
        return {**_cached_report(as_of), **extras(as_of)}
    except (RuntimeError, anthropic.APIError) as e:
        raise HTTPException(502, f"리포트 생성에 실패했습니다 ({type(e).__name__}). 잠시 뒤 다시 시도해 주세요.") from e


@app.get("/charts")
def charts(as_of: date = Query(description="리포트 날짜 YYYY-MM-DD")) -> dict:
    """화면 그래프 값: 최근 20거래일 변화 7종과 KOSPI 종가. DB에서 계산하고 Claude 는 쓰지 않습니다."""
    check_date(as_of)
    return build_charts(as_of)
