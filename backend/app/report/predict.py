"""예측 모델이 들어오는 자리. 약속한 모양: predict(base_date, index) -> dict.

예측팀(용주) 결과 파일 약속: DATA_DIR/예측/{index 소문자}_forecast.csv
  열: base_date, h, target_date, q05, q10, q50, q90, q95, model, garch_vol, p_high
  - base_date 장 마감까지의 자료로 낸 h거래일 뒤 예측 (q는 지수 포인트 분위수, 빈칸 허용)
  - garch_vol: 다음 날 예상 변동성(연율 %), p_high: 고변동성 국면 확률(0~1)
  base_date 장 마감 기준이라 그날 밤 미국 장은 들어 있지 않습니다.
  nasdaq_forecast.csv 의 날짜는 미국 거래일이고, base_date 미국 장 마감까지의 자료로 낸 값입니다.
파일이나 그날 행이 없으면 '직전 방향 유지' 기준선으로 대신합니다.
"""
import csv
import math
from datetime import date, timedelta
from pathlib import Path

from app.config import DATA_DIR
from app.report.snapshot import INDICES, latest_values

SHOW_H = (1, 5, 10)  # 리포트에 보여 줄 예측 기간: 오늘(D+1), 1주 뒤, 2주 뒤


def forecast_rows(base_date: date, index: str, path: Path | None = None) -> list[dict]:
    """결과 파일에서 base_date 행만 h 순서로 (파일이 없으면 빈 목록)."""
    path = path or DATA_DIR / "예측" / f"{index.lower()}_forecast.csv"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig") as f:  # 엑셀로 저장한 파일 맨 앞 BOM 표시도 읽음
        rows = [r for r in csv.DictReader(f) if r["base_date"] == base_date.isoformat()]
    return sorted(rows, key=lambda r: int(r["h"]))


def _num(x: str | None) -> float | None:
    return float(x) if x not in (None, "") else None


def _range(lo: float | None, hi: float | None) -> list[float] | None:
    return [lo, hi] if lo is not None and hi is not None else None


def summary_text(p: dict) -> str:
    """예측 칸 문장 (숫자는 코드가 넣음, LLM 안 거침)."""
    if not p["horizons"] or p["horizons"][0]["h"] != 1:
        return "예측 모델 결과가 없어 '어제 방향이 이어진다'는 단순 기준선만 참고로 표시합니다."
    h1, us = p["horizons"][0], p["index"] == "NASDAQ"
    word = "높음" if p["direction"] == "up" else "낮음"  # 0.00%처럼 반올림돼도 방향과 같은 말
    md = lambda d: d[5:].replace("-", "/")
    t = md(h1["target_date"])
    when, prev = (f"다음 미국 장({t})", f"{md(p['base_date'])} 종가") if us else (f"오늘({t})", "어제 종가")
    s = f"{when} {p['index']} 예측 중앙값 {h1['q50']:,.0f} ({prev}보다 {abs(h1['q50_pct']):.2f}% {word})."
    for key, label in (("range80", "80%"), ("range90", "90%")):
        if h1[key]:
            s += f" {label} 구간 {h1[key][0]:,.0f}~{h1[key][1]:,.0f}."
    if p.get("daily_move_pct"):
        s += f" 하루 예상 움직임 ±{p['daily_move_pct']}%"
        s += f", 고변동성 국면 확률 {p['p_high_pct']:.0f}%." if p.get("p_high_pct") is not None else "."
    return s + (f" {md(p['base_date'])} 미국 장 마감까지의 자료로 낸 값입니다." if us else
                " 어제 장 마감 기준 모델이라 간밤 미국 장은 반영되지 않았습니다.")


def model_forecast(index: str, base_date: date, base_close: float, rows: list[dict]) -> dict:
    """결과 파일 행 → 리포트 예측 칸 (방향보다 범위 중심)."""
    pct = lambda v: round((v / base_close - 1) * 100, 2)
    horizons = []
    for r in rows:
        if int(r["h"]) not in SHOW_H or _num(r["q50"]) is None:
            continue
        q = {k: _num(r.get(k)) for k in ("q05", "q10", "q50", "q90", "q95")}
        horizons.append({"h": int(r["h"]), "target_date": r["target_date"], "q50": q["q50"], "q50_pct": pct(q["q50"]),
                         "range80": _range(q["q10"], q["q90"]), "range90": _range(q["q05"], q["q95"])})
    vol, p_high = _num(rows[0].get("garch_vol")), _num(rows[0].get("p_high"))
    h1 = next((h for h in horizons if h["h"] == 1), None)
    p = {"index": index, "model": rows[0]["model"], "base_date": base_date.isoformat(), "base_close": base_close,
         "made": "기준일 미국 장 마감 후" if index == "NASDAQ" else "기준일 장 마감 후 (간밤 미국 장 미반영)",
         "direction": None if h1 is None else ("up" if h1["q50"] >= base_close else "down"),
         "horizons": horizons,
         "daily_move_pct": round(vol / math.sqrt(252), 1) if vol else None,
         "p_high_pct": round(p_high * 100) if p_high is not None else None}
    return {**p, "summary": summary_text(p)}


def track_record(base_date: date, index: str = "KOSPI", path: Path | None = None) -> dict | None:
    """base_date 까지 결과가 나온 하루 예측(h=1)의 성적. 그날 아침에 알 수 있던 것만 셉니다."""
    path = path or DATA_DIR / "예측" / f"{index.lower()}_forecast.csv"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["h"] == "1" and r["target_date"] <= base_date.isoformat()]
    close = {d.isoformat(): v for d, v in latest_values([INDICES[index]], base_date, 1000)[INDICES[index]]}
    done = [(close[r["base_date"]], close[r["target_date"]], *(float(r[k]) for k in ("q05", "q50", "q95"))) for r in rows
            if r["base_date"] in close and r["target_date"] in close and r["q05"] and r["q50"] and r["q95"]]
    if not done:
        return None
    pct = lambda hits: round(sum(hits) / len(done) * 100, 1)
    return {"n": len(done), "in90_pct": pct(lo <= y <= hi for _, y, lo, _, hi in done),
            "hit_pct": pct((q50 >= x) == (y >= x) for x, y, _, q50, _ in done), "up_pct": pct(y >= x for x, y, *_ in done)}


def predict(base_date: date, index: str = "KOSPI") -> dict:
    """base_date 장 마감까지의 자료로 낸 예측. 예측팀 결과 파일이 있으면 그 값, 없으면 기준선."""
    vals = latest_values([INDICES[index]], base_date, 2)[INDICES[index]]
    rows = forecast_rows(base_date, index)
    # 오늘(D+1) 중앙값이 있어야 모델 칸을 씀 (없으면 방향·문장이 비어 헷갈림)
    if vals and vals[0][0] == base_date and any(int(r["h"]) == 1 and _num(r["q50"]) is not None for r in rows):
        return model_forecast(index, base_date, vals[0][1], rows)
    # shortcut: '직전 하루 방향이 이어진다'는 단순 기준선, 예측팀 파일에 그날 행이 없을 때만
    direction = None if len(vals) < 2 else ("up" if vals[0][1] >= vals[1][1] else "down")
    p = {"index": index, "model": "baseline-persistence", "base_date": base_date.isoformat(),
         "direction": direction, "horizons": []}
    return {**p, "summary": summary_text(p)}


def last_us_close(report_date: date) -> tuple[date, float] | None:
    """리포트 날짜 아침 전에 끝난 마지막 미국 장의 (날짜, NASDAQ 종가)."""
    key = INDICES["NASDAQ"]
    vals = latest_values([key], report_date - timedelta(days=1), 1, available_by=report_date)[key]
    return vals[0] if vals else None


def predict_us(us: tuple[date, float] | None) -> dict | None:
    """다음에 열릴 미국 장의 NASDAQ 예측 (us = last_us_close). 결과 파일에 그날 행이 없으면 None (기준선으로 대신하지 않음)."""
    rows = forecast_rows(us[0], "NASDAQ") if us else []
    if not any(int(r["h"]) == 1 and _num(r["q50"]) is not None for r in rows):
        return None
    return model_forecast("NASDAQ", us[0], us[1], rows)
