"""예측팀 결과 파일 읽기와 기준선 대체를 확인합니다 (DB 없이)."""
from datetime import date

import app.report.predict as predict_mod
from app.report.predict import forecast_rows, model_forecast

CSV = """base_date,h,target_date,q05,q10,q50,q90,q95,model,garch_vol,p_high
2026-11-30,1,2026-12-01,4958,4976,5180,5420,5504,lgbm,67.7,1.0
2026-11-30,2,2026-12-02,4734,4886,5090,5517,5689,lgbm,67.7,1.0
2026-11-30,5,2026-12-07,4571,,5109,,5767,lgbm,67.7,1.0
2026-11-27,1,2026-11-30,1,2,3,4,5,lgbm,,
"""


def test_그날_행만_읽고_범위_중심으로(tmp_path):
    f = tmp_path / "kospi_forecast.csv"
    f.write_text(CSV, encoding="utf-8")
    p = model_forecast("KOSPI", date(2026, 11, 30), 5221.17, forecast_rows(date(2026, 11, 30), "KOSPI", f))
    assert [h["h"] for h in p["horizons"]] == [1, 5]  # D+2 는 리포트에 안 보임
    h1, h5 = p["horizons"]
    assert h1["q50_pct"] == -0.79 and h1["range80"] == [4976.0, 5420.0] and p["direction"] == "down"
    assert h5["range80"] is None and h5["range90"] == [4571.0, 5767.0]  # 빈칸은 구간 없음
    assert p["daily_move_pct"] == 4.3 and p["p_high_pct"] == 100
    assert "5,180" in p["summary"] and "간밤 미국 장은 반영되지 않았습니다" in p["summary"]


def test_파일이_없으면_기준선(monkeypatch, tmp_path):
    monkeypatch.setattr(predict_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(predict_mod, "latest_values",
                        lambda keys, d, n: {keys[0]: [(d, 101.0), (date(2026, 11, 26), 100.0)]})
    p = predict_mod.predict(date(2026, 11, 27))
    assert p["model"] == "baseline-persistence" and p["direction"] == "up" and p["horizons"] == []
    assert "기준선" in p["summary"]


def test_오늘_중앙값이_비면_기준선(monkeypatch, tmp_path):
    (tmp_path / "예측").mkdir()
    (tmp_path / "예측" / "kospi_forecast.csv").write_text(
        CSV.splitlines()[0] + "\n2026-11-27,1,2026-11-30,1,2,,4,5,lgbm,,\n2026-11-27,5,2026-12-04,1,2,3,4,5,lgbm,,\n",
        encoding="utf-8")
    monkeypatch.setattr(predict_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(predict_mod, "latest_values",
                        lambda keys, d, n: {keys[0]: [(d, 101.0), (date(2026, 11, 26), 100.0)]})
    assert predict_mod.predict(date(2026, 11, 27))["model"] == "baseline-persistence"


def test_엑셀_저장_파일도_읽고_조금_낮으면_0퍼센트라도_낮음(tmp_path):
    f = tmp_path / "kospi_forecast.csv"
    f.write_text("﻿" + CSV.replace("4958,4976,5180", "4958,4976,5221"), encoding="utf-8")  # 맨 앞 BOM
    p = model_forecast("KOSPI", date(2026, 11, 30), 5221.17, forecast_rows(date(2026, 11, 30), "KOSPI", f))
    assert p["direction"] == "down" and "0.00% 낮음" in p["summary"]


def test_나스닥은_미국_날짜로_말하고_그날_행이_없으면_비움(monkeypatch, tmp_path):
    (tmp_path / "예측").mkdir()
    (tmp_path / "예측" / "nasdaq_forecast.csv").write_text(
        CSV.splitlines()[0] + "\n2026-12-24,1,2026-12-28,24000,24500,25300,25800,26000,lgbm,20,0.1\n", encoding="utf-8")
    monkeypatch.setattr(predict_mod, "DATA_DIR", tmp_path)
    p = predict_mod.predict_us((date(2026, 12, 24), 25187.15))
    assert "다음 미국 장(12/28)" in p["summary"] and "12/24 종가보다 0.45% 높음" in p["summary"] and "간밤" not in p["summary"] + p["made"]
    assert predict_mod.predict_us((date(2026, 12, 23), 25000.0)) is None and predict_mod.predict_us(None) is None
