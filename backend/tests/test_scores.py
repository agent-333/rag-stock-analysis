"""AI 점수 표 읽기: 한국은 리포트 날짜, 미국은 그 전 거래일 줄만 (DB 없이)."""
import zipfile
from datetime import date

import app.report.scores as scores


def test_날짜를_맞춰_읽고_빈칸은_비움(monkeypatch, tmp_path):
    d = tmp_path / "피처 (2026.12.26)"
    d.mkdir()
    cols = "date,head_llm_dir_composite,head_llm_risk_outlook,head_llm_uncert_outlook"
    for name, inner, rows in (("KOSPI_x_v1.1_y.zip", "daily_kospi_head.csv", "2026-12-01,0.5,1.0,\n2026-12-02,0.9,3.0,3.0"),
                              ("NASDAQ_x_v1.2_y.zip", "daily_nasdaq_head_3y_llm.csv", "2026-11-30,-0.1,0.0,1.2\n2026-12-01,0.7,3.0,3.0")):
        with zipfile.ZipFile(d / name, "w") as z:
            z.writestr(inner, "\ufeff" + cols + "\n" + rows + "\n")
    monkeypatch.setattr(scores, "DATA_DIR", tmp_path)
    scores._table.cache_clear()
    got = {r["name"]: (r["한국"], r["미국"]) for r in scores.daily_scores(date(2026, 12, 1), date(2026, 11, 30))}
    assert got["글의 분위기"] == (0.5, -0.1) and got["위험을 말하는 정도"] == (1.0, 0.0)  # 0점은 빈칸이 아님
    assert got["불확실하다는 정도"] == (None, 1.2) and got["기업 실적"] == (None, None)  # 재무 파일이 없으면 비움
    assert scores.daily_scores(date(2026, 12, 28), date(2026, 12, 24)) is None
    scores._table.cache_clear()
