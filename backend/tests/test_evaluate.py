import numpy as np

from app.report.evaluate import match_score, outlook_row, rank_rows


def test_자기_날짜가_가장_비슷하면_1위():
    sims = np.array([[0.9, 0.5, 0.1], [0.8, 0.7, 0.2], [0.95, 0.0, 0.1]])
    assert [r["rank"] for r in rank_rows(sims)] == [1, 2, 2]


def test_문장마다_가장_비슷한_조각으로_평균():
    parts = np.array([[1.0, 0.0], [0.0, 1.0]])
    chunks = np.array([[1.0, 0.0], [0.6, 0.8]])
    assert match_score(parts, chunks) == (1.0 + 0.8) / 2


def test_전망_채점은_방향과_구간():
    pred = {"model": "lgbm", "direction": "down",
            "horizons": [{"h": 1, "range80": [95.0, 105.0], "range90": [90.0, 110.0]}]}
    r = outlook_row(pred, base_close=100.0, actual=106.0)
    assert r["actual_dir"] == "up" and r["hit"] is False and r["in80"] is False and r["in90"] is True
    base = outlook_row({"model": "baseline-persistence", "direction": None, "horizons": []}, 100.0, 99.0)
    assert base["hit"] is None and base["in90"] is None
