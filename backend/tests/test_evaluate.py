import numpy as np

from app.report.evaluate import match_score, rank_rows


def test_자기_날짜가_가장_비슷하면_1위():
    sims = np.array([[0.9, 0.5, 0.1], [0.8, 0.7, 0.2], [0.95, 0.0, 0.1]])
    assert [r["rank"] for r in rank_rows(sims)] == [1, 2, 2]


def test_문장마다_가장_비슷한_조각으로_평균():
    parts = np.array([[1.0, 0.0], [0.0, 1.0]])
    chunks = np.array([[1.0, 0.0], [0.6, 0.8]])
    assert match_score(parts, chunks) == (1.0 + 0.8) / 2
