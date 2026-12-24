"""GFEVD 구현을 작은 예제로 검산합니다. 실행: python -m unittest discover -s backend/analysis/tests"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from statsmodels.tsa.api import VAR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gfevd import connectedness, fit_var, gfevd, ma_coefs  # noqa: E402


def simulate(a: np.ndarray, chol: np.ndarray, t: int = 4000, seed: int = 0) -> np.ndarray:
    """VAR(1) y_t = a @ y_{t-1} + chol @ z_t 를 만들어 냅니다."""
    rng = np.random.default_rng(seed)
    y = np.zeros((t, a.shape[0]))
    for i in range(1, t):
        y[i] = a @ y[i - 1] + chol @ rng.standard_normal(a.shape[0])
    return y


class GfevdTest(unittest.TestCase):
    def test_independent_series_have_zero_connectedness(self) -> None:
        """서로 영향이 없고 충격도 독립이면 분해 표는 단위행렬, 전체 연결성은 0."""
        coefs = np.diag([0.5, 0.2, -0.3])[None]
        theta = gfevd(coefs, np.diag([1.0, 2.0, 0.5]), 10)
        np.testing.assert_allclose(theta, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(connectedness(theta)["total"], 0.0)

    def test_rows_sum_to_one_and_net_sums_to_zero(self) -> None:
        coefs = np.array([[[0.4, 0.2], [0.1, 0.3]]])
        sigma = np.array([[1.0, 0.6], [0.6, 2.0]])
        theta = gfevd(coefs, sigma, 10)
        np.testing.assert_allclose(theta.sum(axis=1), 1.0)
        c = connectedness(theta)
        self.assertAlmostEqual(float(c["net"].sum()), 0.0, places=10)
        self.assertAlmostEqual(c["total"], float(c["to"].mean()))
        self.assertAlmostEqual(c["total"], float(c["from"].mean()))
        np.testing.assert_allclose(c["pairwise"], -c["pairwise"].T)

    def test_hand_computed_two_variable_case(self) -> None:
        """계수가 0 이면 H 와 상관없이 theta_ij = sigma_ij^2 / (sigma_ii * sigma_jj) 를 행 정규화한 값."""
        sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
        theta = gfevd(np.zeros((1, 2, 2)), sigma, 10)
        expected = np.array([[1.0, 0.25], [0.25, 1.0]]) / 1.25
        np.testing.assert_allclose(theta, expected)
        self.assertAlmostEqual(connectedness(theta)["total"], 20.0)

    def test_one_way_spillover_direction(self) -> None:
        """변수 0 이 변수 1 에 영향을 주기만 하면 변수 0 의 NET 이 양수."""
        coefs = np.array([[[0.5, 0.0], [0.6, 0.2]]])
        c = connectedness(gfevd(coefs, np.eye(2), 10))
        self.assertGreater(c["net"][0], 0)
        self.assertLess(c["net"][1], 0)
        self.assertGreater(c["pairwise"][0, 1], 0)

    def test_matches_orthogonal_fevd_when_shocks_uncorrelated(self) -> None:
        """잔차 공분산이 대각이면 일반화 분해는 직교(촐레스키) 분해와 같아야 합니다(statsmodels 와 비교)."""
        a = np.array([[0.5, 0.1, 0.0], [0.2, 0.3, 0.1], [0.0, 0.2, 0.4]])
        y = simulate(a, np.eye(3))
        res = VAR(y).fit(1, trend="c")
        sigma = np.diag(np.diag(res.sigma_u))
        theta = gfevd(res.coefs, sigma, 10)
        psi = ma_coefs(res.coefs, 10)
        p = np.sqrt(sigma)
        num = sum((psi[h] @ p) ** 2 for h in range(10))
        np.testing.assert_allclose(theta, num / num.sum(axis=1, keepdims=True), atol=1e-12)
        np.testing.assert_allclose(psi, res.ma_rep(9), atol=1e-12)

    def test_fit_var_matches_statsmodels(self) -> None:
        a = np.array([[0.5, 0.1], [0.2, 0.3]])
        y = simulate(a, np.linalg.cholesky(np.array([[1.0, 0.4], [0.4, 1.5]])), t=1500, seed=1)
        for p in (1, 2):
            res = VAR(y).fit(p, trend="c")
            coefs, sigma = fit_var(y, p)
            np.testing.assert_allclose(coefs, res.coefs, atol=1e-8)
            np.testing.assert_allclose(sigma, res.sigma_u, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
