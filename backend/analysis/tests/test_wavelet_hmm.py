"""웨이블릿 코히어런스와 2국면 HMM 구현을 답을 아는 예제로 검산합니다.

실행: python -m unittest backend/analysis/tests/test_wavelet_hmm.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hmm  # noqa: E402
import wavelet  # noqa: E402


def at_period(res: dict, period: float, values: np.ndarray) -> np.ndarray:
    """주어진 주기에 가장 가까운 행에서, 끝부분 영향이 없는 구간의 값만 꺼냅니다."""
    i = int(np.argmin(np.abs(res["period"] - period)))
    return values[i][res["valid"][i]]


class WaveletTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        self.t = np.arange(2000)

    def test_power_peaks_at_true_period(self) -> None:
        """주기 32일짜리 사인파는 변환 크기가 주기 32 근처에서 가장 큽니다."""
        scales = wavelet.make_scales(4, 256)
        w = wavelet.cwt(np.sin(2 * np.pi * self.t / 32), scales)
        power = (np.abs(w) ** 2 / scales[:, None]).mean(axis=1)
        peak = scales[int(np.argmax(power))] * wavelet.FOURIER_FACTOR
        self.assertAlmostEqual(peak, 32, delta=3)

    def test_same_series_is_one(self) -> None:
        """자기 자신과의 코히어런스는 1입니다."""
        x = self.rng.standard_normal(2000)
        res = wavelet.coherence(x, x)
        self.assertTrue(np.allclose(res["coh"][res["valid"]], 1, atol=1e-8))

    def test_independent_noise_is_low(self) -> None:
        """무관한 두 잡음의 코히어런스는 낮고, 기준선(95% 분위수)을 넘는 비율은 5% 안팎입니다."""
        thr = wavelet.noise_threshold(2000, 40, seed=1)
        res = wavelet.coherence(self.rng.standard_normal(2000), self.rng.standard_normal(2000))
        coh = np.where(res["valid"], res["coh"], np.nan)
        self.assertLess(np.nanmean(coh), 0.5)
        self.assertLess(np.nanmean(coh > thr[:, None]) , 0.15)

    def test_shared_cycle_is_high_only_there(self) -> None:
        """주기 32일 성분만 공유하면 그 주기에서만 코히어런스가 높습니다."""
        common = np.sin(2 * np.pi * self.t / 32)
        x = common + 0.5 * self.rng.standard_normal(2000)
        y = common + 0.5 * self.rng.standard_normal(2000)
        res = wavelet.coherence(x, y)
        self.assertGreater(at_period(res, 32, res["coh"]).mean(), 0.85)
        self.assertLess(at_period(res, 6, res["coh"]).mean(), 0.5)

    def test_phase(self) -> None:
        """같은 방향이면 위상 0, 반대 방향이면 ±π, 4분의 1 주기 차이면 ±π/2 입니다."""
        x = np.sin(2 * np.pi * self.t / 32) + 0.1 * self.rng.standard_normal(2000)
        same = at_period(wavelet.coherence(x, x), 32, wavelet.coherence(x, x)["phase"])
        res = wavelet.coherence(x, -x)
        opposite = np.abs(at_period(res, 32, res["phase"]))
        res = wavelet.coherence(x, np.sin(2 * np.pi * (self.t - 8) / 32))
        quarter = np.abs(at_period(res, 32, res["phase"]))
        self.assertAlmostEqual(float(np.abs(same).mean()), 0, delta=0.05)
        self.assertAlmostEqual(float(opposite.mean()), np.pi, delta=0.05)
        self.assertAlmostEqual(float(quarter.mean()), np.pi / 2, delta=0.15)


class HmmTest(unittest.TestCase):
    def test_recovers_two_regimes(self) -> None:
        """평온(표준편차 1)과 고변동성(표준편차 4) 국면을 섞어 만든 자료에서 국면과 모수를 되찾습니다."""
        rng = np.random.default_rng(3)
        state, s = np.empty(4000, dtype=int), 0
        for i in range(4000):
            s = s if rng.random() < (0.99 if s == 0 else 0.96) else 1 - s
            state[i] = s
        sd = np.where(state == 1, 4.0, 1.0)
        x1 = rng.standard_normal(4000) * sd
        x2 = -0.6 * x1 + rng.standard_normal(4000) * sd * 0.8  # 두 번째 변수는 반대로 움직임
        res = hmm.fit(np.column_stack([x1, x2]))
        self.assertGreater(((res["smoothed"] > 0.5) == (state == 1)).mean(), 0.95)
        self.assertAlmostEqual(float(np.sqrt(res["covs"][0][0, 0])), 1.0, delta=0.1)
        self.assertAlmostEqual(float(np.sqrt(res["covs"][1][0, 0])), 4.0, delta=0.4)
        self.assertAlmostEqual(float(res["trans"][0, 0]), 0.99, delta=0.01)
        self.assertLess(res["covs"][1][0, 1], 0)

    def test_filtered_uses_only_past(self) -> None:
        """필터 확률은 그날 이후의 값을 바꿔도 변하지 않습니다(모수가 같을 때)."""
        rng = np.random.default_rng(4)
        x = rng.standard_normal((600, 2))
        x[300:400] *= 4
        res = hmm.fit(x)
        b1 = hmm._emission(x, res["means"], res["covs"])
        y = x.copy()
        y[450:] = rng.standard_normal((150, 2)) * 5
        b2 = hmm._emission(y, res["means"], res["covs"])
        f1 = hmm._forward_backward(b1, res["trans"], res["start"])[0]
        f2 = hmm._forward_backward(b2, res["trans"], res["start"])[0]
        self.assertTrue(np.allclose(f1[:450], f2[:450]))


if __name__ == "__main__":
    unittest.main()
