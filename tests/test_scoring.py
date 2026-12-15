"""Tests for the baseline scoring helpers in ``src/scoring.py``."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scoring import (  # noqa: E402
    crps_skill_score,
    empirical_crps,
    poisson_crps,
    segment_constant_rate,
)


class PoissonCRPS(unittest.TestCase):
    def test_rate_zero_scores_the_count(self):
        np.testing.assert_allclose(poisson_crps(0.0, [0, 1, 3]), [0.0, 1.0, 3.0], atol=1e-12)

    def test_hand_computed_value(self):
        # rate 1, y = 0: sum_k (F(k) - 1)^2 over k >= 0.
        from scipy.stats import poisson
        k = np.arange(60)
        expected = np.sum((poisson.cdf(k, 1.0) - 1.0) ** 2)
        self.assertAlmostEqual(float(poisson_crps(1.0, 0)), expected, places=12)

    def test_matches_large_empirical_ensemble(self):
        rng = np.random.default_rng(4)
        rates = np.array([0.02, 0.3, 2.0, 15.0])
        y = np.array([0, 1, 1, 20])
        samples = rng.poisson(rates, size=(200_000, rates.size))
        np.testing.assert_allclose(poisson_crps(rates, y), empirical_crps(samples, y), rtol=0.02, atol=2e-4)

    def test_broadcasting_and_minimum_near_truth(self):
        scores = poisson_crps(np.linspace(0.01, 3, 300)[:, None], np.array([[1]]))
        self.assertEqual(scores.shape, (300, 1))
        best = np.linspace(0.01, 3, 300)[np.argmin(scores[:, 0])]
        self.assertTrue(0.5 < best < 1.5)

    def test_rejects_invalid_input(self):
        for rate, y in [(-1.0, 0), (np.nan, 0), (1.0, -1), (1.0, 0.5)]:
            with self.subTest(rate=rate, y=y):
                with self.assertRaises(ValueError):
                    poisson_crps(rate, y)


class SkillScore(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(crps_skill_score([0.5, 0.5], [1.0, 1.0]), 0.5)
        self.assertAlmostEqual(crps_skill_score([1.0], [1.0]), 0.0)
        self.assertAlmostEqual(crps_skill_score([2.0], [1.0]), -1.0)

    def test_uses_means_not_per_bin_ratios(self):
        self.assertAlmostEqual(crps_skill_score([0.0, 2.0], [1.0, 1.0]), 0.0)

    def test_perfect_reference_gives_nan(self):
        self.assertTrue(np.isnan(crps_skill_score([0.1], [0.0])))

    def test_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            crps_skill_score([1.0, 2.0], [1.0])


class SegmentRate(unittest.TestCase):
    def test_averages_within_segments_and_sweeps(self):
        counts = np.array([[0, 0, 1, 3, 0], [0, 0, 1, 1, 2]])
        segment = np.array([0, 0, 1, 1, 2])
        np.testing.assert_allclose(segment_constant_rate(counts, segment), [0, 0, 1.5, 1.5, 1.0])

    def test_single_sweep(self):
        np.testing.assert_allclose(segment_constant_rate([2, 0, 4], [7, 7, 7]), [2.0, 2.0, 2.0])

    def test_rejects_unlabelled_bins(self):
        with self.assertRaises(ValueError):
            segment_constant_rate([[1, 2, 3]], [0, 0])


if __name__ == "__main__":
    unittest.main()
