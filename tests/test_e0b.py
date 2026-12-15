"""Tests for the E0b harness (``src/e0b.py``) and stimulus layout (``src/stimulus.py``).

Only synthetic data, the eligibility lock (metadata) and development cell
469803127 are used. No cohort response is read.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e0b import CohortAccessError, load_cell, score_target, select_sweeps  # noqa: E402
from src.stimulus import current_segments, noise_layout  # noqa: E402

FS = 200_000.0
DEV = ROOT / "data/dev_469803127.nwb"


def synthetic_stimulus(fs=1000.0):
    """Allen-like layout at a low rate: pulse at 5 ms, epochs at 2.02, 10.02, 18.02 s."""
    n = int(28.02 * fs)
    i = np.zeros(n)
    i[int(0.005 * fs):int(0.015 * fs)] = 50e-12
    for start, mean in ((2.02, 30e-12), (10.02, 60e-12), (18.02, 90e-12)):
        a = int(round(start * fs))
        i[a:a + int(3 * fs)] = mean
    return i


class Layout(unittest.TestCase):
    def test_segments_and_layout(self):
        fs = 1000.0
        stim = synthetic_stimulus(fs)
        self.assertEqual(len(current_segments(stim, min_samples=5)), 4)
        layout = noise_layout(stim, fs)
        self.assertEqual(layout.scored_start, 2020)
        self.assertEqual(layout.scored_stop, 21020)
        edges, segment = layout.bins(0.020)
        self.assertEqual(len(edges) - 1, 950)
        np.testing.assert_array_equal(np.bincount(segment), [150, 250, 150, 250, 150])

    def test_rejects_unexpected_layout(self):
        stim = synthetic_stimulus()
        stim[int(10.02 * 1000):int(13.02 * 1000)] = 0.0
        with self.assertRaises(ValueError):
            noise_layout(stim, 1000.0)


class Selection(unittest.TestCase):
    def test_eligible_cell_gets_first_passing_sweeps(self):
        calib, pred = select_sweeps(395785266, 2)
        self.assertEqual(calib, [73, 75])  # sweep 71 failed Part A
        self.assertEqual(pred, [72, 74, 76, 78])

    def test_ineligible_budget_raises(self):
        with self.assertRaises(ValueError):
            select_sweeps(313861828, 2)
        with self.assertRaises(ValueError):
            select_sweeps(320207387, 0)
        self.assertEqual(select_sweeps(313861828, 1)[0], [42])


class Scoring(unittest.TestCase):
    segment = np.repeat([0, 1, 2], 4)
    observed = np.array([0, 0, 1, 0, 0, 0, 0, 0, 2, 1, 0, 1])

    def test_baselines_and_skill(self):
        calib = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]])
        perfect = np.tile(self.observed, (5, 1))
        r = score_target(perfect, self.observed, self.segment, calibration_counts=calib)
        self.assertEqual(r["method_crps"], 0.0)
        self.assertAlmostEqual(r["skill_vs_B0_always_silent"], 1.0)
        self.assertAlmostEqual(r["B0_always_silent_crps"], self.observed.mean())
        self.assertAlmostEqual(r["skill_vs_B2_target_rate"], 1.0)
        self.assertNotIn("B1_population_rate_crps", r)

    def test_rate_forecast_equals_b2_when_it_is_b2(self):
        calib = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 1, 0]])
        from src.scoring import segment_constant_rate
        rate = segment_constant_rate(calib, self.segment)
        r = score_target(rate, self.observed, self.segment, calibration_counts=calib, population_rate=rate)
        self.assertAlmostEqual(r["skill_vs_B2_target_rate"], 0.0)
        self.assertAlmostEqual(r["skill_vs_B1_population_rate"], 0.0)

    def test_rejects_bad_forecast_shape(self):
        with self.assertRaises(ValueError):
            score_target(np.zeros((2, 2, 2)), self.observed, self.segment)


class Loading(unittest.TestCase):
    def test_cohort_responses_are_latched(self):
        with self.assertRaises(CohortAccessError):
            load_cell(ROOT / "data/cohort/469800845.nwb", 469800845, [50])

    def test_development_cell_loads_with_bias(self):
        if not DEV.exists():
            self.skipTest("Raw recording excluded from distributable; run fetch_sample.py first")
        cell = load_cell(DEV, 469803127, [55, 61])
        self.assertEqual(int(cell[55].counts.sum()), 38)
        self.assertEqual(int(cell[61].counts.sum()), 9)
        s = cell[61]
        self.assertEqual(s.total_current_a.size, int(20.0 * 10_000))
        # The 1 s lead has no stimulus, so the input there is the bias alone.
        np.testing.assert_allclose(s.total_current_a[: s.lead_steps], s.bias_current_a, atol=1e-18)
        self.assertAlmostEqual(s.bias_current_a * 1e12, -7.985, places=2)

    def test_stimulus_only_load_skips_responses(self):
        if not DEV.exists():
            self.skipTest("Raw recording excluded from distributable; run fetch_sample.py first")
        cell = load_cell(DEV, 469803127, [56], load_responses=False)
        self.assertIsNone(cell[56].counts)


if __name__ == "__main__":
    unittest.main()
