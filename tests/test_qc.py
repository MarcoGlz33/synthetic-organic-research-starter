"""Tests for ``src/qc.py`` and the bias-current field of the NWB adapter."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qc import (  # noqa: E402
    RESPONSE_FIELDS,
    calibration_consistency,
    state_flags,
    strip_response_fields,
    sweep_qc,
)

GOOD = {
    "pre_noise_rms_mv": 0.04, "post_noise_rms_mv": 0.04, "slow_noise_rms_mv": 0.1,
    "vm_delta_mv": 0.3, "leak_pa": 1.0, "pre_vm_mv": -76.0,
}


class ResponseFields(unittest.TestCase):
    def test_strip_removes_outcomes_only(self):
        meta = dict(GOOD, num_spikes=12, peak_deflection=-3.0)
        stripped = strip_response_fields(meta)
        self.assertFalse(RESPONSE_FIELDS & set(stripped))
        self.assertEqual(stripped, GOOD)
        self.assertIn("num_spikes", meta)  # the input is not modified

    def test_checks_refuse_unstripped_metadata(self):
        with self.assertRaises(ValueError):
            sweep_qc(dict(GOOD, num_spikes=1))
        with self.assertRaises(ValueError):
            state_flags([GOOD], dict(GOOD, peak_deflection=1.0))


class SweepQC(unittest.TestCase):
    def test_good_sweep_passes(self):
        self.assertTrue(sweep_qc(GOOD).passed)

    def test_each_criterion_can_fail(self):
        cases = {
            "pre_noise_rms_mv": 0.08, "post_noise_rms_mv": 0.071, "slow_noise_rms_mv": 0.6,
            "vm_delta_mv": 1.2, "leak_pa": -150.0,
        }
        for key, bad in cases.items():
            with self.subTest(key=key):
                r = sweep_qc(dict(GOOD, **{key: bad}))
                self.assertFalse(r.passed)
                self.assertTrue(r.failures[0].startswith(key))

    def test_boundaries_are_inclusive(self):
        edge = dict(GOOD, pre_noise_rms_mv=0.07, slow_noise_rms_mv=0.5, vm_delta_mv=1.0, leak_pa=100.0)
        self.assertTrue(sweep_qc(edge).passed)

    def test_missing_values_fail(self):
        meta = dict(GOOD)
        meta["slow_noise_rms_mv"] = None
        del meta["vm_delta_mv"]
        r = sweep_qc(meta)
        self.assertFalse(r.passed)
        self.assertEqual(len(r.failures), 2)


class StateFlags(unittest.TestCase):
    def test_stable_state_raises_no_flag(self):
        r = state_flags([GOOD, dict(GOOD, pre_vm_mv=-76.5)], dict(GOOD, pre_vm_mv=-77.0, leak_pa=-6.0))
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.values["pre_vm_mv_shift"], -0.75)
        self.assertAlmostEqual(r.values["leak_pa_shift"], -7.0)

    def test_large_shifts_flag(self):
        r = state_flags([GOOD], dict(GOOD, pre_vm_mv=-73.0, leak_pa=15.0))
        self.assertFalse(r.passed)
        self.assertEqual(len(r.failures), 2)

    def test_no_calibration_means_no_comparison(self):
        self.assertTrue(state_flags([], GOOD).passed)


class CalibrationConsistency(unittest.TestCase):
    def test_similar_counts_pass(self):
        self.assertTrue(calibration_consistency(16, 18).passed)

    def test_development_cell_first_two_noise1_sweeps(self):
        # Sweeps 55 and 57 of specimen 469803127: 38 vs 18 spikes. Exact
        # two-sided p = 0.0105, just above alpha = 0.01, so it does not flag.
        # Recorded as a known weakness of Part C at low counts (qc_rule.md).
        r = calibration_consistency(38, 18)
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.values["p_value"], 0.01045, places=4)

    def test_clear_difference_flags(self):
        r = calibration_consistency(40, 10)
        self.assertFalse(r.passed)
        self.assertLess(r.values["p_value"], 0.01)

    def test_zero_spikes_pass(self):
        self.assertTrue(calibration_consistency(0, 0).passed)

    def test_rejects_negative_counts(self):
        with self.assertRaises(ValueError):
            calibration_consistency(-1, 3)


class AdapterBiasCurrent(unittest.TestCase):
    def test_bias_current_read_from_recording(self):
        f = ROOT / "data/dev_469803127.nwb"
        if not f.exists():
            self.skipTest("Raw recording excluded from distributable; run fetch_sample.py first")
        from src.nwb1 import read_sweep
        s = read_sweep(f, 61, 469803127)
        # Matches Allen sweep metadata leak_pa = -7.985 pA for sweep 61.
        self.assertAlmostEqual(s.bias_current_a * 1e12, -7.985, places=2)
        self.assertEqual(s.current_a[0], 0.0)
        self.assertAlmostEqual(s.total_current_a[0], s.bias_current_a)


if __name__ == "__main__":
    unittest.main()
