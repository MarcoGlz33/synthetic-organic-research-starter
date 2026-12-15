"""Tests for ``src/spikes.py`` on synthetic voltage traces with known spikes."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.spikes import detect_spikes, smoothed_dvdt  # noqa: E402

FS = 200_000.0


def synthetic_trace(spike_times_s, duration_s=1.0, noise_v=0.0, seed=0, rest_v=-0.075):
    """Resting trace with stereotyped action potentials starting at given times.

    Each spike: 0.4 ms linear rise from -35 mV to +40 mV, then a 1 ms fall to
    -45 mV and a 5 ms exponential recovery. The threshold crossing is at the
    start of the rise.
    """
    n = int(round(duration_s * FS))
    v = np.full(n, rest_v)
    rise, fall = int(0.4e-3 * FS), int(1e-3 * FS)
    rec = np.arange(int(5e-3 * FS)) / FS
    for t in spike_times_s:
        k = int(round(t * FS))
        pre = np.linspace(rest_v, -0.035, int(2e-3 * FS))
        v[k - pre.size:k] = pre
        v[k:k + rise] = np.linspace(-0.035, 0.040, rise)
        v[k + rise:k + rise + fall] = np.linspace(0.040, -0.045, fall)
        tail = rest_v + (-0.045 - rest_v) * np.exp(-rec / 1e-3)
        v[k + rise + fall:k + rise + fall + tail.size] = tail
    if noise_v:
        v = v + np.random.default_rng(seed).normal(scale=noise_v, size=n)
    return v


class SmoothedDerivative(unittest.TestCase):
    def test_exact_on_a_ramp(self):
        v = np.arange(1000) * 1e-6  # 1 uV per sample = 0.2 V/s at 200 kHz
        np.testing.assert_allclose(smoothed_dvdt(v, FS), 0.2, rtol=1e-9)

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(1)
        v = rng.normal(scale=40e-6, size=200_000)
        raw = np.diff(v) * FS
        self.assertLess(smoothed_dvdt(v, FS).std(), raw.std() / 3)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            smoothed_dvdt([0.0, 1.0], FS)
        with self.assertRaises(ValueError):
            smoothed_dvdt(np.zeros(10), 0.0)


class Detection(unittest.TestCase):
    times = [0.1, 0.25, 0.2565, 0.6, 0.9]  # includes a 6.5 ms interval

    def test_finds_every_spike_once_at_threshold(self):
        sp = detect_spikes(synthetic_trace(self.times), FS)
        self.assertEqual(len(sp), len(self.times))
        np.testing.assert_allclose(sp.times_s, self.times, atol=0.1e-3)
        self.assertTrue(np.all(sp.peak_times_s > sp.times_s))
        np.testing.assert_allclose(sp.peak_v, 0.040, atol=1e-3)

    def test_robust_to_recording_noise(self):
        # 40 uV rms, matching the Allen pre-stimulus noise for this cell.
        sp = detect_spikes(synthetic_trace(self.times, noise_v=40e-6, seed=2), FS)
        self.assertEqual(len(sp), len(self.times))

    def test_ignores_fast_subthreshold_events(self):
        v = np.full(int(0.2 * FS), -0.075)
        k = int(0.1 * FS)
        v[k:k + 200] = np.linspace(-0.075, -0.050, 200)  # 25 mV in 1 ms: fast but small
        v[k + 200:k + 2000] = -0.050
        self.assertEqual(len(detect_spikes(v, FS)), 0)

    def test_quiet_trace_has_no_spikes(self):
        v = synthetic_trace([], noise_v=40e-6, seed=3)
        self.assertEqual(len(detect_spikes(v, FS)), 0)

    def test_ragged_upstroke_counts_once(self):
        v = synthetic_trace([0.5])
        k = int(0.5 * FS)
        v[k + 30:k + 36] = v[k + 30]  # brief stall in the rise
        self.assertEqual(len(detect_spikes(v, FS)), 1)

    def test_rejects_non_finite(self):
        v = synthetic_trace([0.5])
        v[10] = np.nan
        with self.assertRaises(ValueError):
            detect_spikes(v, FS)


if __name__ == "__main__":
    unittest.main()
