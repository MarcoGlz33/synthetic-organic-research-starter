"""Tests for the draft stochastic LIF candidates in ``src/stochastic.py``."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dynamics import AdaptiveLIFParameters, simulate_adaptive_lif  # noqa: E402
from src.stochastic import CurrentNoise, EscapeNoise, simulate_stochastic_lif  # noqa: E402

DT = 1e-4
P = AdaptiveLIFParameters(adaptation_increment_a=20e-12)


def drive(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    i = np.full(n, 160e-12)
    i[n // 2:] = 300e-12
    return i + rng.normal(scale=30e-12, size=n)


class CurrentNoiseCandidate(unittest.TestCase):
    def test_zero_sigma_matches_deterministic_model(self):
        i = drive()
        det = simulate_adaptive_lif(i, DT, P)
        sto = simulate_stochastic_lif(i, DT, P, CurrentNoise(0.0), np.random.default_rng(1))
        np.testing.assert_array_equal(sto.voltage_v, det.voltage_v)
        np.testing.assert_array_equal(sto.spike_times_s, det.spike_times_s)

    def test_noise_has_requested_sd_and_correlation(self):
        # Probe the OU process through a passive cell with no threshold.
        p = AdaptiveLIFParameters(threshold_v=10.0, tau_m_s=1e-4)  # membrane follows input almost instantly
        noise = CurrentNoise(sigma_a=20e-12, tau_n_s=0.01)
        r = simulate_stochastic_lif(np.zeros(200_000), DT, p, noise, np.random.default_rng(2))
        eta = (r.voltage_v[1000:] - p.rest_v) / p.resistance_ohm
        self.assertAlmostEqual(eta.std() / 20e-12, 1.0, delta=0.1)
        lag = int(0.01 / DT)
        corr = np.corrcoef(eta[:-lag], eta[lag:])[0, 1]
        self.assertAlmostEqual(corr, np.exp(-1), delta=0.1)

    def test_reproducible_with_seed_and_variable_without(self):
        i, noise = drive(), CurrentNoise(40e-12)
        a = simulate_stochastic_lif(i, DT, P, noise, np.random.default_rng(3))
        b = simulate_stochastic_lif(i, DT, P, noise, np.random.default_rng(3))
        c = simulate_stochastic_lif(i, DT, P, noise, np.random.default_rng(4))
        np.testing.assert_array_equal(a.spike_times_s, b.spike_times_s)
        self.assertFalse(np.array_equal(a.spike_times_s, c.spike_times_s))


class EscapeNoiseCandidate(unittest.TestCase):
    def test_sharp_escape_approaches_hard_threshold(self):
        i = drive()
        det = simulate_adaptive_lif(i, DT, P)
        sto = simulate_stochastic_lif(i, DT, P, EscapeNoise(delta_v=1e-5, rate0_hz=1e7), np.random.default_rng(5))
        self.assertLessEqual(abs(sto.spike_times_s.size - det.spike_times_s.size), 1)

    def test_constant_voltage_hazard_gives_poisson_rate(self):
        # Clamp V at threshold with a huge membrane time constant and no reset effect:
        # the hazard is then rate0, so spikes form a Poisson process (plus refractoriness).
        p = AdaptiveLIFParameters(rest_v=-0.050, threshold_v=-0.050 + 1e-12, reset_v=-0.050,
                                  refractory_s=0.0, tau_m_s=1e3)
        r = simulate_stochastic_lif(np.zeros(1_000_000), DT, p, EscapeNoise(delta_v=1e-3, rate0_hz=5.0),
                                    np.random.default_rng(6))
        self.assertAlmostEqual(r.spike_times_s.size / 100.0, 5.0, delta=0.5)

    def test_refractory_respected(self):
        sto = simulate_stochastic_lif(drive(), DT, P, EscapeNoise(delta_v=2e-3), np.random.default_rng(7))
        self.assertTrue(np.all(np.diff(sto.spike_times_s) >= P.refractory_s))


class CompiledEngine(unittest.TestCase):
    """Fitting spec v1.1, A4: the compiled simulator must match the reference."""

    def test_current_noise_bit_for_bit(self):
        rng = np.random.default_rng(20)
        for trial in range(6):
            p = AdaptiveLIFParameters(tau_m_s=rng.uniform(0.005, 0.08), resistance_ohm=rng.uniform(50e6, 800e6),
                                      rest_v=-0.075, threshold_v=-0.075 + rng.uniform(0.01, 0.04),
                                      reset_v=-0.075, refractory_s=0.002, tau_a_s=rng.uniform(0.02, 0.5),
                                      adaptation_increment_a=rng.uniform(0, 200e-12))
            noise = CurrentNoise(rng.uniform(0, 80e-12), 0.005)
            i = drive(seed=trial)
            ref = simulate_stochastic_lif(i, DT, p, noise, np.random.default_rng(trial), engine="python")
            com = simulate_stochastic_lif(i, DT, p, noise, np.random.default_rng(trial), engine="compiled")
            with self.subTest(trial=trial):
                np.testing.assert_array_equal(com.spike_times_s, ref.spike_times_s)
                np.testing.assert_array_equal(com.voltage_v, ref.voltage_v)
                np.testing.assert_array_equal(com.adaptation_a, ref.adaptation_a)

    def test_escape_noise_matches(self):
        noise = EscapeNoise(delta_v=2e-3)
        ref = simulate_stochastic_lif(drive(), DT, P, noise, np.random.default_rng(8), engine="python")
        com = simulate_stochastic_lif(drive(), DT, P, noise, np.random.default_rng(8), engine="compiled")
        np.testing.assert_array_equal(com.spike_times_s, ref.spike_times_s)
        np.testing.assert_allclose(com.voltage_v, ref.voltage_v, rtol=0, atol=1e-15)

    def test_rejects_unknown_engine(self):
        with self.assertRaises(ValueError):
            simulate_stochastic_lif(drive(), DT, P, CurrentNoise(0.0), np.random.default_rng(0), engine="gpu")


class Validation(unittest.TestCase):
    def test_rejects_bad_noise(self):
        for noise in (CurrentNoise(-1e-12), CurrentNoise(1e-12, 0.0), EscapeNoise(0.0), EscapeNoise(1e-3, -1.0)):
            with self.subTest(noise=noise):
                with self.assertRaises(ValueError):
                    simulate_stochastic_lif(np.zeros(10), DT, P, noise, np.random.default_rng(0))
        with self.assertRaises(TypeError):
            simulate_stochastic_lif(np.zeros(10), DT, P, object(), np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
