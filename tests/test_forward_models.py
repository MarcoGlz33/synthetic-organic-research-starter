"""Tests for the forward models in ``src/dynamics.py``.

Written on 2026-12-15 to replace a lost file of the same name, which the
``AdaptiveLIFParameters`` docstring refers to. The tests check the contracts
stated in the ``src/dynamics.py`` docstrings: units, timing and integration
conventions, parameter validation, reduction to the basic LIF, and the
direction and bookkeeping of spike-triggered adaptation. They test software
behaviour only, not biological adequacy.
"""
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dynamics import (  # noqa: E402
    AdaptiveLIFParameters,
    LIFParameters,
    SimulationResult,
    simulate_adaptive_lif,
    simulate_lif,
)

DT = 1e-4  # 0.1 ms
SUPRATHRESHOLD_A = 400e-12  # R*I = 40 mV against a 15 mV rest-to-threshold gap


def noisy_step_current(n=8000, seed=0):
    """Deterministic current with quiet, suprathreshold and noisy stretches."""
    rng = np.random.default_rng(seed)
    current = np.zeros(n)
    current[1000:5000] = SUPRATHRESHOLD_A
    current += rng.normal(scale=50e-12, size=n)
    return current


def spike_indices(spike_times_s, dt_s):
    """Voltage-array indices of the spike endpoints, i.e. step + 1."""
    return np.rint(np.asarray(spike_times_s) / dt_s).astype(int)


class ParameterValidation(unittest.TestCase):
    def test_defaults_are_valid(self):
        LIFParameters().validate()
        AdaptiveLIFParameters().validate()

    def test_capacitance_is_tau_over_resistance(self):
        p = LIFParameters(tau_m_s=0.03, resistance_ohm=150e6)
        self.assertAlmostEqual(p.capacitance_f, 0.03 / 150e6, delta=1e-24)

    def test_parameters_are_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            LIFParameters().tau_m_s = 0.01

    def test_rejects_unphysical_lif_parameters(self):
        cases = {
            "tau_m_s": dict(tau_m_s=0.0),
            "resistance_ohm": dict(resistance_ohm=-1.0),
            "threshold_v must exceed reset_v": dict(threshold_v=-0.07, reset_v=-0.065),
            "refractory_s": dict(refractory_s=-1e-3),
            "rest_v must be finite": dict(rest_v=float("nan")),
            "tau_m_s must be a positive": dict(tau_m_s=float("nan")),
        }
        for message, kwargs in cases.items():
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    LIFParameters(**kwargs).validate()

    def test_rejects_unphysical_adaptation_parameters(self):
        cases = {
            "tau_a_s": dict(tau_a_s=0.0),
            "non-negative": dict(adaptation_increment_a=-1e-12),
            "finite": dict(adaptation_increment_a=float("inf")),
        }
        for message, kwargs in cases.items():
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    AdaptiveLIFParameters(**kwargs).validate()

    def test_simulation_validates_parameters(self):
        with self.assertRaisesRegex(ValueError, "tau_a_s"):
            simulate_adaptive_lif(np.zeros(10), DT, AdaptiveLIFParameters(tau_a_s=-1.0))

    def test_without_adaptation_only_clears_increment(self):
        p = AdaptiveLIFParameters(tau_m_s=0.03, tau_a_s=0.2, adaptation_increment_a=5e-12)
        q = p.without_adaptation()
        self.assertEqual(q.adaptation_increment_a, 0.0)
        self.assertEqual((q.tau_m_s, q.tau_a_s), (p.tau_m_s, p.tau_a_s))
        self.assertEqual(p.adaptation_increment_a, 5e-12)


class InputValidation(unittest.TestCase):
    def test_rejects_bad_current_and_step(self):
        cases = [
            ("1-D", dict(current_a=np.zeros((2, 3)))),
            ("at least one sample", dict(current_a=[])),
            ("non-finite", dict(current_a=[0.0, float("nan")])),
            ("dt_s", dict(current_a=[0.0], dt_s=0.0)),
            ("initial_v", dict(current_a=[0.0], initial_v=float("inf"))),
            ("initial_adaptation_a", dict(current_a=[0.0], initial_adaptation_a=float("nan"))),
        ]
        for message, kwargs in cases:
            kwargs.setdefault("dt_s", DT)
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    simulate_adaptive_lif(**kwargs)

    def test_accepts_plain_lists(self):
        result = simulate_adaptive_lif([0.0, 1e-12, 2e-12], DT)
        self.assertEqual(result.voltage_v.dtype, np.float64)


class OutputConventions(unittest.TestCase):
    def test_shapes_and_initial_conditions(self):
        n = 500
        result = simulate_adaptive_lif(np.zeros(n), DT)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.voltage_v.shape, (n + 1,))
        self.assertEqual(result.adaptation_a.shape, (n + 1,))
        self.assertEqual(result.voltage_v[0], AdaptiveLIFParameters().rest_v)

        custom = simulate_adaptive_lif(np.zeros(n), DT, initial_v=-0.07, initial_adaptation_a=3e-12)
        self.assertEqual(custom.voltage_v[0], -0.07)
        self.assertEqual(custom.adaptation_a[0], 3e-12)

    def test_rest_is_a_fixed_point(self):
        result = simulate_adaptive_lif(np.zeros(1000), DT)
        np.testing.assert_array_equal(result.voltage_v, AdaptiveLIFParameters().rest_v)
        self.assertEqual(result.spike_times_s.size, 0)

    def test_passive_solution_is_exact_for_large_steps(self):
        # Exponential Euler is exact for constant input, whatever the step size.
        p = AdaptiveLIFParameters(threshold_v=1.0)
        dt = 5e-3
        current = np.full(40, 30e-12)
        result = simulate_adaptive_lif(current, dt, p)
        t = np.arange(41) * dt
        expected = p.rest_v + p.resistance_ohm * current[0] * (1 - np.exp(-t / p.tau_m_s))
        np.testing.assert_allclose(result.voltage_v, expected, atol=1e-12)

    def test_spikes_lie_on_step_endpoints(self):
        result = simulate_adaptive_lif(noisy_step_current(), DT, AdaptiveLIFParameters())
        self.assertGreater(result.spike_times_s.size, 3)
        steps = result.spike_times_s / DT
        np.testing.assert_allclose(steps, np.rint(steps), atol=1e-9)
        self.assertTrue(np.all(np.diff(result.spike_times_s) > 0))
        self.assertTrue(np.all(result.spike_times_s > 0))

    def test_first_spike_matches_analytic_crossing(self):
        p = AdaptiveLIFParameters()
        drive_v = p.resistance_ohm * SUPRATHRESHOLD_A
        crossing_s = -p.tau_m_s * np.log(1 - (p.threshold_v - p.rest_v) / drive_v)
        result = simulate_adaptive_lif(np.full(2000, SUPRATHRESHOLD_A), DT, p)
        first = result.spike_times_s[0]
        # Reported at the first step endpoint at or after the true crossing.
        self.assertGreaterEqual(first, crossing_s - 1e-12)
        self.assertLess(first, crossing_s + DT)

    def test_subthreshold_steady_state_never_spikes(self):
        p = AdaptiveLIFParameters()
        just_below_a = 0.99 * (p.threshold_v - p.rest_v) / p.resistance_ohm
        result = simulate_adaptive_lif(np.full(20000, just_below_a), DT, p)
        self.assertEqual(result.spike_times_s.size, 0)
        self.assertLess(result.voltage_v.max(), p.threshold_v)

    def test_reset_and_refractory_clamp(self):
        p = AdaptiveLIFParameters(adaptation_increment_a=20e-12)
        result = simulate_adaptive_lif(np.full(5000, SUPRATHRESHOLD_A), DT, p)
        clamp_steps = int(round(p.refractory_s / DT))
        for k in spike_indices(result.spike_times_s, DT):
            window = result.voltage_v[k : k + clamp_steps + 1]
            np.testing.assert_array_equal(window, p.reset_v)
        self.assertTrue(np.all(np.diff(result.spike_times_s) >= p.refractory_s))

    def test_voltage_never_reported_above_threshold(self):
        p = AdaptiveLIFParameters(adaptation_increment_a=20e-12)
        result = simulate_adaptive_lif(noisy_step_current(seed=3), DT, p)
        self.assertLess(result.voltage_v.max(), p.threshold_v)


class ReductionToBasicLIF(unittest.TestCase):
    def test_zero_increment_matches_basic_lif_exactly(self):
        base = LIFParameters(tau_m_s=0.025, resistance_ohm=120e6, refractory_s=0.003)
        adaptive = AdaptiveLIFParameters(
            tau_m_s=0.025, resistance_ohm=120e6, refractory_s=0.003,
            tau_a_s=0.05, adaptation_increment_a=0.0,
        )
        current = noisy_step_current(seed=1)
        v_basic, spikes_basic = simulate_lif(current, DT, base)
        result = simulate_adaptive_lif(current, DT, adaptive)
        np.testing.assert_array_equal(result.voltage_v, v_basic)
        np.testing.assert_array_equal(result.spike_times_s, spikes_basic)
        np.testing.assert_array_equal(result.adaptation_a, 0.0)
        self.assertGreater(spikes_basic.size, 0)

    def test_simulate_lif_ignores_adaptation_in_adaptive_parameters(self):
        adaptive = AdaptiveLIFParameters(adaptation_increment_a=50e-12)
        current = noisy_step_current(seed=2)
        v, spikes = simulate_lif(current, DT, adaptive)
        reference = simulate_adaptive_lif(current, DT, adaptive.without_adaptation())
        np.testing.assert_array_equal(v, reference.voltage_v)
        np.testing.assert_array_equal(spikes, reference.spike_times_s)

    def test_simulate_lif_passes_initial_voltage(self):
        v, _ = simulate_lif(np.zeros(10), DT, LIFParameters(), initial_v=-0.06)
        self.assertEqual(v[0], -0.06)


class Adaptation(unittest.TestCase):
    params = AdaptiveLIFParameters(tau_a_s=0.1, adaptation_increment_a=30e-12)

    def run_constant(self, params, n=10000):
        return simulate_adaptive_lif(np.full(n, SUPRATHRESHOLD_A), DT, params)

    def test_adaptation_state_bookkeeping(self):
        result = self.run_constant(self.params)
        a = result.adaptation_a
        decay = np.exp(-DT / self.params.tau_a_s)
        spikes = spike_indices(result.spike_times_s, DT)
        self.assertGreater(spikes.size, 2)

        # Each spike adds exactly one increment on top of the decayed state.
        np.testing.assert_allclose(
            a[spikes], a[spikes - 1] * decay + self.params.adaptation_increment_a, rtol=1e-12
        )
        # Every other step is pure exponential decay, including refractory steps.
        quiet = np.setdiff1d(np.arange(1, a.size), spikes)
        np.testing.assert_allclose(a[quiet], a[quiet - 1] * decay, rtol=1e-12)
        self.assertTrue(np.all(a >= 0))

    def test_adaptation_keeps_decaying_during_refractory(self):
        result = self.run_constant(self.params)
        decay = np.exp(-DT / self.params.tau_a_s)
        k = spike_indices(result.spike_times_s, DT)[0]
        a = result.adaptation_a
        self.assertGreater(a[k], 0)
        self.assertAlmostEqual(a[k + 1], a[k] * decay, delta=1e-24)
        self.assertLess(a[k + 1], a[k])

    def test_spike_frequency_adaptation(self):
        adapted = self.run_constant(self.params)
        plain = self.run_constant(self.params.without_adaptation())
        isi = np.diff(adapted.spike_times_s)
        self.assertLess(adapted.spike_times_s.size, plain.spike_times_s.size)
        self.assertGreater(isi[-1], isi[0])
        # Intervals lengthen, apart from one-step grid jitter near steady state.
        self.assertTrue(np.all(np.diff(isi) >= -1.01 * DT))
        # Before the first spike both runs see zero adaptation and are identical.
        np.testing.assert_allclose(adapted.spike_times_s[0], plain.spike_times_s[0])

    def test_adaptation_is_inhibitory(self):
        p = self.params
        quiet = simulate_adaptive_lif(np.zeros(2000), DT, p, initial_adaptation_a=50e-12)
        self.assertLess(quiet.voltage_v[1:].max(), p.rest_v)
        # The initial adaptation decays analytically when no spike occurs.
        t = np.arange(2001) * DT
        np.testing.assert_allclose(quiet.adaptation_a, 50e-12 * np.exp(-t / p.tau_a_s), rtol=1e-10)

        driven = simulate_adaptive_lif(np.full(3000, SUPRATHRESHOLD_A), DT, p)
        delayed = simulate_adaptive_lif(
            np.full(3000, SUPRATHRESHOLD_A), DT, p, initial_adaptation_a=200e-12
        )
        self.assertGreater(delayed.spike_times_s[0], driven.spike_times_s[0])

    def test_larger_increment_means_fewer_spikes(self):
        counts = [
            self.run_constant(AdaptiveLIFParameters(adaptation_increment_a=inc)).spike_times_s.size
            for inc in (0.0, 10e-12, 30e-12, 100e-12)
        ]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertGreater(counts[0], counts[-1])

    def test_step_size_convergence(self):
        current = np.full(10000, SUPRATHRESHOLD_A)
        coarse = simulate_adaptive_lif(current, DT, self.params)
        fine = simulate_adaptive_lif(np.repeat(current, 2), DT / 2, self.params)
        self.assertLessEqual(abs(coarse.spike_times_s.size - fine.spike_times_s.size), 1)
        self.assertLess(abs(coarse.spike_times_s[0] - fine.spike_times_s[0]), DT)


if __name__ == "__main__":
    unittest.main()
