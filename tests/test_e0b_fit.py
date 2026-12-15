"""Unit tests for src/e0b_fit.py (E0b fitting specification v1.0). Synthetic data only."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import e0b_fit as F  # noqa: E402
from src.dynamics import simulate_adaptive_lif  # noqa: E402

RATE = 10_000.0


def toy_sweep(seconds=12.0, with_voltage=True, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    i = np.full(n, -5e-12)
    i[int(0.005 * RATE):int(0.015 * RATE)] = 50e-12
    for start, mean in ((2.02, 30e-12), (6.02, 120e-12)):
        a = int(start * RATE)
        i[a:a + int(3 * RATE)] += mean * (1 + 0.2 * rng.standard_normal(int(3 * RATE)))
    bin_steps = 200
    n_bins = int((seconds - 2.02) / 0.02) - 1
    seg = np.zeros(n_bins, int)
    return F.FitSweep(1, i, RATE, int(2.02 * RATE), bin_steps, n_bins, seg,
                      counts=np.zeros(n_bins, int),
                      v_obs_1khz=np.zeros(int(F.VOLTAGE_WINDOW_S * 1000)) if with_voltage else None,
                      v_mask_1khz=np.ones(int(F.VOLTAGE_WINDOW_S * 1000), bool) if with_voltage else None)


class Space(unittest.TestCase):
    def test_round_trip_and_bounds(self):
        nat = [20.0, 300.0, -70.0, 25.0, 100.0, 50.0, 30.0]
        z = F.SPACE.to_z(nat)
        np.testing.assert_allclose(F.SPACE.to_natural(z), nat)
        self.assertTrue(F.SPACE.inside(z)[0])
        z2 = z.copy(); z2[3] = 50.0
        self.assertFalse(F.SPACE.inside(z2)[0])
        self.assertEqual(F.SPACE.dim, 7)

    def test_model_parameters_follow_the_spec(self):
        p, sigma = F.to_model_parameters(F.SPACE.to_z([20.0, 300.0, -70.0, 25.0, 100.0, 50.0, 30.0]))
        self.assertAlmostEqual(p.reset_v, p.rest_v)
        self.assertAlmostEqual(p.threshold_v - p.rest_v, 0.025)
        self.assertAlmostEqual(p.refractory_s, 0.002)
        self.assertAlmostEqual(sigma, 30e-12)


class Priors(unittest.TestCase):
    def test_weak_prior_is_uniform_in_inference_coordinates(self):
        w = F.WeakPrior()
        z = w.sample(20000, np.random.default_rng(0))
        self.assertTrue(np.all(F.SPACE.inside(z)))
        self.assertTrue(np.all(np.abs(z.mean(0) - (F.SPACE.lo + F.SPACE.hi) / 2) < 0.02 * (F.SPACE.hi - F.SPACE.lo)))
        self.assertTrue(np.all(np.isfinite(w.logpdf(z))))
        self.assertEqual(w.logpdf(F.SPACE.hi + 1)[0], -np.inf)

    def test_student_t_prior_truncates(self):
        mid = (F.SPACE.lo + F.SPACE.hi) / 2
        p = F.StudentTPrior(mid, (F.SPACE.hi - F.SPACE.lo), df=3)
        z = p.sample(3000, np.random.default_rng(1))
        self.assertEqual(z.shape, (3000, 7))
        self.assertTrue(np.all(F.SPACE.inside(z)))

    def test_learn_source_prior_recovers_population(self):
        rng = np.random.default_rng(2)
        mu = (F.SPACE.lo + F.SPACE.hi) / 2
        tau = (F.SPACE.hi - F.SPACE.lo) / 12
        cells = mu + tau * rng.standard_normal((40, 7))
        noise = tau / 3
        parts = [c + noise * rng.standard_normal((400, 7)) for c in cells]
        prior, info = F.learn_source_prior(parts, [np.ones(400)] * 40)
        np.testing.assert_allclose(info["mu_z"], mu, atol=3 * tau.max() / np.sqrt(40))
        # Per-cell posterior spread (noise) must not be counted as population spread.
        ratio = np.array(info["tau_z"]) / tau
        self.assertTrue(np.all((ratio > 0.6) & (ratio < 1.4)), ratio)
        self.assertEqual(prior.df, 39)

    def test_mismatch_and_widening(self):
        loc = (F.SPACE.lo + F.SPACE.hi) / 2
        tau = np.ones(7) * 0.5
        s = F.StudentTPrior(loc, tau, 7)
        m = F.mismatched(s, tau)
        diff = m.loc - s.loc
        self.assertAlmostEqual(diff[F.SPACE.names.index("gap_mv")], 1.0)
        self.assertAlmostEqual(diff[F.SPACE.names.index("a_pa")], 1.0)
        self.assertEqual(np.count_nonzero(diff), 2)
        np.testing.assert_allclose(F.widened(s).scale, 3 * s.scale)


class Likelihood(unittest.TestCase):
    def test_smoothed_rate_formula(self):
        sim = np.array([[0, 1, 0, 0], [0, 1, 0, 2]])
        seg = np.array([0, 0, 1, 1])
        lam = F.smoothed_rate(sim, seg, kappa=1.0, floor=1e-4)
        # segment means of per-bin means: seg0 (0 + 1)/2 = 0.5, seg1 (0 + 1)/2 = 0.5
        np.testing.assert_allclose(lam, [(0 + 0.5) / 3, (2 + 0.5) / 3, (0 + 0.5) / 3, (2 + 0.5) / 3])
        self.assertTrue(np.all(F.smoothed_rate(np.zeros((8, 3)), [0, 0, 0]) == 1e-4))

    def test_v1_1_defaults(self):
        s = F.Settings()
        self.assertEqual((s.n_particles, s.m_sims, s.smooth_sd_bins, s.kappa, s.tempered, s.ensemble),
                         (1000, 32, 2.0, 1.0, True, 200))

    def test_smoothing_spreads_but_keeps_mass(self):
        sim = np.zeros((2, 40)); sim[:, 20] = 1
        seg = np.zeros(40, int)
        raw = F.smoothed_rate(sim, seg, kappa=0.0, floor=0.0)
        sm = F.smoothed_rate(sim, seg, kappa=0.0, floor=0.0, smooth_sd_bins=2.0)
        self.assertAlmostEqual(sm.sum(), raw.sum())
        self.assertLess(sm.max(), raw.max())
        self.assertGreater(sm[18], 0)

    def test_spike_loglik_is_poisson(self):
        sim = np.tile([1, 2, 0], (8, 1))
        y = np.array([0, 3, 1])
        lam = F.smoothed_rate(sim, [0, 0, 0])
        self.assertAlmostEqual(F.spike_loglik(sim, y, [0, 0, 0]), stats.poisson.logpmf(y, lam).sum())

    def test_passive_voltage_matches_simulator_without_spikes(self):
        sw = toy_sweep()
        z = F.SPACE.to_z([20.0, 300.0, -70.0, 44.0, 100.0, 0.0, 0.0])
        p, _ = F.to_model_parameters(z)
        p = p.__class__(**{**p.__dict__, "threshold_v": 10.0})  # never spikes
        n = int(F.VOLTAGE_WINDOW_S * RATE)
        ref = simulate_adaptive_lif(sw.current_a[:n], 1 / RATE, p,
                                    initial_v=p.rest_v + p.resistance_ohm * sw.current_a[0]).voltage_v[1:]
        ref1k = ref.reshape(-1, 10).mean(1)
        np.testing.assert_allclose(F.passive_voltage(z, sw), ref1k, atol=1e-12)

    def test_ar1_profile_recovers_innovation_scale(self):
        rng = np.random.default_rng(3)
        e = 0.5e-3 * rng.standard_normal(20000)
        r = np.zeros_like(e)
        for t in range(1, e.size):
            r[t] = 0.9 * r[t - 1] + e[t]
        mask = np.ones(e.size, bool)
        ll = F.ar1_profile_loglik(r, mask)
        n = e.size - 1
        self.assertAlmostEqual(ll / n, -0.5 * (np.log(2 * np.pi * 0.25e-6) + 1), delta=0.02)
        # Masked pairs are dropped.
        mask[:10000] = False
        self.assertAlmostEqual(F.ar1_profile_loglik(r, mask) / (e.size - 10001), ll / n, delta=0.05)

    def test_voltage_loglik_prefers_true_passive_parameters(self):
        sw = toy_sweep()
        truth = F.SPACE.to_z([25.0, 400.0, -72.0, 44.0, 100.0, 0.0, 0.0])
        rng = np.random.default_rng(4)
        v = F.passive_voltage(truth, sw)
        sw.v_obs_1khz = v + 0.2e-3 * rng.standard_normal(v.size)
        sw.v_mask_1khz = np.ones(v.size, bool)
        wrong = truth.copy(); wrong[1] = np.log10(250.0)
        self.assertGreater(F.voltage_loglik(truth, sw), F.voltage_loglik(wrong, sw) + 100)

    def test_spike_mask(self):
        keep = F.spike_mask_1khz([1.0], 2000)
        self.assertFalse(keep[998:1101].any())
        self.assertTrue(keep[997] and keep[1101])


class Inference(unittest.TestCase):
    def _toy(self, frac):
        mid = (F.SPACE.lo + F.SPACE.hi) / 2
        sd = (F.SPACE.hi - F.SPACE.lo) / frac
        return mid, sd, (lambda z, _r: stats.norm.logpdf(z, mid, sd).sum(1))

    def test_untempered_pmc_flags_failure_on_a_narrow_posterior(self):
        # Spec v1.0 section 4 as written: on a 7-D posterior 1/20 of the support wide,
        # the final ESS stays far below 200, so the fit must be reported as failed.
        _, _, ll = self._toy(20)
        res = F.pmc(F.WeakPrior(), ll, F.Settings(n_particles=1500, tempered=False), seed=5)
        self.assertLess(res.ess, 200)
        self.assertFalse(res.converged)

    def test_tempered_pmc_recovers_gaussian_posterior(self):
        for frac in (20, 200):
            with self.subTest(frac=frac):
                mid, sd, ll = self._toy(frac)
                res = F.pmc(F.WeakPrior(), ll, F.Settings(n_particles=2000, tempered=True), seed=5)
                w = res.weights
                mean = np.sum(w[:, None] * res.particles, 0)
                var = np.sum(w[:, None] * (res.particles - mean) ** 2, 0)
                self.assertTrue(res.converged)
                self.assertTrue(np.all(np.abs(mean - mid) < 0.2 * sd), (mean - mid) / sd)
                self.assertTrue(np.all(np.abs(np.sqrt(var) / sd - 1) < 0.15))
                self.assertEqual(res.history[-1]["beta"], 1.0)

    def test_pmc_is_reproducible(self):
        def ll(z, _r):
            return -np.sum(z ** 2, 1) * 0.0
        s = F.Settings(n_particles=200, rounds=2, extra_rounds=0)
        a = F.pmc(F.WeakPrior(), ll, s, seed=9)
        b = F.pmc(F.WeakPrior(), ll, s, seed=9)
        np.testing.assert_array_equal(a.particles, b.particles)

    def test_seed_sharing(self):
        self.assertEqual(F.seed_for(1, 2, arm="W"), F.seed_for(1, 2, arm="S"))
        self.assertNotEqual(F.seed_for(1, 2, arm="W", share_noise_across_arms=False),
                            F.seed_for(1, 2, arm="S", share_noise_across_arms=False))

    def test_simulated_counts_shape_and_determinism(self):
        sw = toy_sweep(with_voltage=False)
        z = F.SPACE.to_z([20.0, 300.0, -70.0, 20.0, 100.0, 20.0, 10.0])
        a = F.simulate_counts(z, sw, 3, seed=11)
        b = F.simulate_counts(z, sw, 3, seed=11)
        self.assertEqual(a.shape, (3, sw.n_bins))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a.sum(), 0)


if __name__ == "__main__":
    unittest.main()
