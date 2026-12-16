"""v2.1 candidate (src/e0b_v21.py) reduces exactly to v1.8 with the discrepancy term off."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import unittest

import numpy as np

from src import e0b_v13 as base, e0b_v18 as v18, e0b_v21 as v21


def _record(seed, spikes=True):
    rng = np.random.default_rng(seed)
    n = 20_000
    cur = 40.0 + 10.0 * rng.standard_normal(n)
    y = -70.0 + np.cumsum(0.05 * rng.standard_normal(n // 10))
    events = np.zeros(n, bool)
    if spikes:
        events[[3_000, 9_000, 15_000]] = True
    rec = base.Recording(cur, y, events, np.ones(n // 10, bool), 0.02)
    rec.measurement_rho, rec.se_log_sd, rec.se_rho = 0.4, 0.05, 0.02
    return rec


class ReductionTest(unittest.TestCase):
    def _points(self, meta, dim, rng):
        lo, hi = v18.bounds(dim, meta)
        pts = lo + (hi - lo) * rng.uniform(0.3, 0.7, (5, dim))
        pts[:, 7] = np.minimum(pts[:, 7], pts[:, 3] - 1.0)
        return pts

    def test_criterion_matches_v18_without_discrepancy(self):
        rng = np.random.default_rng(0)
        for spikes in (True, False):
            recs = [_record(1, spikes), _record(2, spikes)]
            for kw in (dict(), dict(infer_thresh=True), dict(drift_times=(0.0, 2.0))):
                m18 = v18._meta(recs, **kw)
                m21 = v21._meta(recs, **kw, discrepancy=False)
                self.assertEqual(m18["tail_names"], m21["tail_names"])
                dim = 9 + m18["n_extra"]
                for period in (0, 500):
                    f18, f21 = v18.criterion(recs, period, meta=m18), v21.criterion(recs, period, meta=m21)
                    for p in self._points(m18, dim, rng):
                        self.assertAlmostEqual(f18(p), f21(p), delta=1e-9 * max(1.0, abs(f18(p))))

    def test_discrepancy_adds_tail_and_lowers_sharpness(self):
        recs = [_record(3)]
        m = v21._meta(recs, discrepancy=True)
        self.assertEqual(m["tail_names"][-1], "log_disc")
        lo, hi = v21.bounds(9 + m["n_extra"], m)
        self.assertAlmostEqual(10 ** lo[-1], 0.02)
        self.assertAlmostEqual(10 ** hi[-1], 3.0)
        f = v21.criterion(recs, 0, meta=m)
        p = (lo + hi) / 2
        p[7] = min(p[7], p[3] - 1.0)
        small, large = p.copy(), p.copy()
        small[-1], large[-1] = lo[-1], np.log10(2.0)
        # A larger error SD on a badly fitting trace must change the likelihood (term is wired in).
        self.assertNotAlmostEqual(f(small), f(large), places=3)


if __name__ == "__main__":
    unittest.main()


class WideNoiseTest(unittest.TestCase):
    def test_bounds_widen_only_noise_coordinates(self):
        recs = [_record(4)]
        narrow = v21._meta(recs, wide_noise=False)
        wide = v21._meta(recs, wide_noise=True)
        dim = 9 + narrow["n_extra"]
        lo_n, hi_n = v21.bounds(dim, narrow)
        lo_w, hi_w = v21.bounds(dim, wide)
        np.testing.assert_array_equal(lo_n[:9], lo_w[:9])
        np.testing.assert_array_equal(hi_n[:9], hi_w[:9])
        self.assertAlmostEqual(hi_w[9], 2.0)
        self.assertAlmostEqual(lo_w[9], -2.0)
        self.assertAlmostEqual(hi_w[10], min(0.95, wide["rho_raw"] + 0.4), places=9)
        self.assertLessEqual(lo_w[10], lo_n[10])
        self.assertGreaterEqual(hi_w[10], hi_n[10])


class SamplerPiecesTest(unittest.TestCase):
    def test_next_beta_hits_target_ess(self):
        rng = np.random.default_rng(5)
        delta = 50.0 * rng.standard_normal(4000)
        beta = v21._next_beta(0.0, delta, 0.5)
        self.assertTrue(0.0 < beta < 1.0)
        self.assertAlmostEqual(v21.F.ess(beta * delta) / 4000, 0.5, delta=0.01)
        self.assertEqual(v21._next_beta(0.0, 1e-6 * delta, 0.5), 1.0)

    def test_systematic_resampling_is_proportional(self):
        rng = np.random.default_rng(6)
        w = rng.gamma(0.5, size=2000)
        w /= w.sum()
        idx = v21._systematic(np.log(w), rng)
        counts = np.bincount(idx, minlength=len(w))
        # Systematic resampling: every count is within 1 of n * w.
        self.assertLess(np.max(np.abs(counts - len(w) * w)), 1.0 + 1e-9)

    def test_proposal_logpdf_matches_sampler_density(self):
        recs = [_record(7)]
        meta = v21._meta(recs, wide_noise=True)
        dim = 9 + meta["n_extra"]
        lo, hi = v21.bounds(dim, meta)
        mid = (lo + hi) / 2
        mid[7] = min(mid[7], mid[3] - 2.0)
        cov = np.diag(((hi - lo) / 50.0) ** 2)
        comps = [(0.7, mid, cov), (0.3, mid + (hi - lo) / 100.0, cov * 4.0)]
        z, q = v21.sample(comps, 500, np.random.default_rng(8), [], meta)
        np.testing.assert_allclose(v21.proposal_logpdf(comps, z), q, rtol=1e-10, atol=1e-8)


class EstimateReductionTest(unittest.TestCase):
    def test_estimate_matches_v18_with_v21_changes_off(self):
        recs = [_record(9)]
        pri = {"W": v21.F.WeakPrior(), "W_weak": v18.WeakInformativePrior()}
        f18, d18 = v18.estimate(recs, pri, 11, 512, infer_thresh=False, single_only=True)
        f21, d21 = v21.estimate(recs, pri, 11, 512, infer_thresh=False, single_only=True,
                                wide_noise=False, smc_mode="off")
        for name in pri:
            np.testing.assert_allclose(f18[name].particles, f21[name].particles)
            np.testing.assert_allclose(f18[name].logw, f21[name].logw)
            self.assertEqual(f18[name].converged, f21[name].converged)
        self.assertEqual(d21["sampler"], "is")


class JitterForecastTest(unittest.TestCase):
    def test_zero_jitter_reproduces_hard_threshold_forecast(self):
        from scripts import e0b_v16_validation as v16v
        rng = np.random.default_rng(12)
        n = 40_000
        cur = 1e-12 * (60.0 + 30.0 * rng.standard_normal(n))
        segments = np.zeros((n - 12_000) // 200, int)
        template = (cur, 12_000, len(segments), segments)
        draws = np.array([[np.log10(30.0), np.log10(300.0), -70.0, 18.0, np.log10(60.0), 30.0, 15.0, 0.0, np.log10(5.0)],
                          [np.log10(20.0), np.log10(400.0), -72.0, 15.0, np.log10(40.0), 50.0, 25.0, 2.0, np.log10(3.0)]])
        hard = v16v.forecast(draws, template, 99, "single", 0)
        soft0 = v21.forecast_jitter(draws, np.zeros(2), template, 99, "single", 0)
        np.testing.assert_array_equal(hard, soft0)
        self.assertGreater(hard.sum(), 0)
        soft = v21.forecast_jitter(draws, np.full(2, 3.0), template, 99, "single", 0)
        self.assertFalse(np.array_equal(hard, soft))


class SweepOffsetTest(unittest.TestCase):
    def test_zero_offsets_equal_base_criterion_plus_prior(self):
        recs = [_record(13), _record(14)]
        base_m = v21._meta(recs, wide_noise=True)
        off_m = v21._meta(recs, wide_noise=True, sweep_offsets=True)
        self.assertEqual(off_m["tail_names"][-3:], ("off_0", "off_1", "log_tau_off"))
        dim = 9 + base_m["n_extra"]
        lo, hi = v21.bounds(dim, base_m)
        p = (lo + hi) / 2
        p[7] = min(p[7], p[3] - 1.0)
        log_tau = 0.3
        q = np.r_[p, 0.0, 0.0, log_tau]
        f0 = v21.criterion(recs, 0, meta=base_m)(p)
        f1 = v21.criterion(recs, 0, meta=off_m)(q)
        tau = 10 ** log_tau
        self.assertAlmostEqual(f1, f0 + 2 * (-np.log(tau) - 0.5 * np.log(2 * np.pi)), places=6)
        # A per-sweep offset acts like a threshold shift on that sweep only.
        q2 = q.copy()
        q2[-3] = 1.5
        self.assertNotAlmostEqual(v21.criterion(recs, 0, meta=off_m)(q2), f1, places=3)

    def test_offsets_need_two_sweeps(self):
        self.assertFalse(v21._meta([_record(15)], sweep_offsets=True)["use_off"])
