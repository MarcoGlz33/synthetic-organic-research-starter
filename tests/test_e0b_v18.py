"""Unit tests for E0b v1.8 synthetic realism extensions (strictly synthetic)."""
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.signal import lfilter

from src import e0b_fit as F, e0b_v13 as base, e0b_v16 as ref, e0b_v17 as v17, e0b_v18 as v18
from scripts import e0b_v13_validation as R, e0b_v16_validation as v16v, e0b_v17_validation as v17v


class V18Tests(unittest.TestCase):
    def test_weak_informative_prior_normalization_and_sampling(self):
        pr = v18.WeakInformativePrior()
        # Exact 1D integrals on gap and A must equal 1.0
        g_lo, g_hi = float(F.SPACE.lo[3]), float(F.SPACE.hi[3])
        a_lo, a_hi = float(F.SPACE.lo[5]), float(F.SPACE.hi[5])
        int_gap, _ = quad(lambda x: np.exp(pr.logpdf_gap_trunc(x, g_lo, g_hi)), g_lo, g_hi)
        int_a, _ = quad(lambda x: np.exp(pr.logpdf_a(x)), a_lo, a_hi)
        self.assertAlmostEqual(int_gap, 1.0, places=6)
        self.assertAlmostEqual(int_a, 1.0, places=6)
        # Right-truncated gap integral on [25, 45] must equal 1.0
        int_tr, _ = quad(lambda x: np.exp(pr.logpdf_gap_trunc(x, 25.0, g_hi)), 25.0, g_hi)
        self.assertAlmostEqual(int_tr, 1.0, places=6)
        # Sample moments match exact analytical distributions
        rng = np.random.default_rng(1801)
        z = pr.sample(40000, rng)
        self.assertTrue(F.SPACE.inside(z).all())
        self.assertTrue(np.isfinite(pr.logpdf(z)).all())
        self.assertAlmostEqual(float(np.mean(z[:, 3])), 25.0, delta=0.25)
        expected_a_med = 10.0 * (31.0 ** 0.5 - 1.0)
        self.assertAlmostEqual(float(np.median(z[:, 5])), expected_a_med, delta=1.5)
        # Truncated gap sampler matches truncated density
        g_tr = pr.sample_gap_trunc(28.0, g_hi, 30000, rng)
        self.assertTrue((g_tr >= 28.0).all() and (g_tr <= g_hi).all())
        exp_mean, _ = quad(lambda x: x * np.exp(pr.logpdf_gap_trunc(x, 28.0, g_hi)), 28.0, g_hi)
        self.assertAlmostEqual(float(np.mean(g_tr)), exp_mean, delta=0.15)
        # Outside support returns -inf
        bad = z[:2].copy()
        bad[0, 3] = 46.0
        bad[1, 5] = -1.0
        self.assertTrue(np.all(np.isneginf(pr.logpdf(bad))))

    def test_silent_proposal_exact_importance_normalization_with_w_weak(self):
        pr_w = F.WeakPrior()
        pr_ww = v18.WeakInformativePrior()
        mu_s = F.SPACE.to_z([40.0, 350.0, -75.0, 26.0, 50.0, 40.0, 20.0])
        pr_s = F.StudentTPrior(mu_s, np.array([0.06, 0.06, 2.0, 3.0, 0.08, 12.0, 6.0]), df=7.0)
        cal, _ = v17v.stimuli("v18-test", 0)
        cur = 0.25 * cal[0][:20000] - 5e-12
        rng = np.random.default_rng(1802)
        raw = -75.0 + 0.3 * rng.standard_normal(len(cur))
        rec, _, _ = v18.prepare(cur, raw, np.array([], dtype=int), (cur, 0, 10, np.zeros(10, int)))
        meta = v18._meta([rec], infer_rho=False, infer_thresh=True)
        self.assertFalse(meta["use_th"])
        self.assertEqual(meta["n_extra"], 1)
        m0 = np.r_[base.CENTER, np.log10(5.0), 0.0]
        c0 = np.diag(v18.scales(len(m0), meta) ** 2)
        # Draw with gap_floor active (right-truncated 90/10 mixture) and check exact E[p(z_3457)/q(z_3457)] = 1
        z, lq = v18.sample([(1.0, m0, c0)], 25000, rng, [pr_w, pr_ww, pr_s], meta, gap_floor=27.0)
        idx = [0, 1, 2, 6, 8, 9]
        from scipy import stats as sp_stats
        q_ident = sp_stats.multivariate_t(m0[idx], c0[np.ix_(idx, idx)], df=6).logpdf(z[:, idx])
        lq_sub = lq - q_ident
        # Compute exact marginal prior logpdf on [3, 4, 5, 7] for each prior and verify E[p_sub/q_sub] = 1
        lo_345, hi_345 = F.SPACE.lo[3:6], F.SPACE.hi[3:6]
        for pr in (pr_w, pr_ww, pr_s):
            if isinstance(pr, v18.WeakInformativePrior):
                lp_sub = (
                    pr.logpdf_gap_trunc(z[:, 3], float(lo_345[0]), float(hi_345[0]))
                    - np.log(hi_345[1] - lo_345[1])
                    + pr.logpdf_a(z[:, 5])
                )
            elif isinstance(pr, F.WeakPrior):
                lp_sub = np.full(len(z), -np.log(hi_345 - lo_345).sum())
            else:
                loc, sc = pr.loc[3:6], pr.scale[3:6]
                mass = sp_stats.t.cdf((hi_345 - loc) / sc, pr.df) - sp_stats.t.cdf((lo_345 - loc) / sc, pr.df)
                lp_sub = sp_stats.t.logpdf((z[:, 3:6] - loc) / sc, pr.df).sum(1) - np.log(sc).sum() - np.log(mass).sum()
            lp_sub = lp_sub - np.log(10.0 + np.minimum(10.0, z[:, 3]))
            lw = lp_sub - lq_sub
            self.assertTrue(np.isfinite(lw).all())
            self.assertAlmostEqual(float(np.mean(np.exp(lw))), 1.0, delta=0.03)
            self.assertGreater(F.ess(lw), 1000.0)

    def test_likelihood_exact_parity_with_v17(self):
        key = ("v18-test", 0, "target", 0)
        z, _, recs, _, _, _ = v17v.case(key, "correlated", 1.0, frontend="d2")
        rec = recs[0]
        a = rec.args()[:-1]
        z9 = np.r_[z, np.log10(5.0)]
        z11 = np.r_[z, np.log10([1.5, 18.0]), 0.5]
        # Single OU parity
        ll_v13 = base.loglik(z9, *a, rec.recording_sd)
        ll_v18 = v18.loglik_single_ext(z9, *a, rec.recording_sd, 0.25, 0.0)
        self.assertAlmostEqual(ll_v13, ll_v18, places=10)
        # Dual / correlated OU parity
        d_v16 = ref.dual(z11, 0, rec.measurement_rho, *a, rec.recording_sd)
        d_v18 = v18.dual_ext(z11, 0, rec.measurement_rho, *a, rec.recording_sd, 0.25, 0.0)
        self.assertAlmostEqual(d_v16, d_v18, places=10)
        # Switching parity
        z10 = np.r_[z, np.log10([2.0, 16.0])]
        s_v16 = ref.dual(z10, 500, rec.measurement_rho, *a, rec.recording_sd)
        s_v18 = v18.dual_ext(z10, 500, rec.measurement_rho, *a, rec.recording_sd, 0.25, 0.0)
        self.assertAlmostEqual(s_v16, s_v18, places=10)
        # Criterion parity with v17
        meta = v18._meta([rec], infer_rho=True, infer_thresh=False, drift_times=None)
        ll_c17 = v17.criterion([rec], 0, infer_rho=True)
        ll_c18 = v18.criterion([rec], 0, meta=meta)
        pt = np.r_[z9, 0.02, rec.measurement_rho]
        self.assertAlmostEqual(ll_c17(pt), ll_c18(pt), places=10)

    def test_thresh_gate_and_drift_gate_behavior(self):
        cal, _ = v17v.stimuli("v18-test", 0)
        cur = cal[0][:40000] - 5e-12
        rng = np.random.default_rng(1803)
        raw = -75.0 + 0.3 * rng.standard_normal(len(cur))
        # Build synthetic records with 0, 3, and 5 events
        def mk(n_ev):
            ev = np.linspace(5000, 35000, n_ev, dtype=int) if n_ev else np.array([], dtype=int)
            rec, _, _ = v18.prepare(cur, raw, ev, (cur, 0, 10, np.zeros(10, int)), correct=False)
            return rec

        r0, r3, r5 = mk(0), mk(3), mk(5)
        self.assertFalse(v18._meta([r0], infer_thresh=True)["use_th"])
        self.assertFalse(v18._meta([r3], infer_thresh=True)["use_th"])
        self.assertTrue(v18._meta([r5], infer_thresh=True)["use_th"])
        # Drift requires >= 2 records and >= 2 total events
        self.assertFalse(v18._meta([r5], drift_times=(0.0,))["use_drift"])
        self.assertFalse(v18._meta([r0, r0], drift_times=(0.0, 2.0))["use_drift"])
        self.assertTrue(v18._meta([r5, r0], drift_times=(0.0, 2.0))["use_drift"])
        with self.assertRaises(ValueError):
            v18._meta([r5, r5], drift_times=(0.0,))

    def test_biophysical_simulators_and_ap_detector(self):
        cal, _ = v17v.stimuli("v18-test", 0)
        key = ("v18-test", 0, "target", 0)
        z, tau_n, raw_sd = v17v.parameters(key)
        p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
        cur = cal[0] - 5e-12
        drive = cur + sigma * v16v.process(R.seed(*key, "bio"), len(cur), "continuous", (tau_n,))
        v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)

        # AdEx + AP peaks > +20 mV and detect_spikes recovers all spikes accurately
        va, spa = v18.sim_adex_ap(drive, 1e-4, p.tau_m_s, p.resistance_ohm, p.rest_v,
                                  p.threshold_v - 0.003, p.reset_v, 0.0022,
                                  p.tau_a_s, p.adaptation_increment_a, 0.012, 60e-12, v0)
        self.assertGreater(len(spa), 5)
        self.assertGreater(float(va.max()), 0.025)
        raw_mv = va[1:] * 1000.0 + raw_sd * np.random.default_rng(1804).standard_normal(len(cur))
        rec, counts, noise = v18.prepare(cur, raw_mv, np.array([], dtype=int), cal,
                                         detector="ap", mask_before=0.003, mask_after=0.050)
        self.assertEqual(int(rec.events.sum()), len(spa))
        self.assertAlmostEqual(noise["block_sd"], raw_sd / np.sqrt(10.0), delta=0.01)

        # GLIF dynamic threshold & escape soft run deterministically and produce spikes
        vg, spg = v18.sim_glif_thresh(drive, 1e-4, p.tau_m_s, p.resistance_ohm, p.rest_v,
                                      p.threshold_v, p.reset_v, p.refractory_s,
                                      p.tau_a_s, 0.45 * p.adaptation_increment_a,
                                      0.08, 0.005, 0.10, 0.06, v0)
        self.assertGreater(len(spg), 3)
        ve, spe = v18.sim_escape_soft(drive, 1e-4, p.tau_m_s, p.resistance_ohm, p.rest_v,
                                      p.threshold_v + 0.002, p.reset_v, p.refractory_s,
                                      p.tau_a_s, p.adaptation_increment_a, 0.0015, 200.0,
                                      np.random.default_rng(1805).random(len(cur)), v0)
        self.assertGreater(len(spe), 3)

    def test_end_to_end_drift_d1_and_w_weak_recovery(self):
        cal, _ = v17v.stimuli("v18-test", 0)
        key = ("v18-test", 0, "target", 1)
        z, tau_n, raw_sd = v17v.parameters(key)
        true_beta = 1.5  # mV / min
        recs = []
        for rep, t_min in enumerate((0.0, 2.0)):
            ze = z.copy()
            ze[3] += true_beta * t_min
            p, sigma = F.to_model_parameters(ze[:7], reset_offset_mv=ze[7])
            cur = cal[0] - 5e-12
            drv = cur + sigma * v16v.process(R.seed(*key, "dr", rep), len(cur), "continuous", (tau_n,))
            v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
            path = R.simulate_stochastic_lif(drv, 1e-4, p, R.CurrentNoise(0.0, 0.005),
                                             np.random.default_rng(R.seed(*key, "dy", rep)), initial_v=v0)
            raw_mv = path.voltage_v[1:] * 1000.0 + raw_sd * np.random.default_rng(R.seed(*key, "dm", rep)).standard_normal(len(cur))
            actual = np.rint(path.spike_times_s * 1e4).astype(int) - 1
            rec, _, _ = v18.prepare(cur, raw_mv, actual, cal, correct=True)
            recs.append(rec)

        priors = {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()}
        fits, diag = v18.estimate(recs, priors, seed=1806, n=2048,
                                  infer_rho=True, infer_thresh=True, drift_times=(0.0, 2.0), single_only=True)
        self.assertTrue(diag["optimizer_success"])
        self.assertTrue(diag["measurement_model"]["use_drift"])
        self.assertTrue(diag["measurement_model"]["use_th"])
        for nm in ("W", "W_weak"):
            self.assertTrue(fits[nm].converged)
            self.assertGreater(fits[nm].ess, 400.0)
            self.assertTrue(hasattr(fits[nm], "beta_particles"))
            b_mean, b_lo, b_hi = diag["beta"][nm]
            self.assertAlmostEqual(b_mean, true_beta, delta=0.35)
            self.assertLessEqual(b_lo, true_beta + 0.2)
            self.assertGreaterEqual(b_hi, true_beta - 0.2)

    def test_v18_estimate_parity_with_v17(self):
        key = ("v18-test", 0, "target", 0)
        _, _, recs, _, _, _ = v17v.case(key, "continuous", 1.0, frontend="d2")
        priors = {"W": F.WeakPrior()}
        f17, d17 = v17.estimate(recs[:1], priors, seed=1807, n=1024, infer_rho=True)
        f18, d18 = v18.estimate(recs[:1], priors, seed=1807, n=1024, infer_rho=True, infer_thresh=False, drift_times=None)
        self.assertEqual(d17["family"], d18["family"])
        self.assertAlmostEqual(f17["W"].ess, f18["W"].ess, delta=1e-6)
        m17 = f17["W"].weights @ f17["W"].particles
        m18 = f18["W"].weights @ f18["W"].particles
        np.testing.assert_allclose(m17, m18, atol=1e-8)

    def test_d1_mixed_active_and_silent_second_sweep(self):
        cal, _ = v17v.stimuli("v18-test", 0)
        key = ("v18-test", 0, "target", 2)
        z, tau_n, raw_sd = v17v.parameters(key)
        # Sweep 0 fires at normal threshold; sweep 1 shifted +14 mV so it stays strictly silent.
        recs = []
        for rep, sh in enumerate((0.0, 14.0)):
            ze = z.copy()
            ze[3] = min(44.5, ze[3] + sh)
            p, sigma = F.to_model_parameters(ze[:7], reset_offset_mv=ze[7])
            cur = cal[0] - 5e-12
            drv = cur + sigma * v16v.process(R.seed(*key, "mixdr", rep), len(cur), "continuous", (tau_n,))
            v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
            path = R.simulate_stochastic_lif(drv, 1e-4, p, R.CurrentNoise(0.0, 0.005),
                                             np.random.default_rng(R.seed(*key, "mixdy", rep)), initial_v=v0)
            raw_mv = path.voltage_v[1:] * 1000.0 + raw_sd * np.random.default_rng(R.seed(*key, "mixdm", rep)).standard_normal(len(cur))
            actual = np.rint(path.spike_times_s * 1e4).astype(int) - 1
            rec, _, _ = v18.prepare(cur, raw_mv, actual, cal, correct=True)
            recs.append(rec)
        self.assertGreater(int(recs[0].events.sum()), 2)
        self.assertEqual(int(recs[1].events.sum()), 0)
        fits, diag = v18.estimate(recs, {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()},
                                  seed=1808, n=2048, infer_thresh=False, drift_times=(0.0, 2.0), single_only=True)
        self.assertTrue(diag["measurement_model"]["use_drift"])
        self.assertTrue(fits["W"].converged)
        self.assertGreater(fits["W"].ess, 300.0)
        # Positive lower bound from silent sweep 1 must push beta_mean clearly positive
        self.assertGreater(diag["beta"]["W"][0], 0.5)

    def test_wide_mask_triggers_reset_ridge_anchors(self):
        cal, _ = v17v.stimuli("v18-test", 0)
        key = ("v18-test", 0, "target", 0)
        z, tau_n, raw_sd = v17v.parameters(key)
        p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
        cur = cal[0] - 5e-12
        drv = cur + sigma * v16v.process(R.seed(*key, "wmd"), len(cur), "continuous", (tau_n,))
        v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
        va, _ = v18.sim_adex_ap(drv, 1e-4, p.tau_m_s, p.resistance_ohm, p.rest_v,
                                p.threshold_v - 0.003, p.reset_v, 0.0022,
                                p.tau_a_s, p.adaptation_increment_a, 0.012, 60e-12, v0)
        raw_mv = va[1:] * 1000.0 + raw_sd * np.random.default_rng(1809).standard_normal(len(cur))
        rec, _, _ = v18.prepare(cur, raw_mv, np.array([], dtype=int), cal,
                                detector="ap", mask_before=0.003, mask_after=0.050)
        fits, diag = v18.estimate([rec], {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()},
                                  seed=1810, n=2048, infer_thresh=True, single_only=True)
        self.assertEqual(diag["reset_anchors_successful"], 4)
        self.assertTrue(fits["W"].converged)
        self.assertGreater(fits["W"].ess, 200.0)


if __name__ == "__main__":
    unittest.main()
