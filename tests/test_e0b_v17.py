"""Synthetic unit tests for E0b v1.7 (v17-dev only, no real recordings)."""
import unittest
import numpy as np
from scipy.signal import lfilter

from scripts import e0b_v13_validation as R, e0b_v16_validation as prev, e0b_v17_validation as X
from src import e0b_fit as F, e0b_v13 as M, e0b_v14 as V, e0b_v16 as B, e0b_v17 as J


class RecordingNoiseEstimatorTests(unittest.TestCase):
    def test_d2_recovers_white_and_ar1_without_slope_bias(self):
        rng = np.random.default_rng(1701)
        n = 200_000
        # Smooth sinusoid + linear drift + occasional large spike resets (30 mV jumps).
        t = np.arange(n) * 0.0001
        signal = -70.0 + 12.0 * np.sin(2.0 * np.pi * 3.0 * t) + 0.5 * t
        for k in range(5000, n, 10000):
            signal[k:k + 20] -= 25.0
        for rho_true, raw_sd_true in ((0.0, 0.35), (0.65, 0.40), (0.80, 0.30)):
            e = rng.standard_normal(n)
            e[1:] *= np.sqrt(1.0 - rho_true * rho_true)
            raw = signal + raw_sd_true * lfilter([1.0], [1.0, -rho_true], e)
            lags = np.arange(1, 10)
            bsd_true = raw_sd_true * np.sqrt((10.0 + 2.0 * np.sum((10 - lags) * rho_true ** lags)) / 100.0)
            est = J.estimate_recording_noise(raw)
            self.assertAlmostEqual(est["rho"], rho_true, delta=0.025)
            tol = 0.015 if rho_true == 0.0 else (0.05 if rho_true <= 0.65 else 0.10)
            self.assertAlmostEqual(est["block_sd"] / bsd_true, 1.0, delta=tol)
            self.assertLessEqual(abs(np.log(est["block_sd"] / bsd_true)), 3.0 * max(est["se_log_sd"], 0.015))
            self.assertGreater(est["se_log_sd"], 0.0)
            self.assertGreater(est["se_rho"], 0.0)
            # Compare against v1.4 1st-diff on correlated case: d2 should have smaller rho bias.
            if rho_true >= 0.65:
                est1 = V.estimate_recording_noise(raw)
                self.assertLess(abs(est["rho"] - rho_true), abs(est1["rho"] - rho_true) + 0.01)

    def test_constant_trace_raises(self):
        with self.assertRaises(ValueError):
            J.estimate_recording_noise(np.full(1000, -70.0))


class JointModelTests(unittest.TestCase):
    def test_criterion_matches_v16_at_neutral_point(self):
        key = (X.DEV, 0, "target", 0)
        for cond in ("continuous", "correlated"):
            _, _, recs, _, _, _ = X.case(key, cond, frontend="d2")
            meas = J._pooled_measurement(recs, infer_rho=True)
            self.assertEqual(meas["extra_rho"], cond == "correlated")
            ll_j = J.criterion(recs, period=0, infer_rho=True, meas=meas)
            # Build matching pooled records for B.criterion
            recs_pool = []
            for r in recs:
                rc = M.Recording(r.current_pa, r.voltage_mv, r.events, r.usable, meas["sd_hat"])
                rc.measurement_rho = meas["rho_hat"]
                recs_pool.append(rc)
            ll_b = B.criterion(recs_pool, period=0)
            z9 = np.r_[M.CENTER, np.log10(5.0)]
            pt = np.r_[z9, 0.0, meas["rho_hat"]] if meas["extra_rho"] else np.r_[z9, 0.0]
            self.assertAlmostEqual(ll_j(pt), ll_b(z9), places=9)

    def test_bounds_scales_admissible_with_and_without_rho(self):
        meas_w = dict(extra_rho=False, n_extra=1, r_lo=0.0, r_hi=0.15)
        meas_c = dict(extra_rho=True, n_extra=2, r_lo=0.50, r_hi=0.80)
        for base_dim in (9, 10, 11):
            lo, hi = J.bounds(base_dim + 1, meas_w)
            self.assertEqual(len(lo), base_dim + 1)
            self.assertEqual(len(J.scales(base_dim + 1, meas_w)), base_dim + 1)
            self.assertTrue(np.all(hi > lo))
            mid = 0.5 * (lo + hi)
            mid[7] = min(mid[7], mid[3] - 1.0)
            self.assertTrue(J.admissible(mid[None, :], meas_w)[0])
            bad = mid.copy()
            bad[-1] = 0.40
            self.assertFalse(J.admissible(bad[None, :], meas_w)[0])

            lo2, hi2 = J.bounds(base_dim + 2, meas_c)
            self.assertEqual(len(lo2), base_dim + 2)
            self.assertEqual(len(J.scales(base_dim + 2, meas_c)), base_dim + 2)
            mid2 = 0.5 * (lo2 + hi2)
            mid2[7] = min(mid2[7], mid2[3] - 1.0)
            self.assertTrue(J.admissible(mid2[None, :], meas_c)[0])
            bad2 = mid2.copy()
            bad2[-1] = 0.85
            self.assertFalse(J.admissible(bad2[None, :], meas_c)[0])

    def test_silent_proposal_with_shifted_priors_and_extra_rho(self):
        meas = dict(extra_rho=True, n_extra=2, r_lo=0.50, r_hi=0.80)
        mu = np.r_[M.CENTER, np.log10([1.2, 18.0]), 0.5, 0.0, 0.65]
        cov = np.diag(J.scales(len(mu), meas) ** 2)
        s_prior = F.StudentTPrior(M.CENTER[:7], np.array([0.06, 0.06, 2.0, 2.5, 0.08, 12.0, 6.0]), df=7.0)
        s_plus = F.mismatched(s_prior, [0.06, 0.06, 2.0, 2.5, 0.08, 12.0, 6.0], -2.0)
        priors = [F.WeakPrior(), s_prior, s_plus]
        z, q = J.sample([(1.0, mu, cov)], 1024, np.random.default_rng(77), priors, meas, gap_floor=30.0)
        self.assertTrue(J.admissible(z, meas).all())
        self.assertTrue(np.isfinite(q).all())
        self.assertGreater(z[:, -1].std(), 0.005)
        self.assertGreater(z[:, -2].std(), 0.005)
        # Check exact 1D density normalization and right-tail sampling accuracy for S+ under gap_floor=30.
        rng = np.random.default_rng(78)
        g = J._sample_gap_1d(s_plus, 30.0, 45.0, 20_000, rng)
        self.assertTrue(np.all((g >= 30.0) & (g <= 45.0)))
        lp = J._logpdf_gap_1d(s_plus, g, 30.0, 45.0)
        self.assertTrue(np.all(np.isfinite(lp)))
        # Importance integral of indicator(g >= 30) under S+ must match exact truncated mass.
        w = np.exp(J._logpdf_gap_1d(s_plus, g, 5.0, 45.0) - lp)
        exact_ratio = J._trunc1d_mass(s_plus, 30.0, 45.0) / J._trunc1d_mass(s_plus, 5.0, 45.0)
        self.assertAlmostEqual(float(np.mean(w)), exact_ratio, places=4)

    def test_fast_anchor_laplace_pins_coordinate_8(self):
        meas = dict(extra_rho=False, n_extra=1, r_lo=0.0, r_hi=0.15)
        target = np.r_[M.CENTER, np.log10([1.2, 20.0]), 0.5, 0.0]
        sc = J.scales(len(target), meas)

        def ll(x):
            return -0.5 * np.sum(((x - target) / sc) ** 2)

        mode, cov, ok, _ = J.laplace(ll, target, anchor=0.65, pin_idx=8, pin_sd=0.10, meas=meas)
        self.assertTrue(ok)
        self.assertAlmostEqual(mode[8], np.log10(0.65), places=6)
        self.assertAlmostEqual(np.sqrt(cov[8, 8]), 0.10, places=4)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0))


class ValidationPipelineTests(unittest.TestCase):
    def test_pilot_and_repeat_pairing_and_separation(self):
        key = (X.DEV, 0, "target", 0)
        level, thresholds = X.pilot(key)
        self.assertEqual(len(thresholds), 7)
        self.assertAlmostEqual(level, float(np.median(thresholds)))
        self.assertTrue(0.05 < level < 5.0)

        _, _, ref_recs, _, ref_y, ref_meta = X.case(key, "continuous")
        _, _, q_recs, _, q_y, q_meta = X.case(key, "quarter")
        np.testing.assert_array_equal(q_y, ref_y)
        np.testing.assert_array_equal(q_recs[1].voltage_mv, ref_recs[1].voltage_mv)
        self.assertEqual(q_meta[1]["input_hash"], ref_meta[1]["input_hash"])

        first_hashes = set()
        first_voltages = []
        for cond in X.REPEATS:
            _, _, recs, _, y, meta = X.case(key, cond, level=level)
            np.testing.assert_array_equal(y, ref_y)
            np.testing.assert_array_equal(recs[1].voltage_mv, ref_recs[1].voltage_mv)
            first_hashes.add(meta[0]["input_hash"])
            first_voltages.append(recs[0].voltage_mv)
        # All 5 repeats share the exact same scaled first input, but independent noisy responses.
        self.assertEqual(len(first_hashes), 1)
        for a in range(len(first_voltages)):
            for b in range(a + 1, len(first_voltages)):
                self.assertFalse(np.array_equal(first_voltages[a], first_voltages[b]))

    def test_plugin_frontend_matches_v16_and_new_conditions(self):
        key = (X.DEV, 0, "target", 0)
        for cond in ("continuous", "quarter", "random_mix", "correlated", "gradual"):
            z1, _, r1, c1, y1, m1 = prev.case(key, cond)
            z2, _, r2, c2, y2, m2 = X.case(key, cond, frontend="d1")
            np.testing.assert_array_equal(z1, z2)
            np.testing.assert_array_equal(y1, y2)
            np.testing.assert_array_equal(c1, c2)
            for a, b in zip(r1, r2):
                np.testing.assert_array_equal(a.voltage_mv, b.voltage_mv)
                np.testing.assert_array_equal(a.events, b.events)
                self.assertAlmostEqual(a.recording_sd, b.recording_sd, places=12)
            # d2 frontend yields exact same held-out outcomes and supplied annotations.
            _, _, _, _, y3, m3 = X.case(key, cond, frontend="d2")
            np.testing.assert_array_equal(y1, y3)
            self.assertEqual([x["supplied"] for x in m1], [x["supplied"] for x in m3])

        # Check new stress conditions.
        nt_sw = X.covariance(key, "offgrid_switch")
        self.assertIn(nt_sw[2], (320, 450, 700))
        _, _, _, _, _, m_hi = X.case(key, "correlated_high", frontend="d2")
        self.assertEqual(m_hi[0]["rho"], 0.80)
        _, _, _, _, _, m_cm = X.case(key, "correlated_mix", frontend="d2")
        self.assertEqual(m_cm[0]["rho"], 0.65)
        self.assertEqual(len(X.covariance(key, "correlated_mix")), 3)

    def test_estimate_strips_nuisance_and_reports_diagnostics(self):
        key = (X.DEV, 0, "target", 0)
        _, _, recs, _, _, _ = X.case(key, "correlated", frontend="d2")
        fits, diag = J.estimate(recs, {"W": F.WeakPrior()}, R.seed(*key, "utest"), n=1024)
        res = fits["W"]
        self.assertTrue(res.converged)
        self.assertEqual(res.particles.shape[1], 9)
        self.assertTrue(diag["measurement_model"]["extra_rho"])
        self.assertIn("W", diag["block_sd"])
        self.assertIn("W", diag["rho"])
        self.assertEqual(len(diag["block_sd"]["W"]), 3)
        self.assertEqual(len(diag["rho"]["W"]), 3)


if __name__ == "__main__":
    unittest.main()
