"""Independent checks for the synthetic-only analysis."""
import unittest
import numpy as np
from scipy.stats import multivariate_normal

from scripts import e0b_synthetic_investigation as D


class DiagnosticTests(unittest.TestCase):
    def test_ou_filter_matches_dense_gaussian_after_missing_blocks(self):
        # Independently build the operator from all 10 kHz innovations to block means.
        n, tau, scale = 9, 42., 6.
        a, rho = np.exp(-.1/tau), np.exp(-.1/5)
        basis = np.eye(10*n + 1)
        drive = basis[0] * scale
        v = np.zeros_like(drive)
        traces = []
        for i in range(n*10):
            v = a*v + (1-a)*drive
            traces.append(v)
            drive = rho*drive + scale*np.sqrt(1-rho*rho)*basis[i+1]
        op = np.array(traces).reshape(n, 10, -1).mean(axis=1)
        cov = op@op.T + np.eye(n)*.01
        rng = np.random.default_rng(225)
        obs = rng.normal(size=(2, n))
        obs[0, 3:5] = np.nan
        obs[1, 0] = np.nan
        expected = 0.
        for y in obs:
            valid = np.isfinite(y)
            expected += multivariate_normal.logpdf(y[valid], cov=cov[np.ix_(valid, valid)])
        h, q = D.block(tau)
        self.assertAlmostEqual(D.innovations(obs, h, q, scale, .1), expected, places=8)
        design = rng.normal(size=(2, n, 3))
        design[:,:,0] = obs
        v = np.array([1., -.3, .8])
        logdet, gram = D.whiten(design, h, q, scale)
        ll = D.innovations(design@v, h, q, scale, .1)
        self.assertAlmostEqual(-.5*(logdet+v@gram@v), ll, places=8)

    def test_ar_profile_matches_reference(self):
        z, sw, obs = D.passive(92, 1., 100)
        design = np.empty((*obs.shape, 3))
        design[:,:,0], design[:,:,1] = obs+75., 1.
        design[:,:,2] = (D.F.passive_voltage(z, sw)*1000+75.)/350.
        loss, coeff = D.ar_joint(design)
        residuals = design @ np.r_[1., -coeff]
        reference = sum(D.F.ar1_profile_loglik(y, np.isfinite(y)) for y in residuals)
        n = np.sum(np.isfinite(obs[:,1:]) & np.isfinite(obs[:,:-1]))
        self.assertAlmostEqual(-.5*(loss+n*(1+np.log(2*np.pi))), reference, places=4)

    def test_paired_population_shift(self):
        for i in range(3):
            draws = D.paired_arms(i, 3, 200, None)
            delta = draws["oracle_minus"] - draws["oracle"]
            np.testing.assert_allclose(delta[:, [0, 1, 2, 4, 6]], 0.)
            self.assertTrue(np.all(delta[:, [3, 5]] > 0))
            self.assertTrue(D.F.SPACE.inside(draws["oracle_minus"]).all())

    def test_summary_refuses_incomplete_sources(self):
        from scripts.e0b_synthetic_summary import summarize
        report = summarize({"source": [{"converged": False}], "targets": {}})
        self.assertEqual(report["source_failures"], [0])
        self.assertEqual(report["targets"], {})

    def test_replay_matches_noiseless_path_and_superposition(self):
        z = D.F.SPACE.to_z([40., 350., -75., 30., 50., 40., 0.])
        p, _ = D.F.to_model_parameters(z)
        cur = D.template(5001)[0] - 5e-12
        dt = 1/D.C.RATE
        result = D.C.simulate_stochastic_lif(cur, dt, p, D.C.CurrentNoise(0., .005),
                                             np.random.default_rng(1),
                                             initial_v=p.rest_v + p.resistance_ohm*cur[0])
        events = np.zeros(len(cur), bool)
        events[np.rint(result.spike_times_s / dt).astype(int)-1] = True
        self.assertGreater(events.sum(), 0)
        def replay(current, rest, inc):
            return D.replay(current, events, dt, rest, p.resistance_ohm, np.exp(-dt/p.tau_m_s),
                            np.exp(-dt/p.tau_a_s), inc, p.refractory_s)
        actual = replay(cur, p.rest_v, p.adaptation_increment_a)
        np.testing.assert_array_equal(actual, result.voltage_v[1:])
        base = replay(cur, p.rest_v, 0.)
        unit = replay(np.zeros_like(cur), 0., 1e-12)
        np.testing.assert_allclose(actual, base+40*unit, atol=1e-14)

    def test_replay_does_not_use_true_passive_parameters(self):
        z, sw, obs = D.passive(12, 1.)
        other = z.copy()
        other[:3] = D.F.SPACE.hi[:3]
        x = D.passive_fit(z, sw, obs, ("ou",))
        y = D.passive_fit(other, sw, obs, ("ou",))
        self.assertEqual(x, y)

    def test_reset_basis_recovers_exact_refractory_samples(self):
        z = D.F.SPACE.to_z([40., 350., -75., 30., 50., 40., 0.])
        p, _ = D.F.to_model_parameters(z, reset_offset_mv=8.)
        cur = D.template(5001)[0] - 5e-12
        dt = 1/D.C.RATE
        path = D.C.simulate_stochastic_lif(cur, dt, p, D.C.CurrentNoise(0., .005),
                                           np.random.default_rng(1),
                                           initial_v=p.rest_v + p.resistance_ohm*cur[0])
        events = np.zeros(len(cur), bool)
        events[np.rint(path.spike_times_s/dt).astype(int)-1] = True
        d = np.exp(-dt/p.tau_m_s)
        base = D.replay(cur, events, dt, p.rest_v, p.resistance_ohm, d, np.exp(-dt/p.tau_a_s),
                        p.adaptation_increment_a, p.refractory_s)
        offset = D.reset_basis(events, dt, d, p.refractory_s)
        np.testing.assert_allclose(base + .008*offset, path.voltage_v[1:], atol=1e-14)
