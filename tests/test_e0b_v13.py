"""Generated-only v1.3 checks."""
import unittest
import numpy as np

from scripts import e0b_v13_validation as runner
from src import e0b_v13 as M
from src import e0b_fit as F

D = runner.D


class CandidateTests(unittest.TestCase):
    def test_no_events_matches_independent_passive_filter(self):
        z = M.CENTER.copy()
        cur = D.template(51013)[0][:100200] - 5e-12
        sw = F.FitSweep(1, cur, 10000., 20200, 200, 950, np.zeros(950))
        base = F.passive_voltage(z[:7], sw)*1000
        errors = np.random.default_rng(50).normal(0., .1, len(base))
        usable = np.ones(len(errors),bool)
        usable[350:567] = False
        obs = M.Recording(cur*1e12,base+errors,np.zeros(len(cur),bool),usable)
        errors[~usable] = np.nan
        expected = D.innovations(errors[None,:],*D.block(40.),7.,.1)
        self.assertAlmostEqual(M.loglik(z,*obs.args()), expected, places=5)

    def test_reset_and_adaptation_replay_at_zero_process_noise(self):
        z = M.CENTER.copy()
        z[6:] = [0., 8.]
        template = D.template(51821)
        obs, _ = runner.simulate(z, template, 77, "matched", True)
        self.assertGreater(obs.events.sum(), 0)
        ll = M.objective([obs])
        for i in (4,5,7):
            wrong = z.copy()
            wrong[i] = (wrong[i]+.2 if i==4 else 0.)
            self.assertGreater(ll(z), ll(wrong))

    def test_forecast_exact_reset_and_counts(self):
        z = M.CENTER.copy()
        z[7] = 8.
        temp = D.template(51822)
        cur,start,bins,seg = temp
        sw = F.FitSweep(2,cur-5e-12,10000.,start,200,bins,seg)
        actual = runner.forecast(np.tile(z,(4,1)), temp, 917)
        expected = [F.simulate_counts(z[:7],sw,1,runner.seed(917,j),reset_offset_mv=z[7])[0]
                    for j in range(4)]
        np.testing.assert_array_equal(actual,expected)

    def test_shared_support_and_reset(self):
        z = M.prior_sample(F.WeakPrior(),10000,np.random.default_rng(25))
        self.assertTrue(M.admissible(z).all())
        z[:,7] = z[:,3]
        self.assertFalse(M.admissible(z).any())

    def test_no_partial_source_pool(self):
        with self.assertRaises(ValueError):
            M.source_prior([])

    def test_fresh_final_estimate_on_known_quadratic(self):
        from unittest.mock import patch
        def objective(z):
            return -.5*np.sum(((z-M.CENTER)/M.STEP)**2)
        with patch.object(M, "objective", return_value=objective):
            fit, diag = M.estimate([],{"W":F.WeakPrior()},64,4096)
        res = fit["W"]
        self.assertTrue(res.converged)
        self.assertEqual(len(res.particles),diag["in_support"])
        self.assertLessEqual(len(res.particles),4096)
        x = (res.particles-M.CENTER)/M.STEP
        np.testing.assert_allclose(res.weights@x,0.,atol=.09)
        np.testing.assert_allclose(res.weights@(x*x),1.,atol=.12)

    def test_no_forecast_response_in_calibration(self):
        templates = runner.stimuli(runner.DEV,0)
        args = (runner.DEV,0,"target",0,"matched")
        _, first, _, y = runner.generate(*args,templates)
        templates[1] = D.template(19088)
        _, second, _, y2 = runner.generate(*args,templates)
        self.assertFalse(np.array_equal(y,y2))
        for a,b in zip(first,second):
            for x,v in zip(a.args(),b.args()):
                np.testing.assert_array_equal(x,v)

    def test_fixed_and_free_noise_agree_at_five_ms(self):
        templates = runner.stimuli(runner.DEV,0)
        z, records, _, _ = runner.generate(runner.DEV,0,"target",0,"matched",templates)
        free = np.r_[z, np.log10(5.)]
        ll = M.objective(records)
        self.assertAlmostEqual(ll(z),ll(free), places=6)
        self.assertTrue(M.admissible(free))
        np.testing.assert_array_equal(runner.forecast(z[None,:],templates[1],7),
                                      runner.forecast(free[None,:],templates[1],7))

    def test_population_spread_and_rejection(self):
        rng = np.random.default_rng(7)
        fits = []
        for j in range(8):
            x = M.CENTER + M.STEP*rng.normal(size=(500,8))*.15
            x[:,5] += (j-3.5)*4
            fits.append(F.PMCResult(x,np.zeros(len(x)),500.,1,True))
        priors, info = M.arms(fits)
        self.assertGreater(info["scales"][5], 5.)
        self.assertAlmostEqual(info["center"]["a_pa"], 40., delta=1.)
        self.assertGreater(priors["S-"].loc[5],priors["S"].loc[5])
        self.assertLess(priors["S+"].loc[5],priors["S"].loc[5])
        fits[0].converged = False
        with self.assertRaises(ValueError):
            M.arms(fits)

    def test_event_free_proposal_respects_boundaries(self):
        draws, q = M.sample_mixture([(1.,M.CENTER,np.diag(M.STEP**2))],500,np.random.default_rng(12))
        self.assertTrue(M.admissible(draws).all())
        self.assertTrue(np.isfinite(q).all())
