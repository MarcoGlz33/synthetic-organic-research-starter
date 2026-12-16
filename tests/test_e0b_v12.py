"""Synthetic controls for staged E0b inference."""
import unittest

import numpy as np
from scipy.special import ndtr, stdtr

from src import e0b_fit as F
from src import e0b_v12 as V


class StagedTests(unittest.TestCase):
    def test_prior_transport(self):
        space = F.SPACE
        span = space.hi - space.lo
        loc = space.lo + np.linspace(-.1, 1.2, space.dim) * span
        prior = F.StudentTPrior(loc, span / 5)
        x = np.random.default_rng(2).standard_normal((300, space.dim))
        z = V.from_normal(x, prior)
        cdf = lambda a: stdtr(prior.df, (a - prior.loc) / prior.scale)
        u = (cdf(z) - cdf(space.lo)) / (cdf(space.hi) - cdf(space.lo))
        np.testing.assert_allclose(u, ndtr(x), atol=1e-9)
        np.testing.assert_allclose(V.from_normal(x, F.WeakPrior()), space.lo + span * ndtr(x))

    def test_conditional_ess_advances_when_initial_ess_is_low(self):
        lw = np.array([0., -10., -20., -30.])
        self.assertLess(F.ess(lw), 2)
        self.assertEqual(V.advance(lw, np.ones(4), .1, .5), 1.)
        self.assertGreater(V.advance(lw, -lw * 10, .1, .5), .1)

    def test_partial_constraint_and_two_block_recovery(self):
        space = F.SPACE
        mid = (space.hi + space.lo) / 2
        sd = (space.hi - space.lo) / 100

        def blocks(z, r, spikes):
            ll = -.5 * ((z - mid) / sd) ** 2
            return ll[:, :3].sum(1), ll[:, 3:].sum(1) if spikes else None

        for stages in (False, True):
            result = V.fit_stages(F.WeakPrior(), blocks, F.Settings(), 7, spikes_enabled=stages)
            self.assertTrue(result.converged)
            self.assertGreaterEqual(result.ess, 200)
            self.assertEqual(result.history[-1]["beta"], 1.)
            x = (result.particles - mid) / sd
            n = 7 if stages else 3
            np.testing.assert_allclose((result.weights @ x)[:n], 0, atol=.25)
            np.testing.assert_allclose((result.weights @ (x*x))[:n], 1, atol=.35)

    def test_no_voltage_only_success_at_cap(self):
        def flat(x, r, spikes):
            return np.zeros(len(x)), None
        res = V.staged(F.WeakPrior(), flat, F.Settings(max_tempered_rounds=1), 1)
        self.assertFalse(res.converged)

    def test_counts_match_reference(self):
        sw = F.FitSweep(1, np.full(30000, 110e-12), 10000., 10000, 200, 100, np.zeros(100))
        for sigma in (0., 20., 200.):
            z = F.SPACE.to_z([40., 350., -75., 30., 50., 40., sigma])
            np.testing.assert_array_equal(V.simulate_counts(z, sw, 8, 7), F.simulate_counts(z, sw, 8, 7))
