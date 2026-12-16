"""Synthetic-only regression checks for E0b validation."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import e0b_synthetic_check as check
from src import e0b_fit as F


class ValidationTests(unittest.TestCase):
    def test_truncated_densities_integrate_to_one(self):
        space = F.ParameterSpace(F.PARAMS[:2])
        width = space.hi - space.lo
        prior = F.StudentTPrior(space.lo, width, space=space)
        mix = F.Mixture(np.array([0.3, 0.7]), np.stack([space.lo, space.lo + width / 2]),
                        np.stack([np.diag((width * a) ** 2) for a in (1, 0.2)]))
        x, w = np.polynomial.legendre.leggauss(32)
        grid = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
        points = space.lo + width * (grid + 1) / 2
        weights = np.outer(w, w).ravel() * width.prod() / 4
        for lp in (prior.logpdf(points), mix.bounded_logpdf(points, space)):
            self.assertAlmostEqual(weights @ np.exp(lp), 1, places=6)
        self.assertEqual(mix.bounded_logpdf(space.hi + 1, space)[0], -np.inf)

    def test_failed_target_is_never_resampled(self):
        failed = SimpleNamespace(converged=False)
        with patch.object(F, "resample") as sample:
            self.assertIsNone(check.score(None, failed, None, None, None, None, None, None))
            sample.assert_not_called()

    def test_b1_uses_only_source_prediction_segments(self):
        sweep = SimpleNamespace(counts=np.array([1, 3, 6]), segment=np.array([0, 0, 1]))
        other = SimpleNamespace(counts=np.array([0, 0, 4]), segment=sweep.segment)
        cells = [{"prediction": [s], "calibration": [None]} for s in (sweep, other)]
        np.testing.assert_allclose(check.population_rate(cells), [1, 1, 5])

    def test_source_failure_blocks_transfer(self):
        sweep = SimpleNamespace(counts=np.array([1]), segment=np.array([0]))
        cell = {"calibration": [sweep, sweep], "prediction": [sweep]}
        failed = SimpleNamespace(converged=False, ess=1, rounds=40)
        with (patch.object(check, "stimulus_template"), patch.object(check, "make_cell", return_value=cell),
              patch.object(F, "make_pool", return_value=nullcontext()),
              patch.object(check, "fit", return_value=(failed, 0)),
              patch.object(F, "learn_source_prior") as learn, patch("builtins.print")):
            result = check.run_full(SimpleNamespace(n=1000, untempered=False))
        learn.assert_not_called()
        self.assertEqual(len(result["source"]), 8)
        self.assertIn("failure", result)
        self.assertFalse(result["targets"])
