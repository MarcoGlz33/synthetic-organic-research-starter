"""Constructed score fixtures only. No recording or simulation files."""
import json
import unittest

from scripts.e0b_v16_scores import compare, summarize


def cell(panel, j, weak=(2., 2.), source=(1., 1.), observed=(0, 1)):
    truth = [1., 2., -70., 30., 2., 25., 20., 0.]
    arms = {}
    for name, scores in (("W", weak), ("S", source)):
        sweeps = [dict(method_crps=x, observed_spikes=y, predicted_spikes=1.5,
                       B0_always_silent_crps=float(y), B1_population_rate_crps=1.,
                       B2_target_rate_crps=.5) for x, y in zip(scores, observed)]
        pred = dict(sweeps=sweeps, rate_only=[dict(method_crps=2.) for _ in scores])
        arms[name] = dict(valid=True, mean_z=truth, error_sd=[0.]*8,
                          truth_cdf=[.5]*8, prediction=pred)
    prior = {n: dict(prediction=a["prediction"]) for n, a in arms.items()}
    return dict(panel=panel, cell=j, truth=truth, budgets={"0": {"arms": prior}, "1": {"arms": arms}})


class ScoresTests(unittest.TestCase):
    def test_raw_first_and_silent_outcomes(self):
        a = cell(1, 0, weak=(1., 3.), source=(.8, 1.2))
        b = cell(0, 0, weak=(.001, .001), source=(.02, .02), observed=(0, 0))
        summary = summarize([a, b], 1, expected=2)
        json.dumps(summary, allow_nan=False)
        s = summary["S"]
        self.assertEqual(s["pair_ids"], [[0, 0], [1, 0]])
        self.assertAlmostEqual(s["mean_raw_gain"], .981/2)
        self.assertAlmostEqual(s["ratio_gain"], .981/2.001)
        self.assertAlmostEqual(s["mean_relative_gain"], (-19+.5)/2)
        self.assertEqual(s["wins"], 1)
        self.assertEqual(s["observed"], .25)
        self.assertEqual(s["predicted"], 1.5)
        self.assertEqual(s["group_raw_gain"], {"0": -.019, "1": 1.})
        self.assertEqual(s["recovery"]["tau_m_ms"]["inside90"], 2)
        self.assertAlmostEqual(s["recovery"]["tau_m_ms"]["mae"], 0.)
        self.assertEqual(s["baselines"]["B0"]["undefined_sweeps"], 3)
        self.assertIsNone(s["baselines"]["B0"]["mean_sweep_skill"])
        self.assertAlmostEqual(s["baselines"]["rate_only"]["ratio_gain"], 1-.51/2)
        self.assertAlmostEqual(s["baselines"]["B2"]["mean_raw_gain"], -.01)
        self.assertNotIn("B2", summarize([a], 0, 1)["S"]["baselines"])

    def test_zero_reference(self):
        a = cell(0, 0, weak=(0., 0.))
        b = cell(0, 1)
        s = summarize([a, b], 0, expected=2)["S"]
        self.assertTrue(s["complete"])
        self.assertEqual(s["mean_raw_gain"], 0.)
        self.assertEqual(s["ratio_gain"], 0.)
        self.assertIsNone(s["mean_relative_gain"])
        self.assertIsNone(s["median_relative_gain"])
        self.assertEqual(s["paired_relative_gain"], [None, .5])
        self.assertIsNone(summarize([a], 0, 1)["S"]["ratio_gain"])

    def test_invalid_or_missing_scores(self):
        a, b = cell(0, 1), cell(0, 0)
        a["budgets"]["1"]["arms"]["W"]["valid"] = False
        for cases in ([a, b], [b], []):
            s = summarize(cases, 1, expected=2)["S"]
            self.assertFalse(s["complete"])
            self.assertIsNone(s["mean_raw_gain"])
            self.assertIsNone(s["ratio_gain"])
            self.assertIsNone(s["group_raw_gain"])
        self.assertEqual(summarize([a, b], 1, 2)["S"]["pair_ids"], [[0, 0]])

    def test_cross_method_pairing(self):
        left = [cell(0, 1), cell(0, 0)]
        right = [cell(0, 0, weak=(5., 5.)), cell(0, 1, weak=(1., 1.))]
        s = compare(left, right, 1, expected=2)
        self.assertEqual(s["paired_raw_gain"], [3., -1.])
        self.assertEqual(s["mean_raw_gain"], 1.)
        with self.assertRaises(ValueError):
            compare(left, right*2, 1, expected=2)
        right[0]["budgets"]["1"]["arms"]["W"]["prediction"]["sweeps"][0]["observed_spikes"] = 2
        with self.assertRaises(ValueError):
            compare(left, right, 1, expected=2)
