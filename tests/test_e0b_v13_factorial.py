"""Generated-only checks on the two endpoints and orthogonal perturbations."""
import unittest
import numpy as np

from scripts import e0b_v13_factorial as X


class FactorTests(unittest.TestCase):
    def setUp(self):
        self.template = X.R.stimuli(X.R.DEV, 0)[0]
        self.truth = X.R.generator(X.R.DEV, 0, "target", 1)

    def record(self, c):
        return X.calibration(self.truth, self.template, 4918, c)[0]

    def test_endpoints(self):
        for c,scenario in ((X.CONDITIONS[0],"matched"),(X.CONDITIONS[-1],"stress")):
            a,y = X.calibration(self.truth,self.template,4918,c)
            b,x = X.R.simulate(self.truth,self.template,4918,scenario,True)
            np.testing.assert_array_equal(y,x)
            np.testing.assert_array_equal(a.events,b.events)
            np.testing.assert_allclose(a.voltage_mv,b.voltage_mv)

    def test_jitter_only_changes_event_evidence(self):
        clean = self.record((5,.1,0.))
        jitter = self.record((5,.1,.2))
        np.testing.assert_array_equal(clean.voltage_mv,jitter.voltage_mv)
        self.assertFalse(np.array_equal(clean.events,jitter.events))
        self.assertFalse(np.array_equal(clean.usable,jitter.usable))

    def test_recording_sd_only_changes_voltage(self):
        clean = self.record((5,.1,0.))
        noisy = self.record((5,.15,0.))
        np.testing.assert_array_equal(clean.events,noisy.events)
        np.testing.assert_array_equal(clean.usable,noisy.usable)
        self.assertAlmostEqual(np.std(noisy.voltage_mv-clean.voltage_mv),.05,delta=.002)
