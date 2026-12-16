"""v1.4 generated-only tests, no validation seeds or recordings."""
import unittest
from unittest.mock import patch
import numpy as np

from scripts import e0b_v14_validation as X


class RobustnessTests(unittest.TestCase):
    def test_residual_timescale(self):
        from scripts.e0b_v14_residuals import fitted_coordinates
        arm = dict(mean_z=[0.] * 8, effective_time_ms=3.7)
        self.assertAlmostEqual(10**fitted_coordinates(arm, "free")[8], 3.7)
        self.assertEqual(len(fitted_coordinates(arm, "fixed")), 8)
        with self.assertRaises(KeyError):
            fitted_coordinates(dict(mean_z=[0.] * 8), "free")

    def setUp(self):
        self.key = (X.DEV,0,"target",2)

    def test_raw_variance_estimator(self):
        for rho in (0.,.65):
            x = X.process(707,210200,"continuous",-.1/np.log(rho)) if rho else np.random.default_rng(7).normal(size=210200)
            v = X.V.estimate_recording_noise(.35*x)
            self.assertAlmostEqual(v["raw_sd"],.35,delta=.02)
            self.assertAlmostEqual(v["rho"],rho,delta=.04)
            self.assertAlmostEqual(v["block_sd"],np.std(.35*x.reshape(-1,10).mean(1)),delta=.01)

    def test_event_repair_and_false_positive(self):
        x = np.zeros(500)
        x[100:200], x[300:400] = 25., 20.
        labels = np.array([73,202])
        corrected = X.V.correct_events(x,labels,.35)
        np.testing.assert_array_equal(corrected,[200,400])
        metrics = X.V.detection_stats([200,400],labels)
        self.assertEqual((metrics["matched"],metrics["missed"],metrics["extra"]),(1,1,1))

    def test_generator_control_matches_reference(self):
        z,tau,_ = X.parameters(self.key)
        cur = X.stimuli(*self.key[:2])[0]
        rec,counts,meta = X.generate_sweep(self.key,"continuous",cur,0,True,True)
        p,sigma = X.F.to_model_parameters(z[:7], reset_offset_mv=z[7])
        drive = cur[0]-5e-12
        rng = np.random.default_rng(X.R.seed(*self.key,"drive",0,True))
        ref = X.R.simulate_stochastic_lif(drive,.0001,p,X.R.CurrentNoise(sigma,tau*.001),rng,
                                           initial_v=p.rest_v+p.resistance_ohm*drive[0])
        # The two generators use different stationary first draws. Check the
        # generated state and repeatability independently with an exact replay.
        noise = X.process(X.R.seed(*self.key,"drive",0,True),len(drive),"continuous",tau)
        path = X.R.simulate_stochastic_lif(drive+sigma*noise,.0001,p,X.R.CurrentNoise(0.,.005),
                                         np.random.default_rng(1),
                                         initial_v=p.rest_v+p.resistance_ohm*drive[0],engine="python")
        truth = np.histogram(path.spike_times_s,(cur[1]+np.arange(cur[2]+1)*200)*.0001)[0]
        np.testing.assert_array_equal(counts,truth)
        self.assertEqual(len(path.spike_times_s),meta["used"]["actual"])
        self.assertEqual(len(ref.voltage_v),len(path.voltage_v))

    def test_outside_family_signatures(self):
        lag = 100
        def corr(name):
            y = X.process(13,800000,name,5.)
            self.assertLess(abs(np.std(y)-1.),.06)
            return np.corrcoef(y[:-lag],y[lag:])[0,1]
        self.assertAlmostEqual(corr("continuous"),np.exp(-2),delta=.035)
        self.assertAlmostEqual(corr("mixture"),.6*np.exp(-10)+.4*np.exp(-10/24),delta=.045)
        self.assertAlmostEqual(corr("switching"),.5*(np.exp(-5)+np.exp(-10/16)),delta=.05)

    def test_measurement_changes_do_not_leak_to_scoring(self):
        with patch.object(X.R.D.C,"stimulus_template",side_effect=AssertionError("recording input")):
            a = X.case(self.key,"continuous")
            b = X.case(self.key,"correlated")
            c = X.case(self.key,"correlated",False)
        np.testing.assert_array_equal(a[5],b[5])
        np.testing.assert_array_equal(c[5],b[5])
        for x,y in zip(b[3],c[3]):
            np.testing.assert_array_equal(x.voltage_mv,y.voltage_mv)
            self.assertEqual(x.recording_sd,y.recording_sd)
        self.assertTrue(any(not np.array_equal(x.events,y.events) for x,y in zip(b[3],c[3])))

    def test_masked_unknown_noise_no_external_value(self):
        raw = np.random.default_rng(42).normal(size=210200)
        template = X.stimuli(*self.key[:2])[0]
        rec,_,_ = X.V.prepare(template[0],raw,np.array([],int),template)
        self.assertAlmostEqual(rec.recording_sd,1/np.sqrt(10),delta=.02)

    def test_silent_voltage_criterion_cannot_identify_spiking_coordinates(self):
        # In the absence of resets the v1.3 conditional criterion has no
        # survival term. This is a documented limitation, not a passing gate.
        record = X.M.Recording(np.zeros(20000),np.full(2000,-75.),np.zeros(20000,bool),
                               np.ones(2000,bool),.1)
        ll = X.M.objective([record])
        a = X.M.CENTER.copy()
        b = a.copy()
        b[[3,4,5,7]] = [20.,2.,100.,6.]
        self.assertEqual(ll(a),ll(b))

    def test_recovery_does_not_assign_a_true_timescale_to_mixture(self):
        class Fit:
            converged = True
            ess = 400.
            particles = np.random.default_rng(10).normal(size=(400,9))
            weights = np.full(400, 1/400.)
        z = X.M.CENTER.copy()
        for c in ("mixture","switching"):
            row = X.summary(Fit(),z,9.,"free",c)
            self.assertEqual(len(row["mean_z"]),8)
            self.assertEqual(len(row["truth_cdf"]),8)
            self.assertIn("effective_time_ms",row)
