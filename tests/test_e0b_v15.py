"""Generated-only v1.5 checks."""
import unittest
import numpy as np
from scipy.stats import multivariate_normal
from scripts import e0b_v15_validation as X
from src import e0b_v15 as A, e0b_v13 as B


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.key = (X.DEV,0,"target",0)
        self.z = B.CENTER.copy()

    def test_two_state_covariance(self):
        # Independent dense covariance calculation for four block means.
        n = 40
        a = np.exp(-.1/10**self.z[0])
        dt = np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
        cov = .6*np.exp(-.1*dt)+.4*np.exp(-.1*dt/24)
        filt = np.tril((1-a)*a**dt).reshape(4,10,n).mean(1)
        cov = (10**self.z[1]*.001*self.z[6])**2*filt@cov@filt.T+.01*np.eye(4)
        obs = np.array([.1,-.05,-.22,-.1])
        r = B.Recording(np.zeros(n),obs+self.z[2],np.zeros(n,bool),np.ones(4,bool))
        self.assertAlmostEqual(A.dual(self.z,False,*r.args()), multivariate_normal.logpdf(obs,cov=cov),places=8)

    def test_switching_first_segment_including_reset(self):
        events = np.zeros(1000,bool)
        events[442] = True
        keep = np.ones(100,bool)
        keep[43:51] = False
        r = B.Recording(np.arange(1000)*.03,np.full(100,-75.),events,keep)
        self.assertAlmostEqual(A.dual(self.z,True,*r.args()),
                               B.loglik(np.r_[self.z,np.log10(2.)],*r.args()),places=7)

    def test_silent_threshold(self):
        r = B.Recording(np.zeros(100),np.full(10,-52.),np.zeros(100,bool),np.ones(10,bool))
        ll = A.criterion([r],"single")
        z = np.r_[self.z,.7]
        high = ll(z)
        z[3] = 10.
        self.assertLess(ll(z),high-100.)

    def test_proposal_regularization(self):
        c = A.regularize(np.array([[1.,1.],[1.,1.-1e-12]]))
        np.linalg.cholesky(c)
        self.assertLess(np.linalg.cond(c),1.01e9)

    def test_silent_sampling(self):
        z,q = A.sample([(1.,self.z,np.diag(B.STEP**2))],4000,np.random.default_rng(10),
                       [X.F.WeakPrior()])
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(B.admissible(z).all())
        self.assertAlmostEqual(z[:,5].mean(),150.,delta=6.)

    def test_ramps(self):
        y = np.zeros(700)
        y[100:200] = 25.
        y[200:218] = np.linspace(25,0,19)[1:]
        y[400:500] = 25.
        np.testing.assert_array_equal(A.detect(y,np.array([199]),.3),[200,500])

    def test_paired_conditions(self):
        ref = X.case(self.key,"continuous")
        for name in ("gradual","quiet","correlated"):
            row = X.case(self.key,name,True,True)
            np.testing.assert_array_equal(row[5],ref[5])
        off = X.case(self.key,"offgrid",True,True)
        self.assertFalse(np.array_equal(ref[3][0].voltage_mv,off[3][0].voltage_mv))

    def test_forecast_noise_covariance(self):
        rng = np.random.default_rng(25)
        for switch in (True,False):
            x = rng.standard_normal(500000)
            A.template_noise(x,rng.standard_normal(len(x)),switch,0)
            self.assertAlmostEqual(x.std(),1.,delta=.05)
            if switch:
                seg = x.reshape(-1,5000)
                self.assertGreater(np.diff(seg[::2],axis=1).std(),2*np.diff(seg[1::2],axis=1).std())
            else:
                self.assertAlmostEqual(np.corrcoef(x[10:],x[:-10])[0,1],.6*np.exp(-1)+.4*np.exp(-1/24),delta=.04)
