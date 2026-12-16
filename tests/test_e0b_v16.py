"""Synthetic v1.6 checks, separate from confirmation."""
import unittest
import numpy as np
from scipy.stats import multivariate_normal
from scripts import e0b_v16_validation as X
from src import e0b_v16 as B, e0b_v13 as M


class FlexibleNoiseTests(unittest.TestCase):
    def dense(self, period, rho):
        n = 100
        shift = np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
        z = np.r_[M.CENTER,np.log10([1.4,21.])]
        if period:
            times = np.where((np.arange(n)//(period*10))%2==0,1.4,21.)
            cum = np.cumsum(.1/times)
            noise = np.exp(-np.abs(np.subtract.outer(cum,cum)))
        else:
            z = np.r_[z,.44]
            noise = .44*np.exp(-.1*shift/1.4)+.56*np.exp(-.1*shift/21.)
        a = np.exp(-.1/10**z[0])
        filt = np.tril((1-a)*a**shift).reshape(-1,10,n).mean(1)
        block = (rho**shift).reshape(n//10,10,n//10,10).mean((1,3))
        cov = (10**z[1]*.001*z[6])**2*filt@noise@filt.T + block*.01/block[0,0]
        obs = np.linspace(-.3,.2,n//10)
        use = np.arange(n//10)!=4
        rec = M.Recording(np.zeros(n),z[2]+obs,np.zeros(n,bool),use)
        dense = multivariate_normal.logpdf(obs[use],cov=cov[np.ix_(use,use)])
        self.assertAlmostEqual(B.dual(z,period,rho,*rec.args()),dense,places=8)

    def test_ar_block_covariance(self):
        self.dense(0,.65)

    def test_switch_boundary(self):
        self.dense(3,0.)
        self.dense(2,.61)

    def test_equal_scales_with_reset(self):
        events = np.zeros(1000,bool)
        events[289] = True
        keep = np.ones(100,bool)
        keep[27:35] = False
        rec = M.Recording(np.arange(1000)*.02,np.full(100,-75.),events,keep)
        z = np.r_[M.CENTER,.75]
        for f in (.25,.62):
            self.assertAlmostEqual(B.dual(np.r_[z,.75,f],0,0.,*rec.args()),
                                   M.loglik(z,*rec.args()),places=7)

    def test_silent_mixture_sampling(self):
        mu = np.r_[M.CENTER,np.log10([1.,18.]),.5]
        z,q = B.sample([(1.,mu,np.diag(B.scales(11)**2))],1024,
                       np.random.default_rng(771),[X.F.WeakPrior()])
        self.assertTrue(B.admissible(z).all() and np.isfinite(q).all())
        self.assertTrue((z[:,8:].std(0)>.01).all())
        for j in (8,9,10):
            invalid = z[:1].copy()
            invalid[:,j] = B.bounds(11)[1][j]+.1
            self.assertFalse(B.admissible(invalid)[0])

    def test_forecast_clock(self):
        x = np.ones(35)
        z = np.r_[M.CENTER,np.log10([2.,13.])]
        B.process_noise(x,np.zeros(len(x)),z,3,13)
        for j in range(1,len(x)):
            r = np.exp(-.1/(2. if j+13<30 else 13.))
            self.assertAlmostEqual(x[j],r*x[j-1]+np.sqrt(1-r*r))

    def test_forecast_mixture(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=500000)
        z = np.r_[M.CENTER,np.log10([1.5,16.]),.33]
        B.process_noise(x,rng.normal(size=len(x)),z,0,0)
        self.assertAlmostEqual(x.std(),1.,delta=.05)
        self.assertAlmostEqual(np.corrcoef(x[10:],x[:-10])[0,1],
                               .33*np.exp(-1/1.5)+.67*np.exp(-1/16),delta=.04)

    def test_scarcity_pairing(self):
        key = (X.DEV,0,"target",0)
        _,_,ref,_,obs,_ = X.case(key,"continuous")
        for c,f in X.LEVELS.items():
            _,_,recs,counts,y,meta = X.case(key,c)
            np.testing.assert_array_equal(y,obs)
            np.testing.assert_array_equal(recs[1].voltage_mv,ref[1].voltage_mv)
            n = len(recs[0].current_pa)
            np.testing.assert_allclose(recs[0].current_pa+5,(ref[0].current_pa[:n]+5)*f,atol=1e-10)
            if c=="prefix":
                self.assertEqual(meta[0]["bins"],810)
                np.testing.assert_array_equal(recs[0].voltage_mv,ref[0].voltage_mv[:18220])

    def test_b2_exposure(self):
        cal = np.array([[0,1,2,0],[0,1,2,1]])
        seg = np.array([0,0,1,1])
        out = X.exposure_rates(cal,[{"bins":3},{"bins":4}],seg)
        np.testing.assert_allclose(out,[[.5,.5,5/3,5/3]])
        with self.assertRaises(ValueError):
            X.exposure_rates(cal[:1],[{"bins":2}],seg)

    def test_bound_aware_proposal(self):
        z = np.r_[M.CENTER,np.log10([1.,20.]),.5]
        optimum = z.copy()
        optimum[-1] = .92
        def objective(x):
            return -.5*np.sum(((x-optimum)/B.scales(11))**2)
        mode,cov,ok,shift = B.laplace(objective,z)
        self.assertTrue(ok)
        self.assertAlmostEqual(mode[-1],.85)
        self.assertTrue(.15<mode[-1]+shift[-1]<.85)
        self.assertLess(cov[-1,-1],.03**2)
