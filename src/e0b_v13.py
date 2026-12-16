"""Synthetic-only v1.3 candidate. Observed-event Gaussian approximation."""
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy import stats

from src import e0b_fit as F


@dataclass
class Recording:
    current_pa: np.ndarray
    voltage_mv: np.ndarray
    events: np.ndarray
    usable: np.ndarray
    recording_sd: float = .1

    def __post_init__(self):
        n = self.current_pa.size
        if (n != self.events.size or n != 10*self.voltage_mv.size
                or self.usable.shape != self.voltage_mv.shape or self.recording_sd <= 0):
            raise ValueError("Expected 10 kHz current, events and 1 kHz block observations")
        if not np.isfinite(self.current_pa).all() or not np.isfinite(self.voltage_mv[self.usable]).all():
            raise ValueError("Non-finite observations")

    def args(self):
        special = self.events.reshape(-1, 10).any(1)
        # Mark the event block and three following blocks for exact refractory updates.
        special = np.convolve(special.astype(int), np.ones(4), mode="full")[:len(special)] > 0
        return self.current_pa, self.voltage_mv, self.events, self.usable, special, self.recording_sd


@njit(cache=True)
def transition(a, b):
    # Rows for V_end, R*eta_end and mean(V). Initial state plus 10 innovations.
    h = np.zeros((3, 12))
    h[0,0], h[1,1] = 1., 1.
    for i in range(10):
        for j in range(12):
            h[0,j] = a*h[0,j] + (1-a)*h[1,j]
            h[2,j] += h[0,j]*.1
            h[1,j] *= b
        h[1,i+2] = np.sqrt(1-b*b)
    q = np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            for k in range(2,12):
                q[i,j] += h[i,k]*h[j,k]
    return h, q


@njit(cache=True, nogil=True)
def loglik(z, cur, obs, events, usable, special, sd):
    """Filter [V-E_L, R*eta] in mV. Spike times are exogenous reset commands.
    At each event use a noisy pre-reset threshold constraint. No survival term.
    """
    tau, r, el, gap = 10.**z[0], 10.**z[1]*.001, z[2], z[3]
    a = np.exp(-.1/tau)
    decay = np.exp(-.1/(10.**z[4]))
    b = np.exp(-.1/(10.**z[8] if len(z) == 9 else 5.))
    scale2 = (r*z[6])**2
    h, noise = transition(a, b)
    noise *= scale2
    aa, ab, bb, d, e = h[0,0], h[0,1], h[1,1], h[2,0], h[2,1]
    v, u, adaptation = min(cur[0]*r, gap-.1), 0., 0.
    p00, p01, p11 = 0., 0., scale2
    score, until = 0., -1.
    for t in range(obs.size):
        if special[t]:
            # All blocks with a reset/refractory step are masked in the observations.
            for k in range(t*10, t*10+10):
                if k*.0001 < until and not events[k]:
                    v, p00, p01 = z[7], 0., 0.
                else:
                    v = a*v + (1-a)*(r*(cur[k]-adaptation)+u)
                    p00 = a*a*p00 + 2*a*(1-a)*p01 + (1-a)**2*p11
                    p01 = a*p01+(1-a)*p11
                adaptation *= decay
                if events[k]:
                    var = p00 + .25**2
                    error = gap - v
                    score -= .5*(np.log(2*np.pi*var) + error**2/var)
                    u += p01*error/var
                    p11 -= p01*p01/var
                    v, p00, p01 = z[7], 0., 0.
                    adaptation += z[5]
                    until = (k+1)*.0001 + .002
                u *= b
                p01 *= b
                p11 = b*b*p11 + (1-b*b)*scale2
            continue
        mean = 0.
        for k in range(t*10, t*10+10):
            v = a*v + (1-a)*r*(cur[k]-adaptation)
            mean += .1*v
            adaptation *= decay
        v += ab*u
        mean += e*u
        u *= bb
        s00 = aa*aa*p00 + 2*aa*ab*p01 + ab*ab*p11 + noise[0,0]
        s01 = bb*(aa*p01+ab*p11) + noise[0,1]
        s11 = bb*bb*p11 + noise[1,1]
        if usable[t]:
            t0, t1 = d*p00 + e*p01, d*p01 + e*p11
            var = d*t0 + e*t1 + noise[2,2] + sd*sd
            c0 = aa*t0+ab*t1+noise[0,2]
            c1 = bb*t1+noise[1,2]
            error = obs[t]-el-mean
            score -= .5*(np.log(2*np.pi*var) + error**2/var)
            v += c0*error/var
            u += c1*error/var
            s00 -= c0*c0/var
            s01 -= c0*c1/var
            s11 -= c1*c1/var
        p00, p01, p11 = s00, s01, s11
    return score


LOW = np.r_[F.SPACE.lo, -10.]
HIGH = np.r_[F.SPACE.hi, 10.]


def admissible(z):
    ok = np.all((z[...,:8] >= LOW) & (z[...,:8] <= HIGH), axis=-1) & (z[...,7] < z[...,3])
    if z.shape[-1] == 9:
        ok &= (z[...,8] >= np.log10(2.)) & (z[...,8] <= np.log10(12.))
    return ok


def prior_logpdf(z, prior):
    # Common uniform reset conditional on gap. No borrowing of reset across cells.
    return np.where(admissible(z), prior.logpdf(z[:,:7])-np.log(10+np.minimum(10,z[:,3])), -np.inf)


def prior_sample(prior, n, rng):
    from src.e0b_v12 import from_normal
    z = from_normal(rng.standard_normal((n, 7)), prior)
    return np.c_[z, rng.uniform(-10., np.minimum(10., z[:,3]))]

# Coordinates with roughly comparable posterior curvature for mode finding.
CENTER = np.array([np.log10(40), np.log10(350), -75., 30., np.log10(50.), 40., 20., 0.])
STEP = np.array([.018, .012, .12, .16, .085, 7., .65, .45])


def objective(records):
    args = [s.args() for s in records]
    def ll(z):
        return sum(loglik(z, *rec) for rec in args)
    return ll


def scales(dim):
    return STEP if dim == 8 else np.r_[STEP, .02]


def laplace(ll, start=CENTER, anchor=None):
    # Anchor proposals follow the nonlinear A / decay ridge even near a boundary.
    dim = len(start)
    step = scales(dim)
    lo, hi = (LOW, HIGH) if dim == 8 else (np.r_[LOW,np.log10(2.)], np.r_[HIGH,np.log10(12.)])
    center = np.array(start)
    if anchor is not None:
        center[4] = np.log10(anchor)
        center[5] = np.clip(start[5]*10**start[4]/anchor, 0., 300.)

    def loss(x):
        return -ll(center + step*x)

    bounds = list(zip((lo-center)/step, (hi-center)/step))
    if anchor is not None:
        bounds[4] = (0., 0.)
    opt = minimize(loss, np.zeros(dim), method="L-BFGS-B", bounds=bounds,
                   options={"eps": 2e-5, "ftol": 1.e-12, "maxiter": 200})
    x = opt.x
    delta = np.eye(dim)*.02
    hess = np.empty((dim,dim))
    for i in range(dim):
        for j in range(i+1):
            a, b = delta[i], delta[j]
            hess[i,j] = hess[j,i] = (loss(x+a+b)-loss(x+a-b)-loss(x-a+b)+loss(x-a-b))/(4*.02**2)
    if anchor is not None:
        # Set marginal log-decay SD to 0.10 while preserving conditional slopes.
        keep = np.arange(dim) != 4
        sub = hess[keep][:,keep]
        eig, basis = np.linalg.eigh(sub)
        conditional = (basis/np.maximum(eig,.003))@basis.T
        slope = np.ones(dim)
        slope[keep] = -conditional@hess[keep,4]
        cov = np.outer(slope,slope)*(.10/step[4])**2
        cov[np.ix_(keep, keep)] += conditional
    else:
        vals, vec = np.linalg.eigh(hess)
        cov = (vec/np.maximum(vals, .003))@vec.T
    return center+step*x, cov*np.outer(step,step), bool(opt.success)


def location_cov(z, logw):
    w = np.exp(logw-logsumexp(logw))
    # Limit pilot influence; no clipping of final weights.
    w = np.minimum(w, .025)
    w /= w.sum()
    mu = w @ z
    dx = z-mu
    return mu, (dx.T*w) @ dx + np.diag(.001*scales(z.shape[1])**2)


def sample_mixture(components, n, rng):
    # Each t distribution has full support. Rejected particles have zero target
    # mass and count towards n. No component-wise truncation constants.
    weights = np.array([p for p,_,_ in components])
    weights /= weights.sum()
    indices = rng.choice(len(weights), n, p=weights)
    z = np.empty((n,len(components[0][1])))
    densities = []
    for i, (_, loc, shape) in enumerate(components):
        count = np.sum(indices == i)
        dist = stats.multivariate_t(loc, shape, df=8)
        if count:
            z[indices == i] = dist.rvs(size=count, random_state=rng)
        densities.append(dist)
    z = z[admissible(z)]
    if len(z) < 2:
        raise ValueError("Proposal put fewer than two particles in support")
    lq = logsumexp(np.stack([np.log(p)+d.logpdf(z) for p,d in zip(weights,densities)]),axis=0)
    return z, lq


def estimate(records, priors, seed, n=16384, *, free_noise=False):
    """Fit all arms with the same pilot and final draws using common evidence."""
    ll = objective(records)
    pilot_rng, final_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    start = np.r_[CENTER, np.log10(5.)] if free_noise else CENTER
    mode, cov, success = laplace(ll, start)
    anchors = [laplace(ll, mode, a) for a in np.geomspace(11., 450., 8)]
    wide = [(1/len(anchors), m, c) for m,c,_ in anchors]
    components = [(1., mode, cov), (.25, mode, cov*4)] + wide
    diagnostics = dict(mode=mode.tolist(), optimizer_success=success, pilot=[], final_n=n,
                       anchors_successful=sum(int(a[2]) for a in anchors))
    for size in (1024, 2048):
        z, logq = sample_mixture(components, size, pilot_rng)
        logratio = np.array([ll(row) for row in z]) - logq
        components = [(.15, mode, cov), (.05, mode, cov*4)] + [(.25*p,m,c) for p,m,c in wide]
        phase = {}
        for name, prior in priors.items():
            lw = prior_logpdf(z, prior)+logratio
            phase[name] = F.ess(lw)
            mu, c = location_cov(z, lw)
            components.append((.55/len(priors), mu, c*1.12))
        diagnostics["pilot"].append(phase)
    z, logq = sample_mixture(components, n, final_rng)
    logratio = np.array([ll(row) for row in z])-logq
    diagnostics["in_support"] = len(z)
    results = {}
    for name, prior in priors.items():
        lw = prior_logpdf(z, prior)+logratio
        if not np.isfinite(lw).all():
            raise ValueError("Nonfinite weights")
        eff = F.ess(lw)
        results[name] = F.PMCResult(z, lw, eff, 1, eff >= 200.)
    return results, diagnostics


def source_prior(results):
    """Integrate each diagonal population scale over a fixed grid.

    Approximate each W marginal likelihood by a normal with the fitted mean
    and variance. Integrate a uniform population center and half-normal spread.
    Use predictive moments including center uncertainty for Student-t matching.
    """
    if len(results) != 8 or not all(r.converged for r in results):
        raise ValueError("All eight valid source fits are required")
    means = np.array([r.weights @ r.particles[:,:7] for r in results])
    var = np.array([r.weights @ ((r.particles[:,:7]-m)**2) for r,m in zip(results,means)])
    loc, scales, diagnostics = [], [], []
    for i, (lo, hi) in enumerate(zip(F.SPACE.lo, F.SPACE.hi)):
        width = hi-lo
        spread = np.geomspace(width*1e-5, width, 512)
        precision = 1/(var[:,i,None]+spread**2)
        uncertainty = 1/precision.sum(0)
        center = uncertainty*(precision*means[:,i,None]).sum(0)
        lp = .5*(np.log(precision) - (means[:,i,None]-center)**2*precision).sum(0)
        lp += .5*np.log(uncertainty) - .5*(4*spread)**2/width**2 + np.log(spread)
        # Gaussian integral over population location restricted to [lo,hi].
        sd = np.sqrt(uncertainty)
        a, b = (lo-center)/sd, (hi-center)/sd
        lp += np.log(ndtr(b)-ndtr(a))
        w = np.exp(lp-logsumexp(lp))
        cm, cv = stats.truncnorm.stats(a,b,loc=center,scale=sd,moments="mv")
        mu = w @ cm
        predictive_var = w @ (cv + spread**2 + (cm-mu)**2)
        loc.append(float(mu))
        scales.append(float(np.sqrt(predictive_var*5/7)))
        diagnostics.append(dict(mean_spread=float(w@spread), edge_mass=float(w[0]+w[-1])))
    prior = F.StudentTPrior(loc, scales)
    return prior, dict(center_z=loc, center=F.SPACE.as_dict(loc), scales=scales, grid=diagnostics)


def arms(results):
    prior, info = source_prior(results)
    tau = [r["mean_spread"] for r in info["grid"]]
    return {"W": F.WeakPrior(), "S": prior, "S-": F.mismatched(prior, tau),
            "S+": F.mismatched(prior, tau, -2.), "Sx3": F.widened(prior)}, info
