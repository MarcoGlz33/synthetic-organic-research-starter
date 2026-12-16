"""Synthetic robustness model. Conditional template selection and censored silence."""
import numpy as np
from numba import njit
from scipy.special import log_ndtr, logsumexp
from scipy import stats

from src import e0b_v13 as base, e0b_fit as F

# Two independent OU states contribute additively to the voltage.
# For alternating noise the second state has zero variance.
@njit(cache=True)
def dual(z, switch, cur, obs, events, usable, special, sd):
    a, r, el, gap = np.exp(-.1/10**z[0]), 10**z[1]*.001, z[2], z[3]
    decay = np.exp(-.1/10**z[4])
    scale = (r*z[6])**2
    f = 1. if switch else .6
    s, l = scale*f, scale*(1-f)
    fast = np.exp(-.1/(2. if switch else 1.))
    slow = np.exp(-.1/(16. if switch else 24.))
    hf, qf = base.transition(a,fast)
    hl, ql = base.transition(a,slow)
    v, x, y, adapt = min(cur[0]*r,gap-.1), 0., 0., 0.
    vv, vx, vy, xx, xy, yy = 0., 0., 0., s, 0., l
    score, until = 0., -1.
    g = 1-a
    for t in range(len(obs)):
        alt = switch and (t//500)%2 == 1
        h = hl if alt else hf
        q = ql if alt else qf
        b = slow if alt else fast
        if special[t]:
            for k in range(10*t,10*t+10):
                if k*.0001 < until and not events[k]:
                    v, vv, vx, vy = z[7], 0., 0., 0.
                else:
                    v = a*v+g*(r*(cur[k]-adapt)+x+y)
                    vv = a*a*vv+2*a*g*(vx+vy)+g*g*(xx+2*xy+yy)
                    vx, vy = a*vx+g*(xx+xy), a*vy+g*(xy+yy)
                adapt *= decay
                if events[k]:
                    var, err = vv+.25**2, gap-v
                    score -= .5*(np.log(2*np.pi*var)+err**2/var)
                    x, y = x+vx*err/var, y+vy*err/var
                    xx, xy, yy = xx-vx*vx/var, xy-vx*vy/var, yy-vy*vy/var
                    v, vv, vx, vy = z[7], 0., 0., 0.
                    adapt += z[5]
                    until = (k+1)*.0001+.002
                x, y, vx, vy = b*x, slow*y, b*vx, slow*vy
                xx, xy, yy = b*b*xx+(1-b*b)*s,b*slow*xy,slow*slow*yy+(1-slow*slow)*l
            continue
        mean = 0.
        for k in range(10*t,10*t+10):
            v = a*v+g*r*(cur[k]-adapt)
            mean += .1*v
            adapt *= decay
        A,B,C,D,E = h[0,0],h[0,1],hl[0,1],h[1,1],hl[1,1]
        d,e,j = h[2,0],h[2,1],hl[2,1]
        v, mean, x, y = v+B*x+C*y,mean+e*x+j*y,D*x,E*y
        av, ax, ay = A*vv+B*vx+C*vy,A*vx+B*xx+C*xy,A*vy+B*xy+C*yy
        nv = A*av+B*ax+C*ay+s*q[0,0]+l*ql[0,0]
        nx, ny = D*ax+s*q[0,1],E*ay+l*ql[0,1]
        ux, cross, uy = D*D*xx+s*q[1,1],D*E*xy,E*E*yy+l*ql[1,1]
        if usable[t]:
            tv, tx, ty = d*vv+e*vx+j*vy,d*vx+e*xx+j*xy,d*vy+e*xy+j*yy
            var = d*tv+e*tx+j*ty+s*q[2,2]+l*ql[2,2]+sd*sd
            cv, cx, cy = A*tv+B*tx+C*ty+s*q[0,2]+l*ql[0,2],D*tx+s*q[1,2],E*ty+l*ql[1,2]
            err = obs[t]-el-mean
            score -= .5*(np.log(2*np.pi*var)+err**2/var)
            v, x, y = v+cv*err/var,x+cx*err/var,y+cy*err/var
            nv, nx, ny = nv-cv*cv/var,nx-cv*cx/var,ny-cv*cy/var
            ux, cross, uy = ux-cx*cx/var,cross-cx*cy/var,uy-cy*cy/var
        vv,vx,vy,xx,xy,yy = nv,nx,ny,ux,cross,uy
    return score


def criterion(records, family):
    args = [r.args() for r in records]
    # A single soft lower bound per completely silent sweep avoids treating
    # highly correlated block peaks as independent survival observations.
    peaks = [(r.voltage_mv[r.usable].max(), np.hypot(.25,r.recording_sd))
             for r in records if not r.events.any()]
    def ll(z):
        censor = sum(log_ndtr((z[2]+z[3]-peak)/sd) for peak,sd in peaks)
        if family == "single":
            return censor+sum(base.loglik(z,*a) for a in args)
        return censor+sum(dual(z,family=="switching",*a) for a in args)
    return ll


def regularize(shape):
    # Repair only proposal densities. Use identical shapes to draw and score.
    eig, vec = np.linalg.eigh((shape+shape.T)*.5)
    floor = max(1e-12, eig[-1]*1e-9)
    return (vec*np.maximum(eig,floor))@vec.T


def sample(components, n, rng, silent_priors):
    if not silent_priors:
        return base.sample_mixture([(p,m,regularize(c)) for p,m,c in components],n,rng)
    # Marginal t proposals on the identifiable coordinates, independent
    # mixture of exact arm priors on gap, adaptation and conditional reset.
    idx = [0,1,2,6]+([8] if len(components[0][1])==9 else [])
    probs = np.array([p for p,_,_ in components],float)
    probs /= probs.sum()
    labels = rng.choice(len(probs),n,p=probs)
    z = np.empty((n,len(components[0][1])))
    dist = []
    for i,(_,m,c) in enumerate(components):
        t = stats.multivariate_t(m[idx],regularize(c[np.ix_(idx,idx)]),df=8)
        dist.append(t)
        rows = np.flatnonzero(labels==i)
        if len(rows):
            z[np.ix_(rows,idx)] = t.rvs(size=len(rows),random_state=rng)
    labels = rng.integers(len(silent_priors),size=n)
    for i,prior in enumerate(silent_priors):
        rows = np.flatnonzero(labels==i)
        if len(rows):
            z[np.ix_(rows,[3,4,5,7])] = base.prior_sample(prior,len(rows),rng)[:,[3,4,5,7]]
    z = z[base.admissible(z)]
    if len(z)<2:
        raise ValueError("Insufficient support for silent proposal")
    q = logsumexp([np.log(p)+t.logpdf(z[:,idx]) for p,t in zip(probs,dist)],axis=0)
    # Normalized marginal densities of the three independent coordinates.
    factors = []
    for prior in silent_priors:
        sl = slice(3,6)
        lo,hi = F.SPACE.lo[sl], F.SPACE.hi[sl]
        if isinstance(prior,F.WeakPrior):
            factors.append(np.full(len(z),-np.log(hi-lo).sum()))
        else:
            loc,scale = prior.loc[sl],prior.scale[sl]
            factors.append(stats.t.logpdf((z[:,sl]-loc)/scale,prior.df).sum(1)
                -np.log(scale).sum()-np.log(stats.t.cdf((hi-loc)/scale,prior.df)
                                            -stats.t.cdf((lo-loc)/scale,prior.df)).sum())
    return z,q+logsumexp(factors,axis=0)-np.log(len(factors))-np.log(10+np.minimum(10,z[:,3]))


def estimate(records, priors, seed, n=16384):
    silent = list(priors.values()) if not any(r.events.any() for r in records) else []
    candidates = {}
    for family in ("single","mixture","switching"):
        ll = criterion(records,family)
        start = np.r_[base.CENTER,np.log10(5.)] if family=="single" else base.CENTER
        mode,cov,success = base.laplace(ll,start)
        candidates[family] = (ll(mode),mode,cov,success,ll)
    scores = {k:float(v[0]) for k,v in candidates.items()}
    family = max(scores,key=scores.get)
    if scores[family]-scores["single"] < 8.:
        family = "single"
    _,mode,cov,success,ll = candidates[family]
    pilot_rng, final_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    anchors = [] if silent else [base.laplace(ll, mode, a) for a in np.geomspace(11.,450.,8)]
    wide = [(1/len(anchors), m, c) for m,c,_ in anchors]
    components = [(1., mode, cov), (.25, mode, cov*4)] + wide
    diagnostics = dict(family=family, profile=scores, silent=bool(silent), mode=mode.tolist(), optimizer_success=success, pilot=[], final_n=n,
                       anchors_successful=sum(int(a[2]) for a in anchors))
    for size in (1024, 2048):
        z, logq = sample(components, size, pilot_rng,silent)
        logratio = np.array([ll(row) for row in z]) - logq
        components = [(.15, mode, cov), (.05, mode, cov*4)] + [(.25*p,m,c) for p,m,c in wide]
        phase = {}
        for name, prior in priors.items():
            lw = base.prior_logpdf(z, prior)+logratio
            phase[name] = F.ess(lw)
            mu, c = base.location_cov(z, lw)
            components.append((.55/len(priors), mu, c*1.12))
        diagnostics["pilot"].append(phase)
    z, logq = sample(components, n, final_rng,silent)
    logratio = np.array([ll(row) for row in z])-logq
    diagnostics["in_support"] = len(z)
    results = {}
    for name, prior in priors.items():
        lw = base.prior_logpdf(z, prior)+logratio
        if not np.isfinite(lw).all():
            raise ValueError("Nonfinite weights")
        eff = F.ess(lw)
        results[name] = F.PMCResult(z, lw, eff, 1, eff >= 200.)
    return results, diagnostics

def detect(raw, labels, sd):
    """Find hard or gradual synthetic drops and estimate onset by ramp fitting."""
    from scipy.signal import find_peaks
    means = np.convolve(raw,np.ones(10)/10,mode="valid")
    drop = means[:-10]-means[10:]
    peaks = find_peaks(drop,height=max(4.,5*sd),distance=20)[0]+10
    found = []
    for k in peaks:
        near = np.any(np.abs(labels-k)<=18)
        if not near and drop[k-10]<max(8.,8*sd):
            continue
        if k<20 or k+20>len(raw):
            found.append(k)
            continue
        window = raw[k-20:k+20]
        level, low = window[:6].mean(),window[-6:].mean()
        widths = np.arange(1,20)[:,None]
        starts = np.arange(-12,4)[None,:]
        # Width one is the hard reset. Wider ramps reach reset at width-1.
        grid = np.arange(-20,20)[None,None,:]
        pred = level+(low-level)*np.clip((grid-starts[:,:,None]+1)/widths[:,:,None],0.,1.)
        err = ((pred-window)**2).sum(2)
        found.append(k+int(starts[0,np.unravel_index(err.argmin(),err.shape)[1]]))
    return np.array(found,dtype=int)


@njit(cache=True)
def template_noise(normals, extra, switching, offset):
    """Unit stationary variance, aligned with the full waveform clock."""
    fast,slow = np.exp(-.1/1.),np.exp(-.1/24.)
    a,b = np.exp(-.1/2.),np.exp(-.1/16.)
    x,y = normals[0],extra[0]
    for i in range(len(normals)):
        if switching:
            rho = a if ((i+offset)//5000)%2==0 else b
            if i:
                x = rho*x+np.sqrt(1-rho*rho)*normals[i]
            normals[i] = x
        else:
            if i:
                x = fast*x+np.sqrt(1-fast*fast)*normals[i]
                y = slow*y+np.sqrt(1-slow*slow)*extra[i]
            normals[i] = np.sqrt(.6)*x+np.sqrt(.4)*y
