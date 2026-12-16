"""Synthetic robustness model. Continuous noise parameters conditional on selected family."""
import numpy as np
from numba import njit
from scipy.special import log_ndtr, logsumexp
from scipy import stats

from scipy.optimize import minimize
from src import e0b_v13 as base, e0b_fit as F, e0b_v15 as old

# Two independent OU states contribute additively to the voltage.
# For alternating noise the second state has zero variance.
@njit(cache=True)
def dual(z, period, rho, cur, obs, events, usable, special, sd):
    a, r, el, gap = np.exp(-.1/10**z[0]), 10**z[1]*.001, z[2], z[3]
    decay = np.exp(-.1/10**z[4])
    scale = (r*z[6])**2
    f = z[10] if len(z)==11 else 1.
    s, l = scale*f, scale*(1-f)
    fast = np.exp(-.1/(10**z[8]))
    slow = np.exp(-.1/(10**z[9] if len(z)>9 else 5.))
    hf, qf = base.transition(a,fast)
    hl, ql = base.transition(a,slow)
    v, x, y, adapt = min(cur[0]*r,gap-.1), 0., 0., 0.
    vv, vx, vy, xx, xy, yy = 0., 0., 0., s, 0., l
    score, until = 0., -1.
    # Future block-average AR(1) errors have covariance c1 * phi**(lag-1).
    # Track conditional corrections to their means, variance and state cross terms.
    phi = rho**10
    denom = 10.
    for lag in range(1,10):
        denom += 2*(10-lag)*rho**lag
    c1 = sd*sd*rho*((1-phi)/(1-rho))**2/denom
    mn,dv,vn,xn,yn = 0.,0.,0.,0.,0.
    g = 1-a
    for t in range(len(obs)):
        alt = period>0 and (t//period)%2 == 1
        boundary = period>0 and (t+1)%period==0
        h = hl if alt else hf
        q = ql if alt else qf
        b = slow if alt else fast
        if special[t]:
            for k in range(10*t,10*t+10):
                if k*.0001 < until and not events[k]:
                    v, vv, vx, vy = z[7], 0., 0., 0.
                    vn = 0.
                else:
                    vn = a*vn+g*(xn+yn)
                    v = a*v+g*(r*(cur[k]-adapt)+x+y)
                    vv = a*a*vv+2*a*g*(vx+vy)+g*g*(xx+2*xy+yy)
                    vx, vy = a*vx+g*(xx+xy), a*vy+g*(xy+yy)
                adapt *= decay
                if events[k]:
                    var, err = vv+.25**2, gap-v
                    score -= .5*(np.log(2*np.pi*var)+err**2/var)
                    mn += vn*err/var
                    dv -= vn*vn/var
                    xn,yn = xn-vx*vn/var,yn-vy*vn/var
                    x, y = x+vx*err/var, y+vy*err/var
                    xx, xy, yy = xx-vx*vx/var, xy-vx*vy/var, yy-vy*vy/var
                    v, vv, vx, vy = z[7], 0., 0., 0.
                    vn = 0.
                    adapt += z[5]
                    until = (k+1)*.0001+.002
                if boundary and k%10==9:
                    b = fast if alt else slow
                xn,yn = b*xn,slow*yn
                x, y, vx, vy = b*x, slow*y, b*vx, slow*vy
                xx, xy, yy = b*b*xx+(1-b*b)*s,b*slow*xy,slow*slow*yy+(1-slow*slow)*l
            mn,dv,vn,xn,yn = phi*mn,phi*phi*dv,phi*vn,phi*xn,phi*yn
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
        cross_obs = d*vn+e*xn+j*yn
        vn,xn,yn = A*vn+B*xn+C*yn,D*xn,E*yn
        if usable[t]:
            tv, tx, ty = d*vv+e*vx+j*vy,d*vx+e*xx+j*xy,d*vy+e*xy+j*yy
            var = d*tv+e*tx+j*ty+s*q[2,2]+l*ql[2,2]+sd*sd
            cv, cx, cy = A*tv+B*tx+C*ty+s*q[0,2]+l*ql[0,2],D*tx+s*q[1,2],E*ty+l*ql[1,2]
            var += dv+2*cross_obs
            cv,cx,cy = cv+vn,cx+xn,cy+yn
            err = obs[t]-el-mean-mn
            cn = c1+phi*(dv+cross_obs)
            mn,dv = phi*mn+cn*err/var,phi*phi*dv-cn*cn/var
            vn,xn,yn = phi*vn-cv*cn/var,phi*xn-cx*cn/var,phi*yn-cy*cn/var
            score -= .5*(np.log(2*np.pi*var)+err**2/var)
            v, x, y = v+cv*err/var,x+cx*err/var,y+cy*err/var
            nv, nx, ny = nv-cv*cv/var,nx-cv*cx/var,ny-cv*cy/var
            ux, cross, uy = ux-cx*cx/var,cross-cx*cy/var,uy-cy*cy/var
        else:
            mn,dv,vn,xn,yn = phi*mn,phi*phi*dv,phi*vn,phi*xn,phi*yn
        if boundary:
            # Block observation uses the old state. Only the last state
            # transition generates the first sample of the next interval.
            ratio = (fast if alt else slow)/b
            x,nx,cross,xn = ratio*x,ratio*nx,ratio*cross,ratio*xn
            ux = s+ratio**2*(ux-s)
        vv,vx,vy,xx,xy,yy = nv,nx,ny,ux,cross,uy
    return score



def criterion(records, period=0):
    args = [(r.measurement_rho if r.measurement_rho>.15 else 0.,r.args()) for r in records]
    peaks = [(r.voltage_mv[r.usable].max(), np.hypot(.25,r.recording_sd))
             for r in records if not r.events.any()]
    def ll(z):
        score = sum(log_ndtr((z[2]+z[3]-peak)/sd) for peak,sd in peaks)
        for rho,a in args:
            score += base.loglik(z,*a) if len(z)==9 and not rho else dual(z,period,rho,*a)
        return score
    return ll


def bounds(dim):
    if dim==9:
        return np.r_[base.LOW,np.log10(2.)],np.r_[base.HIGH,np.log10(12.)]
    if dim not in (10,11):
        raise ValueError("Unexpected covariance dimension")
    return (np.r_[base.LOW,np.log10([.5,9.]),.15][:dim],
            np.r_[base.HIGH,np.log10([3.5,36.]),.85][:dim])


def admissible(z):
    lo,hi = bounds(z.shape[1])
    return ((z>=lo)&(z<=hi)).all(axis=1)&(z[:,7]<z[:,3])


def scales(dim):
    return np.r_[base.STEP,.02,.03,.03][:dim]


def laplace(ll, start, anchor=None):
    # Anchor proposals follow the nonlinear A / decay ridge even near a boundary.
    dim = len(start)
    step = scales(dim)
    lo, hi = bounds(dim)
    center = np.array(start)
    if anchor is not None:
        center[4] = np.log10(anchor)
        center[5] = np.clip(start[5]*10**start[4]/anchor, 0., 300.)

    def loss(x):
        return -ll(center + step*x)

    limits = list(zip((lo-center)/step, (hi-center)/step))
    if anchor is not None:
        limits[4] = (0., 0.)
    opt = minimize(loss, np.zeros(dim), method="L-BFGS-B", bounds=limits,
                   options={"eps": 2e-5, "ftol": 1.e-12, "maxiter": 300, "maxls": 40})
    if not opt.success:
        retry = minimize(loss,opt.x,method="L-BFGS-B",bounds=limits,
                        options={"eps":5e-6,"ftol":1e-10,"maxiter":300,"maxls":50})
        if retry.fun<=opt.fun+1e-7:
            opt = retry
    x = opt.x
    delta = np.eye(dim)*.02
    hess = np.empty((dim,dim))
    for i in range(dim):
        for j in range(i+1):
            a, b = delta[i], delta[j]
            hess[i,j] = hess[j,i] = (loss(x+a+b)-loss(x+a-b)-loss(x-a+b)+loss(x-a-b))/(4*.02**2)
    # At an active bound the inward tail can be exponential on a much
    # shorter scale than implied by the Hessian alone. Use its local slope
    # for a moment-matched proposal only. The weights use the original ll.
    push = np.zeros(dim)
    for i,(left,right) in enumerate(limits):
        if right == left:
            continue
        sign = 1 if x[i]-left < 1.e-6 else (-1 if right-x[i] < 1.e-6 else 0)
        if sign:
            delta_i = delta[i]*.005
            g = (loss(x+delta_i)-loss(x-delta_i))/.0002
            if g*sign>0:
                hess[i,i] += g*g
                push[i] = g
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
    return center+step*x, cov*np.outer(step,step), bool(opt.success), step*(cov@push)


def location_cov(z, logw):
    w = np.exp(logw-logsumexp(logw))
    # Limit pilot influence; no clipping of final weights.
    w = np.minimum(w, .025)
    w /= w.sum()
    mu = w @ z
    dx = z-mu
    return mu, (dx.T*w) @ dx + np.diag(.001*scales(z.shape[1])**2)


def sample(components, n, rng, silent_priors):

    # Marginal t proposals on the identifiable coordinates, independent
    # mixture of exact arm priors on gap, adaptation and conditional reset.
    dim = len(components[0][1])
    idx = [0,1,2,6,*range(8,dim)] if silent_priors else list(range(dim))
    probs = np.array([p for p,_,_ in components],float)
    probs /= probs.sum()
    labels = rng.choice(len(probs),n,p=probs)
    z = np.empty((n,len(components[0][1])))
    dist = []
    for i,(_,m,c) in enumerate(components):
        t = stats.multivariate_t(m[idx],old.regularize(c[np.ix_(idx,idx)]),df=8)
        dist.append(t)
        rows = np.flatnonzero(labels==i)
        if len(rows):
            z[np.ix_(rows,idx)] = t.rvs(size=len(rows),random_state=rng)
    labels = rng.integers(len(silent_priors),size=n) if silent_priors else None
    for i,prior in enumerate(silent_priors):
        rows = np.flatnonzero(labels==i)
        if len(rows):
            z[np.ix_(rows,[3,4,5,7])] = base.prior_sample(prior,len(rows),rng)[:,[3,4,5,7]]
    z = z[admissible(z)]
    if len(z)<2:
        raise ValueError("Insufficient support for silent proposal")
    q = logsumexp([np.log(p)+t.logpdf(z[:,idx]) for p,t in zip(probs,dist)],axis=0)
    if not silent_priors:
        return z,q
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


def estimate(records,priors,seed,n=16384):
    silent = list(priors.values()) if not any(r.events.any() for r in records) else []
    ll = criterion(records)
    single = laplace(ll,np.r_[base.CENTER,np.log10(5.)])
    initial = single[0][:8]
    mix = laplace(ll,np.r_[initial,np.log10([1.3,20.]),.5])
    start = np.r_[initial,np.log10([2.,16.])]
    period = max((400,500,600),key=lambda p:criterion(records,p)(start))
    alternating = criterion(records,period)
    switch = laplace(alternating,start)
    scores = dict(single=float(ll(single[0])),mixture=float(ll(mix[0])),
                  switching=float(alternating(switch[0])))
    family = max(scores,key=scores.get)
    if scores[family]-scores["single"]<8:
        family = "single"
    mode,cov,success,shift = dict(single=single,mixture=mix,switching=switch)[family]
    if family=="switching":
        ll = alternating
    else:
        period = 0
    pilot_rng, final_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    anchors = [] if silent else [laplace(ll, mode, a) for a in np.geomspace(11.,450.,8)]
    wide = [(1/len(anchors), m+sh, c) for m,c,_,sh in anchors]
    components = [(1., mode+shift, cov), (.25, mode, cov*4)] + wide
    diagnostics = dict(family=family, period=period, profile=scores, silent=bool(silent), mode=mode.tolist(), optimizer_success=success, pilot=[], final_n=n,
                       anchors_successful=sum(int(a[2]) for a in anchors))
    for size in (1024, 2048):
        z, logq = sample(components, size, pilot_rng,silent)
        logratio = np.array([ll(row) for row in z]) - logq
        components = [(.15, mode+shift, cov), (.05, mode, cov*4)] + [(.25*p,m,c) for p,m,c in wide]
        phase = {}
        for name, prior in priors.items():
            lw = base.prior_logpdf(z, prior)+logratio
            phase[name] = F.ess(lw)
            mu, c = location_cov(z, lw)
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


@njit(cache=True)
def process_noise(normals,extra,z,period,offset):
    """Transform common random numbers under the selected posterior draw."""
    fast,slow = np.exp(-.1/10**z[8]),np.exp(-.1/10**z[9])
    x,y = normals[0],extra[0]
    share = z[10] if len(z)==11 else 1.
    for i in range(len(normals)):
        if period:
            r = fast if ((i+offset)//(period*10))%2==0 else slow
            if i:
                x = r*x+np.sqrt(1-r*r)*normals[i]
            normals[i] = x
        else:
            if i:
                x = fast*x+np.sqrt(1-fast*fast)*normals[i]
                y = slow*y+np.sqrt(1-slow*slow)*extra[i]
            normals[i] = np.sqrt(share)*x+np.sqrt(1-share)*y
