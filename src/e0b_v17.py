"""E0b v1.7 synthetic robustness model: unbiased second-difference recording-noise
estimation, joint propagation of measurement scale and correlation uncertainty,
and fast-timescale ridge anchors for mixture proposals.
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, logsumexp

from src import e0b_fit as F, e0b_v13 as base, e0b_v15 as old, e0b_v16 as ref

# Exact variance of N(0, 1) truncated to its central 98% ([-z_0.99, +z_0.99]).
_TRUNC98_VAR = 0.8734649911150023
_RHO_GATE = 0.15
_LOG_SD_BOUND = 0.32
_RHO_HALFWIDTH = 0.15
_RHO_MAX = 0.95
_FAST_ANCHORS_MS = (0.58, 0.90, 1.45, 2.35)


def _d2_stats(seg):
    """Estimate stationary AR(1) recording parameters from 2nd-difference 98%-trimmed
    variances at strides 1 and 2. Second differences cancel local linear voltage slope.
    """
    def var_d2(stride):
        d = seg[2 * stride:] - 2.0 * seg[stride:-stride] + seg[:-2 * stride]
        d = d - np.median(d)
        lo, hi = np.percentile(d, [1.0, 99.0])
        sub = d[(d >= lo) & (d <= hi)]
        if sub.size < 10:
            raise ValueError("Insufficient samples for second-difference variance")
        return float(np.mean(sub * sub) / _TRUNC98_VAR)

    w1, w2 = var_d2(1), var_d2(2)
    if not np.isfinite(w1 + w2) or w1 <= 0.0:
        raise ValueError("Cannot estimate recording noise on a constant or nonfinite trace")
    ratio = w2 / w1

    def residual(r):
        return (1.0 + r) * (3.0 - r * r) / (3.0 - r) - ratio

    if residual(-0.1) >= 0.0:
        rho = -0.1
    elif residual(_RHO_MAX) <= 0.0:
        rho = _RHO_MAX
    else:
        rho = float(brentq(residual, -0.1, _RHO_MAX))

    raw_sd = float(np.sqrt(w1 / (2.0 * (1.0 - rho) * (3.0 - rho))))
    lags = np.arange(1, 10)
    block_sd_ar1 = float(raw_sd * np.sqrt((10.0 + 2.0 * np.sum((10.0 - lags) * rho ** lags)) / 100.0))
    block_sd_white = float(np.sqrt(w1 / 60.0))
    return raw_sd, rho, block_sd_ar1, block_sd_white


def estimate_recording_noise(raw_mv, n_chunks=10):
    """Unbiased calibration-only AR(1) recording noise estimator with chunk SEs."""
    raw = np.asarray(raw_mv, float)
    raw_sd, rho, block_sd_ar1, block_sd_white = _d2_stats(raw)
    use_ar1 = rho > _RHO_GATE
    block_sd = block_sd_ar1 if use_ar1 else block_sd_white

    chunks = np.array_split(raw, n_chunks)
    c_rho, c_log_sd = [], []
    for ch in chunks:
        if len(ch) < 64:
            continue
        _, cr, cbsd_ar1, cbsd_w = _d2_stats(ch)
        c_rho.append(cr)
        c_log_sd.append(np.log(cbsd_ar1 if use_ar1 else cbsd_w))
    if len(c_rho) >= 2:
        se_rho = float(np.std(c_rho, ddof=1) / np.sqrt(len(c_rho)))
        se_log_sd = float(np.std(c_log_sd, ddof=1) / np.sqrt(len(c_log_sd)))
    else:
        se_rho, se_log_sd = 0.01, 0.02

    return dict(
        raw_sd=raw_sd,
        rho=rho,
        block_sd=block_sd,
        block_sd_ar1=block_sd_ar1,
        block_sd_white=block_sd_white,
        se_rho=se_rho,
        se_log_sd=se_log_sd,
    )


def prepare(current, raw_mv, labels, template, correct=True):
    """Build a Recording using the unbiased second-difference estimator.
    No generating parameters, true events, or held-out data enter here.
    """
    noise = estimate_recording_noise(raw_mv)
    events = old.detect(raw_mv, labels, noise["raw_sd"]) if correct else np.unique(labels)
    flags = np.zeros(len(current), bool)
    flags[events] = True
    times = (events + 1) * 0.0001
    y = raw_mv.reshape(-1, 10).mean(1)
    keep = F.spike_mask_1khz(times, len(y), before=0.001, after=0.005)
    rec = base.Recording(current * 1e12, y, flags, keep, noise["block_sd"])
    rec.measurement_rho = noise["rho"]
    rec.se_log_sd = noise["se_log_sd"]
    rec.se_rho = noise["se_rho"]
    _, start, n_bins, _ = template
    counts = np.histogram(times, (start + np.arange(n_bins + 1) * 200) * 0.0001)[0]
    return rec, counts, noise


def _pooled_measurement(records, infer_rho=True):
    sd_hat = float(np.mean([r.recording_sd for r in records]))
    rho_hat = float(np.mean([getattr(r, "measurement_rho", 0.0) for r in records]))
    use_rho = rho_hat > _RHO_GATE
    extra_rho = bool(infer_rho and use_rho)
    k = max(1, len(records))
    # Pool independent sweep chunk SEs; enforce conservative floors for model/finite-sample robustness.
    se_lsd_raw = float(np.sqrt(np.sum([getattr(r, "se_log_sd", 0.02) ** 2 for r in records])) / k)
    se_rho_raw = float(np.sqrt(np.sum([getattr(r, "se_rho", 0.01) ** 2 for r in records])) / k)
    se_log_sd = max(0.08, 2.0 * se_lsd_raw)
    se_rho = max(0.025, 2.0 * se_rho_raw)
    r_lo = max(0.0, rho_hat - _RHO_HALFWIDTH)
    r_hi = min(_RHO_MAX, rho_hat + _RHO_HALFWIDTH)
    return dict(
        sd_hat=sd_hat,
        rho_hat=rho_hat if use_rho else 0.0,
        rho_raw=rho_hat,
        use_rho=use_rho,
        extra_rho=extra_rho,
        n_extra=2 if extra_rho else 1,
        se_log_sd=se_log_sd,
        se_rho=se_rho,
        r_lo=r_lo,
        r_hi=r_hi,
    )


def criterion(records, period=0, *, infer_rho=True, meas=None):
    """Joint log-likelihood + recording-nuisance prior over available calibration sweeps."""
    m = _pooled_measurement(records, infer_rho) if meas is None else meas
    sd_hat, rho_hat, extra_rho = m["sd_hat"], m["rho_hat"], m["extra_rho"]
    se_log_sd, se_rho = m["se_log_sd"], m["se_rho"]
    args = [r.args()[:-1] for r in records]
    peaks = [r.voltage_mv[r.usable].max() for r in records if not r.events.any()]

    def ll(point):
        if extra_rho:
            z = point[:-2]
            log_mult, rho = point[-2], point[-1]
            score = -0.5 * (log_mult / se_log_sd) ** 2 - 0.5 * ((rho - rho_hat) / se_rho) ** 2
        else:
            z = point[:-1]
            log_mult, rho = point[-1], rho_hat
            score = -0.5 * (log_mult / se_log_sd) ** 2
        scale = sd_hat * np.exp(log_mult)
        for peak in peaks:
            score += log_ndtr((z[2] + z[3] - peak) / np.hypot(0.25, scale))
        for a in args:
            score += base.loglik(z, *a, scale) if len(z) == 9 and not rho else ref.dual(z, period, rho, *a, scale)
        return score

    return ll


def bounds(dim, meas=None):
    extra_rho = bool(meas and meas["extra_rho"])
    n_extra = 2 if extra_rho else 1
    lo, hi = ref.bounds(dim - n_extra)
    if extra_rho:
        return np.r_[lo, -_LOG_SD_BOUND, meas["r_lo"]], np.r_[hi, _LOG_SD_BOUND, meas["r_hi"]]
    return np.r_[lo, -_LOG_SD_BOUND], np.r_[hi, _LOG_SD_BOUND]


def scales(dim, meas=None):
    extra_rho = bool(meas and meas["extra_rho"])
    if extra_rho:
        return np.r_[ref.scales(dim - 2), 0.01, 0.01]
    return np.r_[ref.scales(dim - 1), 0.01]


def admissible(z, meas=None):
    extra_rho = bool(meas and meas["extra_rho"])
    n_extra = 2 if extra_rho else 1
    ok = ref.admissible(z[:, :-n_extra]) & (np.abs(z[:, -n_extra]) <= _LOG_SD_BOUND)
    if extra_rho:
        ok &= (z[:, -1] >= meas["r_lo"]) & (z[:, -1] <= meas["r_hi"])
    return ok


def laplace(ll, start, anchor=None, *, pin_idx=4, pin_sd=0.10, meas=None):
    """Local mode and curvature with bound-aware slope correction and ridge anchoring."""
    dim = len(start)
    step = scales(dim, meas)
    lo, hi = bounds(dim, meas)
    n_extra = meas["n_extra"] if meas else 1
    center = np.array(start, float)
    if anchor is not None:
        if pin_idx == 4:
            center[4] = np.log10(anchor)
            center[5] = np.clip(start[5] * 10 ** start[4] / anchor, 0.0, 300.0)
        elif pin_idx == 8 and (dim - n_extra) == 11:
            # Follow approximate constant filtered fast-variance ridge: sigma^2 * f * tau_fast ~ const.
            old_tf = 10 ** start[8]
            center[8] = np.log10(anchor)
            f_old, s_old = start[10], start[6]
            v_slow = (1.0 - f_old) * s_old * s_old
            v_fast = f_old * s_old * s_old * (old_tf / anchor)
            total = max(v_slow + v_fast, 1e-9)
            center[6] = np.clip(np.sqrt(total), lo[6] + 1e-3, hi[6] - 1e-3)
            center[10] = np.clip(v_fast / total, lo[10] + 1e-3, hi[10] - 1e-3)
        else:
            center[pin_idx] = np.log10(anchor)

    def loss(x):
        return -ll(center + step * x)

    limits = list(zip((lo - center) / step, (hi - center) / step))
    if anchor is not None:
        limits[pin_idx] = (0.0, 0.0)
    opt = minimize(loss, np.zeros(dim), method="L-BFGS-B", bounds=limits,
                   options={"eps": 2e-5, "ftol": 1e-12, "maxiter": 300, "maxls": 40})
    if not opt.success:
        retry = minimize(loss, opt.x, method="L-BFGS-B", bounds=limits,
                         options={"eps": 5e-6, "ftol": 1e-10, "maxiter": 300, "maxls": 50})
        if retry.fun <= opt.fun + 1e-7:
            opt = retry
    x = opt.x
    delta = np.eye(dim) * 0.02
    hess = np.empty((dim, dim))
    for i in range(dim):
        for j in range(i + 1):
            a, b = delta[i], delta[j]
            hess[i, j] = hess[j, i] = (
                loss(x + a + b) - loss(x + a - b) - loss(x - a + b) + loss(x - a - b)
            ) / (4.0 * 0.02 ** 2)

    push = np.zeros(dim)
    for i, (left, right) in enumerate(limits):
        if right == left:
            continue
        sign = 1 if x[i] - left < 1e-6 else (-1 if right - x[i] < 1e-6 else 0)
        if sign:
            delta_i = delta[i] * 0.005
            g = (loss(x + delta_i) - loss(x - delta_i)) / 0.0002
            if g * sign > 0:
                hess[i, i] += g * g
                push[i] = g

    if anchor is not None:
        keep = np.arange(dim) != pin_idx
        sub = hess[keep][:, keep]
        eig, basis = np.linalg.eigh(sub)
        conditional = (basis / np.maximum(eig, 0.003)) @ basis.T
        slope = np.ones(dim)
        slope[keep] = -conditional @ hess[keep, pin_idx]
        cov = np.outer(slope, slope) * (pin_sd / step[pin_idx]) ** 2
        cov[np.ix_(keep, keep)] += conditional
    else:
        vals, vec = np.linalg.eigh(hess)
        cov = (vec / np.maximum(vals, 0.003)) @ vec.T
    return center + step * x, cov * np.outer(step, step), bool(opt.success), step * (cov @ push)


def location_cov(z, logw, meas=None):
    w = np.exp(logw - logsumexp(logw))
    # Limit pilot influence only; final importance weights are never clipped.
    w = np.minimum(w, 0.025)
    w /= w.sum()
    mu = w @ z
    dx = z - mu
    return mu, (dx.T * w) @ dx + np.diag(0.001 * scales(z.shape[1], meas) ** 2)


def _trunc1d_mass(prior, lo, hi):
    if isinstance(prior, F.WeakPrior):
        return float(hi - lo)
    loc, sc, df = float(prior.loc[3]), float(prior.scale[3]), float(prior.df)
    u_lo, u_hi = (lo - loc) / sc, (hi - loc) / sc
    if u_lo > 0.0:
        return float(stats.t.sf(u_lo, df) - stats.t.sf(u_hi, df))
    return float(stats.t.cdf(u_hi, df) - stats.t.cdf(u_lo, df))


def _sample_gap_1d(prior, lo, hi, n, rng):
    if isinstance(prior, F.WeakPrior):
        return rng.uniform(lo, hi, size=n)
    loc, sc, df = float(prior.loc[3]), float(prior.scale[3]), float(prior.df)
    u_lo, u_hi = (lo - loc) / sc, (hi - loc) / sc
    if u_lo > 0.0:
        p_hi = float(stats.t.sf(u_lo, df))
        p_lo = float(stats.t.sf(u_hi, df))
        u = rng.uniform(p_lo, p_hi, size=n)
        vals = loc + sc * stats.t.isf(u, df)
    else:
        p_lo = float(stats.t.cdf(u_lo, df))
        p_hi = float(stats.t.cdf(u_hi, df))
        u = rng.uniform(p_lo, p_hi, size=n)
        vals = loc + sc * stats.t.ppf(u, df)
    return np.clip(vals, lo, hi)


def _logpdf_gap_1d(prior, x, lo, hi):
    inside = (x >= lo) & (x <= hi)
    if isinstance(prior, F.WeakPrior):
        return np.where(inside, -np.log(hi - lo), -np.inf)
    loc, sc, df = float(prior.loc[3]), float(prior.scale[3]), float(prior.df)
    mass = _trunc1d_mass(prior, lo, hi)
    lp = stats.t.logpdf((x - loc) / sc, df) - np.log(sc) - np.log(mass)
    return np.where(inside, lp, -np.inf)


def sample(components, n, rng, silent_priors, meas=None, gap_floor=None):
    """Draw from a mixture of df=6 multivariate-t proposals (with exact silent-prior
    branch on unidentifiable gap/adaptation/reset coordinates when silent).
    When gap_floor is set above lo[3], silent gap draws mix 90% right-truncated
    [gap_floor, hi[3]] with 10% full-support [lo[3], hi[3]] for high ESS under censoring.
    """
    dim = len(components[0][1])
    idx = [0, 1, 2, 6, *range(8, dim)] if silent_priors else list(range(dim))
    probs = np.array([p for p, _, _ in components], float)
    probs /= probs.sum()
    labels = rng.choice(len(probs), n, p=probs)
    z = np.empty((n, dim))
    dist = []
    for i, (_, m, c) in enumerate(components):
        t = stats.multivariate_t(m[idx], old.regularize(c[np.ix_(idx, idx)]), df=6)
        dist.append(t)
        rows = np.flatnonzero(labels == i)
        if len(rows):
            z[np.ix_(rows, idx)] = t.rvs(size=len(rows), random_state=rng)
    g_lo, g_hi = float(F.SPACE.lo[3]), float(F.SPACE.hi[3])
    use_floor = bool(silent_priors and gap_floor is not None and gap_floor > g_lo + 0.5)
    c_floor = float(np.clip(gap_floor, g_lo, g_hi - 2.0)) if use_floor else g_lo
    if silent_priors:
        p_labels = rng.integers(len(silent_priors), size=n)
        for i, prior in enumerate(silent_priors):
            rows = np.flatnonzero(p_labels == i)
            if not len(rows):
                continue
            draws = base.prior_sample(prior, len(rows), rng)
            if use_floor:
                in_hi = rng.random(len(rows)) < 0.90
                g_vals = np.empty(len(rows))
                n_hi = int(in_hi.sum())
                if n_hi:
                    g_vals[in_hi] = _sample_gap_1d(prior, c_floor, g_hi, n_hi, rng)
                if n_hi < len(rows):
                    g_vals[~in_hi] = _sample_gap_1d(prior, g_lo, g_hi, len(rows) - n_hi, rng)
                draws[:, 3] = g_vals
                draws[:, 7] = rng.uniform(-10.0, np.minimum(10.0, g_vals))
            z[np.ix_(rows, [3, 4, 5, 7])] = draws[:, [3, 4, 5, 7]]
    z = z[admissible(z, meas)]
    if len(z) < 2:
        raise ValueError("Insufficient support for proposal")
    q = logsumexp([np.log(p) + t.logpdf(z[:, idx]) for p, t in zip(probs, dist)], axis=0)
    if not silent_priors:
        return z, q
    # Normalized marginal densities of (gap, tau_a, A) plus conditional uniform reset.
    factors = []
    sl_a = slice(4, 6)
    lo_a, hi_a = F.SPACE.lo[sl_a], F.SPACE.hi[sl_a]
    for prior in silent_priors:
        if use_floor:
            lp_gap = np.logaddexp(
                np.log(0.90) + _logpdf_gap_1d(prior, z[:, 3], c_floor, g_hi),
                np.log(0.10) + _logpdf_gap_1d(prior, z[:, 3], g_lo, g_hi),
            )
        else:
            lp_gap = _logpdf_gap_1d(prior, z[:, 3], g_lo, g_hi)
        if isinstance(prior, F.WeakPrior):
            lp_adapt = np.full(len(z), -np.log(hi_a - lo_a).sum())
        else:
            loc, scale = prior.loc[sl_a], prior.scale[sl_a]
            lo_z, hi_z = (lo_a - loc) / scale, (hi_a - loc) / scale
            mass = np.where(
                lo_z > 0.0,
                stats.t.sf(lo_z, prior.df) - stats.t.sf(hi_z, prior.df),
                stats.t.cdf(hi_z, prior.df) - stats.t.cdf(lo_z, prior.df),
            )
            lp_adapt = (
                stats.t.logpdf((z[:, sl_a] - loc) / scale, prior.df).sum(1)
                - np.log(scale).sum()
                - np.log(mass).sum()
            )
        factors.append(lp_gap + lp_adapt)
    return z, q + logsumexp(factors, axis=0) - np.log(len(factors)) - np.log(10.0 + np.minimum(10.0, z[:, 3]))


def estimate(records, priors, seed, n=16384, *, infer_rho=True):
    """Fit all arms jointly with shared proposal draws and exact importance weights."""
    meas = _pooled_measurement(records, infer_rho)
    n_extra = meas["n_extra"]
    tail0 = np.array([0.0, meas["rho_hat"]]) if meas["extra_rho"] else np.array([0.0])
    silent = list(priors.values()) if not any(r.events.any() for r in records) else []

    ll = criterion(records, 0, infer_rho=infer_rho, meas=meas)
    single = laplace(ll, np.r_[base.CENTER, np.log10(5.0), tail0], meas=meas)
    initial = single[0][:8]
    # Start mixture and switching at neutral log_sd=0 rather than single's possibly inflated log_sd.
    mix = laplace(ll, np.r_[initial, np.log10([1.3, 20.0]), 0.5, tail0], meas=meas)
    start_sw = np.r_[initial, np.log10([2.0, 16.0]), tail0]
    period = max((400, 500, 600), key=lambda p: criterion(records, p, infer_rho=infer_rho, meas=meas)(start_sw))
    alternating = criterion(records, period, infer_rho=infer_rho, meas=meas)
    switch = laplace(alternating, start_sw, meas=meas)

    scores = dict(single=float(ll(single[0])), mixture=float(ll(mix[0])), switching=float(alternating(switch[0])))
    family = max(scores, key=scores.get)
    if scores[family] - scores["single"] < 8.0:
        family = "single"
    mode, cov, success, shift = dict(single=single, mixture=mix, switching=switch)[family]
    if family == "switching":
        ll = alternating
    else:
        period = 0

    pilot_rng, final_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    anchors = [] if silent else [laplace(ll, mode, a, pin_idx=4, pin_sd=0.10, meas=meas) for a in np.geomspace(11.0, 450.0, 8)]
    fast_anchors = (
        [laplace(ll, mode, tf, pin_idx=8, pin_sd=0.10, meas=meas) for tf in _FAST_ANCHORS_MS]
        if family == "mixture" else []
    )
    wide = []
    if anchors and fast_anchors:
        wide = [(0.70 / len(anchors), m + sh, c) for m, c, _, sh in anchors]
        wide += [(0.30 / len(fast_anchors), m + sh, c) for m, c, _, sh in fast_anchors]
    elif anchors:
        wide = [(1.0 / len(anchors), m + sh, c) for m, c, _, sh in anchors]
    elif fast_anchors:
        wide = [(1.0 / len(fast_anchors), m + sh, c) for m, c, _, sh in fast_anchors]

    components = [(1.0, mode + shift, cov), (0.25, mode, cov * 4.0)] + wide
    diagnostics = dict(
        family=family,
        period=period,
        profile=scores,
        silent=bool(silent),
        mode=mode.tolist(),
        optimizer_success=success,
        pilot=[],
        final_n=n,
        anchors_successful=sum(int(a[2]) for a in anchors),
        fast_anchors_successful=sum(int(a[2]) for a in fast_anchors),
        measurement_model=dict(
            sd_hat=meas["sd_hat"],
            rho_hat=meas["rho_hat"],
            extra_rho=meas["extra_rho"],
            se_log_sd=meas["se_log_sd"],
            se_rho=meas["se_rho"],
        ),
    )

    gap_floor = (
        float(max(r.voltage_mv[r.usable].max() for r in records) - mode[2] - 2.0)
        if silent else None
    )
    for size in (1024, 2048):
        z, logq = sample(components, size, pilot_rng, silent, meas, gap_floor=gap_floor)
        logratio = np.array([ll(row) for row in z]) - logq
        components = [(0.15, mode + shift, cov), (0.05, mode, cov * 4.0)] + [(0.30 * p, m, c) for p, m, c in wide]
        phase = {}
        for name, prior in priors.items():
            lw = base.prior_logpdf(z[:, :-n_extra], prior) + logratio
            phase[name] = F.ess(lw)
            mu, c = location_cov(z, lw, meas)
            components.append((0.50 / len(priors), mu, c * 1.15))
        diagnostics["pilot"].append(phase)

    z, logq = sample(components, n, final_rng, silent, meas, gap_floor=gap_floor)
    logratio = np.array([ll(row) for row in z]) - logq
    diagnostics["in_support"] = len(z)
    results = {}
    diagnostics["block_sd"] = {}
    diagnostics["rho"] = {}
    for name, prior in priors.items():
        lw = base.prior_logpdf(z[:, :-n_extra], prior) + logratio
        if not np.isfinite(lw).all():
            raise ValueError("Nonfinite weights")
        eff = F.ess(lw)
        res = F.PMCResult(z, lw, eff, 1, eff >= 200.0)
        if res.converged:
            sd_vals = meas["sd_hat"] * np.exp(z[:, -n_extra])
            order = sd_vals.argsort()
            diagnostics["block_sd"][name] = [
                float(res.weights @ sd_vals),
                *np.interp([0.05, 0.95], np.cumsum(res.weights[order]), sd_vals[order]).tolist(),
            ]
            if meas["extra_rho"]:
                rho_vals = z[:, -1]
                r_order = rho_vals.argsort()
                diagnostics["rho"][name] = [
                    float(res.weights @ rho_vals),
                    *np.interp([0.05, 0.95], np.cumsum(res.weights[r_order]), rho_vals[r_order]).tolist(),
                ]
        res.particles = res.particles[:, :-n_extra]
        results[name] = res
    return results, diagnostics
