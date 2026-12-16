"""E0b v1.2: staged importance sampling in independent prior-normal coordinates."""
import numpy as np
from scipy.special import logsumexp, ndtr, stdtr, stdtrit

from src import e0b_fit as F


def from_normal(x, prior):
    """Push a standard normal through the componentwise truncated prior quantile."""
    u = ndtr(x)
    lo, hi = prior.space.lo, prior.space.hi
    if isinstance(prior, F.WeakPrior):
        return lo + (hi - lo) * u
    if not isinstance(prior, F.StudentTPrior):
        raise TypeError("Expected W or a truncated Student-t prior")
    # Reflect intervals in the upper tail to keep probabilities away from one.
    sign = np.where(prior.loc < lo, -1., 1.)
    a, b = sign * (lo - prior.loc) / prior.scale, sign * (hi - prior.loc) / prior.scale
    left = stdtr(prior.df, np.minimum(a, b))
    right = stdtr(prior.df, np.maximum(a, b))
    p = np.where(sign > 0, u, ndtr(-x))
    q = (1 - p) * left + p * right
    return np.clip(prior.loc + sign * prior.scale * stdtrit(prior.df, q), lo, hi)


def advance(log_weights, ll, beta, fraction):
    """Conditional ESS / N = E_w[g]^2 / E_w[g^2], g = exp(delta * ll)."""
    w = log_weights - logsumexp(log_weights)
    centered = ll - ll.max()

    def enough(b):
        g = (b - beta) * centered
        return 2 * logsumexp(w + g) - logsumexp(w + 2 * g) >= np.log(fraction)

    if enough(1.):
        return 1.
    left, right = beta, 1.
    for _ in range(40):
        mid = (left + right) / 2
        if enough(mid):
            left = mid
        else:
            right = mid
    return left


def proposal(x, w, dim, settings, rng):
    # Fit only informed coordinates. The remaining prior factors cancel exactly.
    active = x[:, :dim]
    mean = w @ active
    sd = np.sqrt(np.maximum(w @ ((active - mean) ** 2), 1e-12))
    fit = F.fit_mixture((active - mean) / sd, w, settings.mixture_components, rng,
                        weighted_jitter=True)
    return F.Mixture(fit.weights, mean + fit.means * sd, fit.covs * np.outer(sd, sd))


def spike_proposal(recent, beta, passive, settings, rng):
    """Protect exploration of spike coordinates while the joint fit adapts."""
    x = np.vstack([a for a, _, _ in recent])
    lw = np.concatenate([base + beta * ll for _, base, ll in recent])
    w = np.exp(lw - logsumexp(lw))
    w = np.minimum(w, 1 / np.sqrt(len(w)))  # adaptation only
    joint = proposal(x, w / w.sum(), x.shape[1], settings, rng)
    # Extend the passive mixture with four independent standard normals.
    k, d = passive.means.shape
    means = np.zeros((k, x.shape[1]))
    means[:, :d] = passive.means
    covs = np.tile(np.eye(x.shape[1]), (k, 1, 1))
    covs[:, :d, :d] = passive.covs
    return F.Mixture(np.r_[joint.weights * (5 / 6), passive.weights / 6],
                     np.vstack((joint.means, means)), np.concatenate((joint.covs * 1.15, covs)))


def draw(mix, settings, rng, dim):
    x = rng.standard_normal((settings.n_particles, dim))
    if mix is None:
        return x, np.zeros(len(x))
    d = mix.means.shape[1]
    y = x[:, :d]
    use = rng.random(len(x)) >= settings.defensive
    y[use] = mix.sample(use.sum(), rng)
    lp = -0.5 * (d * np.log(2 * np.pi) + np.sum(y * y, axis=1))
    logq = np.logaddexp(np.log(settings.defensive) + lp,
                        np.log1p(-settings.defensive) + mix.logpdf(y))
    return x, lp - logq


def staged(prior, evaluate, settings, seed, report=None):
    """evaluate(z, round_index, spikes) returns voltage and spike log likelihood arrays.

    The voltage-only stage may also be used by controls by passing spikes_enabled=False
    via the dedicated fit_stages function.
    """
    return fit_stages(prior, evaluate, settings, seed, report, spikes_enabled=True)


def fit_stages(prior, evaluate, settings, seed, report=None, *, spikes_enabled=False):
    rng = np.random.default_rng(seed)
    hist, batches, logs = [], [], []
    recent, passive = [], None
    beta, mix, spikes = 0., None, False
    for r in range(settings.max_tempered_rounds):
        x, ratio = draw(mix, settings, rng, prior.space.dim)
        z = from_normal(x, prior)
        voltage, spike = evaluate(z, r, spikes)
        base, ll = (ratio + voltage, spike) if spikes else (ratio, voltage)
        if not np.isfinite(ll).all() or not np.isfinite(base).all():
            raise ValueError("Non-finite log likelihood or proposal weight")
        current = base + beta * ll
        beta = advance(current, ll, beta, settings.temper_ess_fraction)
        logw = base + beta * ll
        weight = np.exp(logw - logsumexp(logw))
        effective = F.ess(logw)
        final = spikes or not spikes_enabled
        if final and beta == 1.:
            batches.append(z)
            logs.append(logw)
        combined = F.ess(np.concatenate(logs)) if logs else effective
        row = dict(round=r + 1, stage="spike" if spikes else "voltage", beta=beta,
                   initial_ess=F.ess(current), tempered_ess=effective, combined_ess=combined,
                   voltage_range=float(np.ptp(voltage)), spike_range=float(np.ptp(spike)) if spikes else None)
        hist.append(row)
        if report:
            report(row)
        if logs and combined >= settings.ess_min:
            return F.PMCResult(np.vstack(batches), np.concatenate(logs), combined, r + 1, True, hist)
        if r + 1 == settings.max_tempered_rounds:
            break
        if spikes:
            recent = (recent + [(x, base, ll)])[-4:]
            mix = spike_proposal(recent, beta, passive, settings, rng)
        else:
            mix = proposal(x, weight, 3, settings, rng)
        if not final and beta == 1. and effective >= settings.ess_min:
            passive = mix
            spikes, beta = True, 0.
    return F.PMCResult(np.vstack(batches) if logs else z, np.concatenate(logs) if logs else logw,
                       combined, r + 1, False, hist)


def count_kernel(current, normal, initial_noise, rho, scale, v, dt, rest, resistance,
                 threshold, reset, refractory, increment, decay, adapt, lead, width, out):
    """Count without materializing voltages, adaptation or current traces."""
    a, until, eta = 0., -np.inf, initial_noise
    for k in range(current.size):
        if k:
            eta = scale * normal[k] + rho * eta
        prev = a
        a *= adapt
        if k * dt < until:
            v = reset
            continue
        eq = rest + resistance * ((current[k] + eta) - prev)
        v = eq + (v - eq) * decay
        if v >= threshold:
            v = reset
            a += increment
            until = (k + 1) * dt + refractory
            offset = k + 1 - lead
            if offset >= 0:
                out[min(offset // width, out.size - 1)] += 1


def simulate_counts(z, sweep, reps, seed):
    global _kernel
    if _kernel is None:
        from numba import njit
        _kernel = njit(cache=True, nogil=True)(count_kernel)
    p, sigma = F.to_model_parameters(z)
    lead, dt = sweep.lead_steps, sweep.dt
    stop = sweep.scored_start_step + sweep.n_bins * sweep.bin_steps
    start = sweep.scored_start_step - lead
    if start < 0 or stop > sweep.current_a.size:
        raise ValueError("Incomplete simulation window")
    cur = sweep.current_a[start:stop]
    v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
    rho = np.exp(-dt / F.TAU_N_S)
    scale = sigma * np.sqrt(1 - rho * rho)
    rng = np.random.default_rng(seed)
    normal = np.empty(cur.size)
    counts = np.zeros((reps, sweep.n_bins), dtype=np.int64)
    for row in counts:
        rng.standard_normal(out=normal)
        _kernel(cur, normal, sigma * rng.standard_normal(), rho, scale, v0, dt, p.rest_v,
                p.resistance_ohm, p.threshold_v, p.reset_v, p.refractory_s,
                p.adaptation_increment_a, np.exp(-dt / p.tau_m_s), np.exp(-dt / p.tau_a_s),
                lead, sweep.bin_steps, row)
    return counts


_kernel = None


def _blocks(job):
    key, z, st, seed, spikes = job
    v, ll = 0., 0.
    for k, sw in enumerate(F._WORKER_SWEEPS[key]):
        v += F.voltage_loglik(z, sw)
        if spikes:
            counts = simulate_counts(z, sw, st.m_sims, seed + 7919 * k)
            ll += F.spike_loglik(counts, sw.counts, sw.segment, st.kappa, st.rate_floor, st.smooth_sd_bins)
    return v, ll


def parallel_blocks(pool, key, settings, seed_parts):
    def evaluate(z, r, spikes):
        jobs = [(key, row, settings, F.seed_for(*seed_parts, r, i), spikes)
                for i, row in enumerate(z)]
        return np.asarray(list(pool.map(_blocks, jobs, chunksize=max(1, len(jobs) // 120)))).T
    return evaluate
