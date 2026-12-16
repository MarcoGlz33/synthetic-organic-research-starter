"""E0b fitting, as specified in experiments/E0_cell_prior_transfer/e0b_fitting_spec.md v1.1.

Pieces, by section of the specification:
  section 1  PARAMS, ParameterSpace: 7 free parameters with supports and inference
             coordinates (log or linear); fixed reset = E_L, refractory 2 ms, tau_n 5 ms.
  section 3  spike block (Poisson synthetic likelihood, M sims, kappa smoothing)
             and voltage block (passive model, spike mask, profiled AR(1) Gaussian).
  section 4  population Monte Carlo with a weighted Gaussian-mixture proposal,
             10% defensive prior mixing, ESS rule, resampled 200-member predictions.
  section 5  priors: WeakPrior (uniform in inference coordinates) and StudentTPrior
             (hierarchical source prior, mismatched and widened variants), learned
             with learn_source_prior (EM over weighted particles, half-normal shrinkage).

Data enter as FitSweep objects, built from NWB files (fit_sweep_from_nwb, which
honours the cohort latch of src/e0b) or synthetically (scripts/e0b_synthetic_check.py).
"""
import os

# One maths-library thread per process. Each worker runs one simulation at a time, and
# OpenBLAS otherwise reserves buffers for every core in every process: about 1.6 GB of
# committed memory per process, about 40 GB for a 24-worker pool (2026-12-15 incident).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.special import gammaln, logsumexp

from src.dynamics import AdaptiveLIFParameters
from src.stochastic import CurrentNoise, simulate_stochastic_lif

__all__ = ["PARAMS", "ParameterSpace", "SPACE", "FitSweep", "Settings", "WeakPrior", "StudentTPrior",
           "learn_source_prior", "mismatched", "widened", "spike_loglik", "voltage_loglik", "log_likelihood",
           "pmc", "PMCResult", "predict", "seed_for", "to_model_parameters"]

# ---------------------------------------------------------------- section 1


@dataclass(frozen=True)
class Param:
    name: str
    low: float
    high: float
    log: bool
    unit: str


PARAMS = (
    Param("tau_m_ms", 3.0, 80.0, True, "ms"),
    Param("r_mohm", 20.0, 1000.0, True, "MOhm"),
    Param("e_l_mv", -90.0, -45.0, False, "mV"),
    Param("gap_mv", 5.0, 45.0, False, "mV"),
    Param("tau_a_ms", 10.0, 500.0, True, "ms"),
    Param("a_pa", 0.0, 300.0, False, "pA"),
    Param("sigma_pa", 0.0, 200.0, False, "pA"),
)
REFRACTORY_S = 0.002
TAU_N_S = 0.005


class ParameterSpace:
    """Map between natural units and inference coordinates z (log10 or linear)."""

    def __init__(self, params=PARAMS):
        self.params = tuple(params)
        self.names = [p.name for p in self.params]
        self.is_log = np.array([p.log for p in self.params])
        nat_lo = np.array([p.low for p in self.params])
        nat_hi = np.array([p.high for p in self.params])
        self.lo = np.array([np.log10(v) if lg else v for v, lg in zip(nat_lo, self.is_log)])
        self.hi = np.array([np.log10(v) if lg else v for v, lg in zip(nat_hi, self.is_log)])

    @property
    def dim(self):
        return len(self.params)

    def to_z(self, natural):
        x = np.array(natural, float)
        x[..., self.is_log] = np.log10(np.maximum(x[..., self.is_log], 1e-300))
        return x

    def to_natural(self, z):
        z = np.asarray(z, float)
        return np.where(self.is_log, 10.0 ** z, z)

    def inside(self, z):
        z = np.atleast_2d(z)
        return np.all((z >= self.lo) & (z <= self.hi), axis=1)

    def as_dict(self, z):
        return {n: float(v) for n, v in zip(self.names, self.to_natural(z))}


SPACE = ParameterSpace()


def to_model_parameters(z, space: ParameterSpace = SPACE, reset_offset_mv: float = 0.0) -> (AdaptiveLIFParameters, float):
    """Simulator parameters and OU sigma (A) for a point z."""
    d = space.as_dict(z)
    el = d["e_l_mv"] / 1e3
    p = AdaptiveLIFParameters(tau_m_s=d["tau_m_ms"] / 1e3, resistance_ohm=d["r_mohm"] * 1e6, rest_v=el,
                              threshold_v=el + d["gap_mv"] / 1e3, reset_v=el + reset_offset_mv / 1e3,
                              refractory_s=REFRACTORY_S, tau_a_s=d["tau_a_ms"] / 1e3,
                              adaptation_increment_a=d["a_pa"] * 1e-12)
    return p, d["sigma_pa"] * 1e-12


# ---------------------------------------------------------------- data


@dataclass
class FitSweep:
    """One sweep as the fitting code sees it.

    current_a: stimulus + bias at model_rate_hz from sweep start to the end of the scored interval.
    scored_start_step: index of the scored interval's start in current_a.
    bin_steps: model steps per 20 ms bin; n_bins bins from scored_start_step.
    segment: stimulus segment label per bin.
    counts: observed spike counts per bin (None for a sweep whose outcome is withheld).
    v_obs_1khz, v_mask_1khz: recorded voltage 0 to 10.02 s at 1 kHz and its usable-sample mask
      (None if the voltage block is not used for this sweep).
    """
    sweep_number: int
    current_a: np.ndarray
    model_rate_hz: float
    scored_start_step: int
    bin_steps: int
    n_bins: int
    segment: np.ndarray
    counts: Optional[np.ndarray] = None
    v_obs_1khz: Optional[np.ndarray] = None
    v_mask_1khz: Optional[np.ndarray] = None
    start_time_s: float = 0.0

    @property
    def dt(self):
        return 1.0 / self.model_rate_hz

    @property
    def lead_steps(self):
        return int(round(1.0 * self.model_rate_hz))

    def masked_fraction(self):
        return None if self.v_mask_1khz is None else float(1 - self.v_mask_1khz.mean())


VOLTAGE_WINDOW_S = 10.02
MASK_BEFORE_S, MASK_AFTER_S = 0.002, 0.100


def spike_mask_1khz(spike_times_s, n_samples, before=MASK_BEFORE_S, after=MASK_AFTER_S):
    """True where a 1 kHz sample is usable (not within -2..+100 ms of a spike)."""
    keep = np.ones(n_samples, bool)
    for t in np.asarray(spike_times_s, float):
        a = max(0, int(np.floor((t - before) * 1000)))
        b = min(n_samples, int(np.ceil((t + after) * 1000)) + 1)
        keep[a:b] = False
    return keep


def fit_sweep_from_nwb(path, specimen_id, sweep_number, with_outcome=True, model_rate_hz=10_000.0,
                       allow_cohort_responses=False) -> FitSweep:
    """Build a FitSweep from an NWB-1 file. Outcome and voltage only if with_outcome."""
    import h5py
    from src.e0b import CohortAccessError, _cohort_specimens
    from src.nwb1 import read_stimulus, read_sweep
    from src.spikes import detect_spikes
    from src.stimulus import noise_layout

    if with_outcome and not allow_cohort_responses and int(specimen_id) in _cohort_specimens():
        raise CohortAccessError(f"specimen {specimen_id} is an E0 cohort cell; responses are latched")
    if with_outcome:
        s = read_sweep(path, sweep_number, specimen_id)
        stim, bias, fs, voltage = s.current_a, s.bias_current_a, s.sampling_rate_hz, s.voltage_v
    else:
        stim, bias, fs, _ = read_stimulus(path, sweep_number, specimen_id)
        voltage = None
    with h5py.File(path, "r") as f:
        start_time = float(f[f"acquisition/timeseries/Sweep_{sweep_number}/starting_time"][()])
    layout = noise_layout(stim, fs)
    factor = int(round(fs / model_rate_hz))
    total = (stim + bias)[: layout.scored_stop]
    total = total[: total.size // factor * factor].reshape(-1, factor).mean(1)
    edges, segment = layout.bins(0.020)
    bin_steps = int(round(0.020 * model_rate_hz))
    counts = v1k = mask = None
    if with_outcome:
        sp = detect_spikes(voltage, fs)
        counts = np.histogram(sp.threshold_index, bins=edges)[0]
        n1k = int(round(VOLTAGE_WINDOW_S * 1000))
        per = int(round(fs / 1000))
        v1k = voltage[: n1k * per].reshape(n1k, per).mean(1)  # boxcar anti-alias, then 1 kHz
        mask = spike_mask_1khz(sp.times_s, n1k)
    return FitSweep(sweep_number, total, model_rate_hz, int(round(layout.scored_start / factor)), bin_steps,
                    len(edges) - 1, segment, counts, v1k, mask, start_time)


# ---------------------------------------------------------------- section 3


@dataclass(frozen=True)
class Settings:
    """Numerical settings of e0b_fitting_spec.md v1.1 (sections 3 and 4).

    v1.1 changed: m_sims 8 -> 32 and smooth_sd_bins 0 -> 2 (A1), tempered on (A2),
    n_particles 2000 -> 1000 (A3), arm left out of seeds (A5)."""
    n_particles: int = 1000
    rounds: int = 4
    extra_rounds: int = 4
    ess_min: float = 200.0
    m_sims: int = 32
    smooth_sd_bins: float = 2.0  # Gaussian kernel SD in 20 ms bins (40 ms), before kappa shrinkage
    kappa: float = 1.0
    rate_floor: float = 1e-4
    mixture_components: int = 5
    defensive: float = 0.10
    ensemble: int = 200
    use_voltage: bool = True
    share_noise_across_arms: bool = True  # see seed_for
    # Adaptive tempering (v1.1, A2): each round's mixture is fitted to weights of
    # prior * L^beta / q, with beta raised as far as keeps the tempered ESS at
    # temper_ess_fraction * N; the posterior is the first round with beta = 1 and ESS >= ess_min.
    # tempered=False reproduces the v1.0 sampler (kept for the record and tests).
    tempered: bool = True
    temper_ess_fraction: float = 0.5
    max_tempered_rounds: int = 40


def seed_for(*parts, arm=None, share_noise_across_arms=True) -> int:
    """Deterministic 32-bit seed. With share_noise_across_arms, the arm is left out, so
    every arm sees the same noise realisations draw for draw (spec section 4)."""
    key = parts if (share_noise_across_arms or arm is None) else parts + (arm,)
    return zlib.crc32(repr(key).encode())


def simulate_counts(z, sweep: FitSweep, reps: int, seed: int, space=SPACE, reset_offset_mv=0.0) -> np.ndarray:
    """(reps, n_bins) spike counts over the scored interval, starting 1 s before it."""
    p, sigma = to_model_parameters(z, space, reset_offset_mv)
    a = sweep.scored_start_step - sweep.lead_steps
    b = sweep.scored_start_step + sweep.n_bins * sweep.bin_steps
    cur = sweep.current_a[a:b]
    v0 = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, sweep.n_bins), dtype=np.int64)
    edges_s = (sweep.lead_steps + np.arange(sweep.n_bins + 1) * sweep.bin_steps) * sweep.dt
    for r in range(reps):
        res = simulate_stochastic_lif(cur, sweep.dt, p, CurrentNoise(sigma, TAU_N_S), rng, initial_v=v0)
        out[r] = np.histogram(res.spike_times_s, bins=edges_s)[0]
    return out


def smoothed_rate(sim_counts, segment, kappa=1.0, floor=1e-4, smooth_sd_bins=0.0):
    """lambda_b = (sum_m c~_mb + kappa * rbar_s(b)) / (M + kappa), floored (spec section 3).

    c~ are the simulated counts, first smoothed along time with a Gaussian kernel of
    smooth_sd_bins bins (v1.1 A1; 0 = v1.0, no smoothing). Smoothing preserves each
    simulation's total count away from the ends (mode "nearest")."""
    sim = np.asarray(sim_counts, float)
    if smooth_sd_bins > 0:
        sim = gaussian_filter1d(sim, smooth_sd_bins, axis=1, mode="nearest")
    m = sim.shape[0]
    per_bin = sim.mean(0)
    seg = np.asarray(segment)
    rbar = np.zeros_like(per_bin)
    for s in np.unique(seg):
        rbar[seg == s] = per_bin[seg == s].mean()
    lam = (sim.sum(0) + kappa * rbar) / (m + kappa)
    return np.maximum(lam, floor)


def spike_loglik(sim_counts, observed, segment, kappa=1.0, floor=1e-4, smooth_sd_bins=0.0) -> float:
    lam = smoothed_rate(sim_counts, segment, kappa, floor, smooth_sd_bins)
    y = np.asarray(observed, float)
    return float(np.sum(y * np.log(lam) - lam - gammaln(y + 1)))


def passive_voltage(z, sweep: FitSweep, space=SPACE) -> np.ndarray:
    """Spiking switched off: the LIF membrane equation without threshold, adaptation or noise,
    integrated exactly as src.dynamics does (exponential Euler), sampled at 1 kHz as block means."""
    p, _ = to_model_parameters(z, space)
    n = int(round(VOLTAGE_WINDOW_S * sweep.model_rate_hz))
    i = sweep.current_a[:n]
    d = np.exp(-sweep.dt / p.tau_m_s)
    eq = p.rest_v + p.resistance_ohm * i
    v0 = p.rest_v + p.resistance_ohm * i[0]
    # v[k+1] = d v[k] + (1 - d) eq[k]
    v = lfilter([1 - d], [1, -d], eq, zi=[d * v0])[0]
    per = int(round(sweep.model_rate_hz / 1000))
    # v[k] is the state after step k; block-average to 1 kHz like the recording
    return v[: v.size // per * per].reshape(-1, per).mean(1)


def ar1_profile_loglik(residual, mask) -> float:
    """Gaussian AR(1) log-likelihood of residuals with phi and innovation SD profiled out,
    conditional on the first sample of each usable pair; pairs need both samples usable."""
    r = np.asarray(residual, float)
    m = np.asarray(mask, bool)
    ok = m[1:] & m[:-1]
    x, y = r[:-1][ok], r[1:][ok]
    n = x.size
    if n < 10:
        return 0.0
    phi = float(np.clip(np.dot(x, y) / np.dot(x, x), -0.999, 0.999)) if np.dot(x, x) > 0 else 0.0
    e = y - phi * x
    s2 = max(float(np.mean(e * e)), 1e-24)
    return float(-0.5 * n * (np.log(2 * np.pi * s2) + 1.0))


def voltage_loglik(z, sweep: FitSweep, space=SPACE) -> float:
    v_model = passive_voltage(z, sweep, space)
    n = min(v_model.size, sweep.v_obs_1khz.size)
    return ar1_profile_loglik(sweep.v_obs_1khz[:n] - v_model[:n], sweep.v_mask_1khz[:n])


def log_likelihood(z, sweeps: Sequence[FitSweep], settings: Settings, seed: int, space=SPACE) -> float:
    total = 0.0
    for k, s in enumerate(sweeps):
        sim = simulate_counts(z, s, settings.m_sims, seed + 7919 * k, space)
        total += spike_loglik(sim, s.counts, s.segment, settings.kappa, settings.rate_floor, settings.smooth_sd_bins)
        if settings.use_voltage and s.v_obs_1khz is not None:
            total += voltage_loglik(z, s, space)
    return total


# ---------------------------------------------------------------- section 5


class WeakPrior:
    """Uniform over the support in inference coordinates."""
    name = "W"

    def __init__(self, space=SPACE):
        self.space = space

    def sample(self, n, rng):
        return rng.uniform(self.space.lo, self.space.hi, size=(n, self.space.dim))

    def logpdf(self, z):
        z = np.atleast_2d(z)
        width = np.sum(np.log(self.space.hi - self.space.lo))
        return np.where(self.space.inside(z), -width, -np.inf)


class StudentTPrior:
    """Independent Student-t per coordinate, normalized on the support."""

    def __init__(self, loc, scale, df=7.0, space=SPACE, name="S"):
        self.loc, self.scale, self.df, self.space, self.name = (np.asarray(loc, float), np.asarray(scale, float),
                                                                float(df), space, name)

        lo, hi = (space.lo - self.loc) / self.scale, (space.hi - self.loc) / self.scale
        # Reflect positive intervals to avoid subtraction near one.
        mass = np.where(lo > 0, stats.t.sf(lo, df) - stats.t.sf(hi, df),
                        stats.t.cdf(hi, df) - stats.t.cdf(lo, df))
        if not np.all(mass > 0):
            raise ValueError("Student-t prior has no measurable support")
        self.log_mass = np.log(mass).sum()

    def sample(self, n, rng):
        out = np.empty((0, self.space.dim))
        while out.shape[0] < n:
            draw = self.loc + self.scale * rng.standard_t(self.df, size=(2 * n, self.space.dim))
            out = np.vstack([out, draw[self.space.inside(draw)]])
        return out[:n]

    def logpdf(self, z):
        z = np.atleast_2d(z)
        lp = stats.t.logpdf(z, self.df, loc=self.loc, scale=self.scale).sum(1)
        return np.where(self.space.inside(z), lp - self.log_mass, -np.inf)

    def describe(self):
        return {"name": self.name, "df": self.df, "loc": self.space.as_dict(self.loc) | {},
                "loc_z": self.loc.tolist(), "scale_z": self.scale.tolist()}


def learn_source_prior(particle_sets, weight_sets, space=SPACE, iters=200, df=None, tol=1e-10):
    """Hierarchical source prior of spec section 5.

    particle_sets[j], weight_sets[j]: final weighted particles of source cell j under W (uniform,
    so dividing out W changes nothing). Population z ~ N(mu, diag(tau^2)) (truncation ignored in EM,
    declared); half-normal hyperprior on tau_d with scale = support width / 4; MAP by EM.
    Returns (StudentTPrior, info) with df = J - 1 and scale tau * sqrt(1 + 1/J).
    """
    zs = [np.asarray(z, float) for z in particle_sets]
    ws = [np.asarray(w, float) / np.sum(w) for w in weight_sets]
    j = len(zs)
    hyper = (space.hi - space.lo) / 4.0
    mu = np.mean([np.sum(w[:, None] * z, 0) for z, w in zip(zs, ws)], axis=0)
    tau = np.std([np.sum(w[:, None] * z, 0) for z, w in zip(zs, ws)], axis=0) + 0.1 * hyper
    for it in range(iters):
        means, sq = [], np.zeros(space.dim)
        resp = []
        for z, w in zip(zs, ws):
            logr = np.log(np.maximum(w, 1e-300)) + stats.norm.logpdf(z, mu, tau).sum(1)
            r = np.exp(logr - logsumexp(logr))
            resp.append(r)
        new_mu = np.mean([np.sum(r[:, None] * z, 0) for z, r in zip(zs, resp)], axis=0)
        s = np.sum([np.sum(r[:, None] * (z - new_mu) ** 2, 0) for z, r in zip(zs, resp)], axis=0)
        # maximise -J log tau - s/(2 tau^2) - tau^2/(2 h^2)
        tau2 = (-j + np.sqrt(j * j + 4 * s / hyper ** 2)) * hyper ** 2 / 2
        new_tau = np.sqrt(np.maximum(tau2, 1e-12))
        done = np.max(np.abs(new_mu - mu)) < tol and np.max(np.abs(new_tau - tau)) < tol
        mu, tau = new_mu, new_tau
        if done:
            break
    df = float(j - 1) if df is None else df
    prior = StudentTPrior(mu, tau * np.sqrt(1 + 1 / j), df=df, space=space, name="S")
    return prior, {"mu_z": mu.tolist(), "tau_z": tau.tolist(), "n_source": j, "em_iterations": it + 1,
                   "mu_natural": space.as_dict(mu)}


def mismatched(prior: StudentTPrior, tau_z, shift_sd=2.0) -> StudentTPrior:
    """S-: location shifted by +2 tau in threshold gap and adaptation increment (spec section 5)."""
    loc = prior.loc.copy()
    for name in ("gap_mv", "a_pa"):
        k = prior.space.names.index(name)
        loc[k] += shift_sd * np.asarray(tau_z)[k]
    return StudentTPrior(loc, prior.scale, prior.df, prior.space, name="S-")


def widened(prior: StudentTPrior, factor=3.0) -> StudentTPrior:
    return StudentTPrior(prior.loc, prior.scale * factor, prior.df, prior.space, name="Sx3")


# ---------------------------------------------------------------- section 4


@dataclass
class Mixture:
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray

    def logpdf(self, z):
        z = np.atleast_2d(z)
        comp = np.stack([np.atleast_1d(stats.multivariate_normal.logpdf(z, m, c, allow_singular=True))
                         for m, c in zip(self.means, self.covs)], axis=1)
        comp = comp.reshape(z.shape[0], -1)
        return logsumexp(comp + np.log(self.weights), axis=1)

    def bounded_logpdf(self, z, space):
        # Rejection is applied to the whole Gaussian mixture before adding
        # the defensive prior. Its box mass cannot cancel inside logaddexp.
        rng = np.random.default_rng(0)
        masses = [stats.multivariate_normal.cdf(
            space.hi, m, c, lower_limit=space.lo, rng=rng, maxpts=200000,
            abseps=1e-7, releps=1e-6) for m, c in zip(self.means, self.covs)]
        mass = self.weights @ masses
        if not mass > 0:
            raise ValueError("Gaussian mixture has no measurable support")
        z = np.atleast_2d(z)
        return np.where(space.inside(z), self.logpdf(z) - np.log(mass), -np.inf)

    def sample(self, n, rng):
        k = rng.choice(len(self.weights), size=n, p=self.weights)
        out = np.empty((n, self.means.shape[1]))
        for c in range(len(self.weights)):
            idx = np.flatnonzero(k == c)
            if idx.size:
                out[idx] = rng.multivariate_normal(self.means[c], self.covs[c], size=idx.size)
        return out


def fit_mixture(z, w, k, rng, iters=100, reg=1e-6, *, weighted_jitter=False):
    """Weighted EM for a k-component full-covariance Gaussian mixture."""
    z = np.asarray(z, float)
    w = np.asarray(w, float) / np.sum(w)
    n, d = z.shape
    k = max(1, min(k, int(np.sum(w > 0))))
    # Regularise relative to the unweighted spread of the particles, so a few dominant
    # particles cannot produce a singular component.
    spread = np.var(z, axis=0) if n > 1 else np.ones(d)
    if weighted_jitter:
        spread = w @ ((z - w @ z) ** 2)
    jitter = np.diag(np.maximum(spread, 1e-12)) * 1e-3 + reg * np.eye(d)
    base = (np.cov(z.T, aweights=w) if n > 1 else np.eye(d)) + jitter
    means = z[rng.choice(n, size=k, replace=False, p=w if np.sum(w > 0) >= k else None)]
    covs = np.array([np.atleast_2d(base)] * k)
    pis = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(iters):
        logp = np.stack([np.log(pis[c]) + stats.multivariate_normal.logpdf(z, means[c], covs[c], allow_singular=True)
                         for c in range(k)], axis=1).reshape(n, k)
        tot = logsumexp(logp, axis=1)
        good = np.isfinite(tot)
        resp = np.zeros_like(logp)
        resp[good] = np.exp(logp[good] - tot[good, None]) * w[good, None]
        nk = resp.sum(0)
        alive = nk > 1e-6
        if not alive.any():  # degenerate: fall back to one weighted Gaussian
            mu = np.sum(w[:, None] * z, 0)
            return Mixture(np.ones(1), mu[None, :], base[None, :, :])
        if not np.all(alive):  # drop collapsed components instead of dividing by ~0
            resp, nk, covs, k = resp[:, alive], nk[alive], covs[alive], int(alive.sum())
        pis = nk / nk.sum()
        means = (resp.T @ z) / nk[:, None]
        for c in range(k):
            dz = z - means[c]
            covs[c] = (resp[:, c, None] * dz).T @ dz / nk[c] + jitter
        ll = float(np.sum(w[good] * tot[good]))
        if abs(ll - prev) < 1e-8:
            break
        prev = ll
    return Mixture(pis, means, covs)


def ess(logw):
    w = np.exp(logw - logsumexp(logw))
    return float(1.0 / np.sum(w * w))


@dataclass
class PMCResult:
    particles: np.ndarray
    logw: np.ndarray
    ess: float
    rounds: int
    converged: bool
    history: List[dict] = field(default_factory=list)

    @property
    def weights(self):
        return np.exp(self.logw - logsumexp(self.logw))

    def mean_natural(self, space=SPACE):
        return space.as_dict(np.sum(self.weights[:, None] * self.particles, 0))


def _beta_for_ess(lw_prior_q, ll, beta_lo, target):
    """Largest beta in [beta_lo, 1] whose tempered weights keep ESS >= target (bisection)."""
    def e(b):
        return ess(lw_prior_q + b * ll)
    if e(1.0) >= target:
        return 1.0
    lo, hi = beta_lo, 1.0
    if e(lo) < target:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if e(mid) >= target else (lo, mid)
    return lo


def pmc(prior, loglik_fn: Callable[[np.ndarray, int], np.ndarray], settings: Settings, seed: int,
        space=SPACE) -> PMCResult:
    """Population Monte Carlo of spec section 4 (optionally with adaptive tempering).

    loglik_fn(Z, round_index) returns log-likelihoods for the rows of Z (it may run them in
    parallel); its randomness must be keyed by round and row so results are reproducible.
    """
    rng = np.random.default_rng(seed)
    n = settings.n_particles
    history = []
    z = prior.sample(n, rng)
    ll = np.asarray(loglik_fn(z, 0), float)
    lpq = np.zeros(n)  # log prior - log proposal; proposal = prior in round 1
    beta = 1.0
    if settings.tempered:
        beta = _beta_for_ess(lpq, ll, 0.0, settings.temper_ess_fraction * n)
    logw = lpq + ll
    history.append({"round": 1, "ess": ess(logw), "beta": beta, "max_loglik": float(np.max(ll))})
    max_rounds = (settings.max_tempered_rounds if settings.tempered
                  else settings.rounds + settings.extra_rounds)
    r = 1
    while r < max_rounds:
        if settings.tempered:
            if beta >= 1.0 and ess(logw) >= settings.ess_min:
                break
        elif r >= settings.rounds and ess(logw) >= settings.ess_min:
            break
        fit_w = np.exp((lpq + beta * ll) - logsumexp(lpq + beta * ll))
        mix = fit_mixture(z, fit_w, settings.mixture_components, rng)
        n_def = rng.binomial(n, settings.defensive)
        new = []
        need_mix = n - n_def
        while need_mix > 0:
            d = mix.sample(2 * need_mix + 10, rng)
            d = d[space.inside(d)][:need_mix]
            new.append(d)
            need_mix -= d.shape[0]
        if n_def:
            new.append(prior.sample(n_def, rng))
        z = np.vstack(new)
        logq = np.logaddexp(np.log1p(-settings.defensive) + mix.bounded_logpdf(z, space),
                            np.log(settings.defensive) + prior.logpdf(z))
        ll = np.asarray(loglik_fn(z, r), float)
        lpq = prior.logpdf(z) - logq
        if settings.tempered:
            beta = _beta_for_ess(lpq, ll, beta, settings.temper_ess_fraction * n)
        logw = lpq + ll
        r += 1
        history.append({"round": r, "ess": ess(logw), "beta": beta, "max_loglik": float(np.max(ll))})
    final_ess = ess(logw)
    ok = final_ess >= settings.ess_min and (beta >= 1.0 or not settings.tempered)
    return PMCResult(z, logw, final_ess, r, ok, history)


def resample(result: PMCResult, n, rng):
    idx = rng.choice(result.particles.shape[0], size=n, p=result.weights)
    return result.particles[idx]


def predict(draws, sweep: FitSweep, seed_parts, settings: Settings, space=SPACE, pool=None):
    """(n_draws, n_bins) ensemble: one fresh-noise simulation per draw (spec section 4)."""
    seeds = [seed_for(*seed_parts, i, share_noise_across_arms=settings.share_noise_across_arms)
             for i in range(len(draws))]
    if pool is None:
        rows = [simulate_counts(z, sweep, 1, s, space)[0] for z, s in zip(draws, seeds)]
    else:
        rows = [r[0] for r in pool.map(_sim_one, [(z, sweep, s) for z, s in zip(draws, seeds)], chunksize=8)]
    return np.array(rows)


def _sim_one(args):
    z, sweep, s = args
    return simulate_counts(z, sweep, 1, s)


# ---------------------------------------------------------------- parallel likelihood

_WORKER_SWEEPS: Dict[str, List[FitSweep]] = {}


def _init_worker(sweep_sets):
    _WORKER_SWEEPS.clear()
    _WORKER_SWEEPS.update(sweep_sets)


def _ll_job(args):
    key, z, settings, seed = args
    return log_likelihood(z, _WORKER_SWEEPS[key], settings, seed)


def default_workers():
    """Leave cores for the rest of the machine: all but 4, at most 20."""
    return max(1, min(20, (os.cpu_count() or 2) - 4))


def make_pool(sweep_sets: Dict[str, List[FitSweep]], workers=None):
    """Process pool whose workers hold the calibration sweeps (sent once, not per particle).

    Workers are single-threaded for BLAS (set above, inherited by spawned processes)."""
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    return ProcessPoolExecutor(max_workers=workers or default_workers(), initializer=_init_worker,
                               initargs=(sweep_sets,))


def parallel_loglik(pool, key, settings: Settings, seed_parts):
    """loglik_fn for pmc that evaluates particles of calibration set `key` in the pool."""
    def fn(z, round_index):
        jobs = [(key, row, settings, seed_for(*seed_parts, round_index, i,
                                              share_noise_across_arms=settings.share_noise_across_arms))
                for i, row in enumerate(z)]
        return np.fromiter(pool.map(_ll_job, jobs, chunksize=max(1, len(jobs) // 96)), float, count=len(jobs))
    return fn
