"""E0b v2.1 candidate: v1.8 (src/e0b_v18.py) plus an inferred model-discrepancy term.

Real cells are not LIF neurons. On development cell 469803127 (v2.0 Step 1b) the v1.8 voltage likelihood,
with a recording-noise SD of about 0.016 mV per 1 kHz block, treated every LIF misfit as information,
and 11 of 12 fits fell below ESS 200. v2.1 adds an independent white 1 kHz voltage-error SD `disc`
(model discrepancy), inferred per fit with a log-uniform prior on [0.02, 3] mV, added in quadrature to the
observation variance of every usable block and to the silent-sweep peak bound. With discrepancy=False every
function reduces exactly to v1.8.

Result on 469803127 (16 Dec 2026): the data REJECT the term. Every fit put disc at its 0.02 mV floor and lost
log-likelihood, because the 1 kHz voltage really is that clean and LIF misfit is absorbed as input-current
noise. The default is therefore discrepancy=False; the term is kept only as a documented negative result.

v2.1 changes that are on by default:
  * wide_noise=True: recording-noise nuisance bounds widened for real (roughly 1/f) recordings, log_sd within
    +-2.0 (v1.8: +-0.32) and rho within +-0.40 of the d2 estimate (v1.8: +-0.15). Priors are unchanged.
  * smc="fallback": the v1.8 importance sampler runs first and is kept when every arm reaches ESS >= 200.
    Otherwise (non-silent calibration only) a tempered SMC sampler runs: a geometric path from the v1.8
    proposal mixture q to the reference posterior L * p_ref (p_ref = equal mixture of the arm priors),
    adaptive temperatures at 50% ESS, systematic resampling and random-walk Metropolis moves inside the
    bounds (run until a set number of accepted moves per particle), in 4 independent replicas. Arms are
    importance-reweighted from the pooled particles by p_arm / p_ref; the gate ESS uses a between-replica mixing ESS.
With wide_noise=False and smc="off" every function reduces exactly to v1.8.
"""
import numpy as np
from numba import njit
from scipy import stats
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

from src import e0b_fit as F, e0b_v13 as base, e0b_v15 as old, e0b_v16 as ref, e0b_v17 as v17
from src.spikes import detect_spikes

_THRESH_GATE_EVENTS = 4
_THRESH_LO = np.log10(0.15)
_THRESH_HI = np.log10(6.0)
_THRESH_PRIOR_LOC = np.log10(0.45)
_THRESH_PRIOR_SD = 0.55

_DRIFT_GATE_EVENTS = 2
_DRIFT_BOUND = 5.0
_DRIFT_PRIOR_SD = 3.0

_RESET_ANCHORS_MV = (-7.0, -2.0, 3.0, 7.5)

_LOG_SD_BOUND_WIDE = 2.0
_RHO_HALFWIDTH_WIDE = 0.40

_SMC_N = 4096          # particles per replica (16,384 pooled)
_SMC_REPLICAS = 4
_SMC_ESS_FRAC = 0.5
_SMC_ACCEPTED = 5      # mean accepted Metropolis moves per particle at each intermediate temperature
_SMC_FINAL_ACCEPTED = 20
_SMC_MAX_MOVES = 60
_SMC_FINAL_MAX_MOVES = 200
_SMC_MAX_STAGES = 80

_OFF_BOUND = 15.0
_TAU_OFF_LO, _TAU_OFF_HI = -1.0, 1.0  # log10 mV: 0.1 to 10 mV

_DISC_LO = np.log10(0.02)
_DISC_HI = np.log10(3.0)
_DISC_START = np.log10(0.3)
_RESET_SD_TRIGGER = 1.5


# ---------------------------------------------------------------------------
# 1. Non-uniform Weakly Informative Prior (W_weak)
# ---------------------------------------------------------------------------

class WeakInformativePrior:
    """Weakly informative non-uniform prior on F.SPACE without flat uniform-box pathologies.

    Same support as F.WeakPrior and zero tuning to any synthetic population:
    - gap_mv: Student-t(df=7, loc=25.0, scale=8.0) truncated to [5, 45] mV
              (exact same 25 mV midpoint as WeakPrior, without flat upper-wall censoring)
    - a_pa:   shifted log-uniform p(A) proportional to 1 / (A + 10) on [0, 300] pA
              (scale-free across orders of magnitude; median ~45.7 pA vs WeakPrior's 150 pA)
    - tau_m_ms, r_mohm, e_l_mv, tau_a_ms, sigma_pa: uniform in F.SPACE coordinates
      (already log10-uniform for tau_m, R, tau_a).
    """

    name = "W_weak"
    _A_SHIFT = 10.0
    _GAP_LOC = 25.0
    _GAP_SCALE = 8.0
    _GAP_DF = 7.0

    def __init__(self, space=F.SPACE):
        self.space = space
        a_lo, a_hi = float(space.lo[5]), float(space.hi[5])
        self._a_log_norm = float(np.log(np.log((a_hi + self._A_SHIFT) / (a_lo + self._A_SHIFT))))
        self._other_idx = [0, 1, 2, 4, 6]
        self._other_logw = float(np.sum(np.log(space.hi[self._other_idx] - space.lo[self._other_idx])))

    def _gap_mass(self, lo, hi):
        u_lo = (lo - self._GAP_LOC) / self._GAP_SCALE
        u_hi = (hi - self._GAP_LOC) / self._GAP_SCALE
        if u_lo > 0.0:
            return float(stats.t.sf(u_lo, self._GAP_DF) - stats.t.sf(u_hi, self._GAP_DF))
        return float(stats.t.cdf(u_hi, self._GAP_DF) - stats.t.cdf(u_lo, self._GAP_DF))

    def sample_gap_trunc(self, lo, hi, n, rng):
        u_lo = (lo - self._GAP_LOC) / self._GAP_SCALE
        u_hi = (hi - self._GAP_LOC) / self._GAP_SCALE
        if u_lo > 0.0:
            p_hi = float(stats.t.sf(u_lo, self._GAP_DF))
            p_lo = float(stats.t.sf(u_hi, self._GAP_DF))
            u = rng.uniform(p_lo, p_hi, size=n)
            vals = self._GAP_LOC + self._GAP_SCALE * stats.t.isf(u, self._GAP_DF)
        else:
            p_lo = float(stats.t.cdf(u_lo, self._GAP_DF))
            p_hi = float(stats.t.cdf(u_hi, self._GAP_DF))
            u = rng.uniform(p_lo, p_hi, size=n)
            vals = self._GAP_LOC + self._GAP_SCALE * stats.t.ppf(u, self._GAP_DF)
        return np.clip(vals, lo, hi)

    def logpdf_gap_trunc(self, x, lo, hi):
        x = np.asarray(x, float)
        inside = (x >= lo) & (x <= hi)
        mass = self._gap_mass(lo, hi)
        lp = (
            stats.t.logpdf((x - self._GAP_LOC) / self._GAP_SCALE, self._GAP_DF)
            - np.log(self._GAP_SCALE)
            - np.log(mass)
        )
        return np.where(inside, lp, -np.inf)

    def sample_a(self, n, rng):
        a_lo, a_hi = float(self.space.lo[5]), float(self.space.hi[5])
        u = rng.uniform(0.0, 1.0, size=n)
        return (a_lo + self._A_SHIFT) * ((a_hi + self._A_SHIFT) / (a_lo + self._A_SHIFT)) ** u - self._A_SHIFT

    def logpdf_a(self, x):
        x = np.asarray(x, float)
        a_lo, a_hi = float(self.space.lo[5]), float(self.space.hi[5])
        inside = (x >= a_lo) & (x <= a_hi)
        return np.where(inside, -np.log(np.maximum(x + self._A_SHIFT, 1e-12)) - self._a_log_norm, -np.inf)

    def sample(self, n, rng):
        out = rng.uniform(self.space.lo, self.space.hi, size=(n, self.space.dim))
        out[:, 3] = self.sample_gap_trunc(float(self.space.lo[3]), float(self.space.hi[3]), n, rng)
        out[:, 5] = self.sample_a(n, rng)
        return out

    def logpdf(self, z):
        z = np.atleast_2d(z)
        ok = self.space.inside(z)
        lp_gap = self.logpdf_gap_trunc(z[:, 3], float(self.space.lo[3]), float(self.space.hi[3]))
        lp_a = self.logpdf_a(z[:, 5])
        return np.where(ok, -self._other_logw + lp_gap + lp_a, -np.inf)


# One class for W_weak across v1.8 and v2.1, so isinstance checks accept priors built by either module.
from src.e0b_v18 import WeakInformativePrior  # noqa: E402,F811


def prior_sample(prior, n, rng):
    """Draw 8-coordinate (7 physical + conditional uniform reset) samples from any E0 prior."""
    if isinstance(prior, WeakInformativePrior):
        z = prior.sample(n, rng)
        return np.c_[z, rng.uniform(-10.0, np.minimum(10.0, z[:, 3]))]
    return base.prior_sample(prior, n, rng)


# ---------------------------------------------------------------------------
# 2. Biophysical Synthetic Forward Simulators (synthetic-only validation)
# ---------------------------------------------------------------------------

@njit(cache=True)
def sim_adex_ap(drive_a, dt, tau_m, r_ohm, e_l, v_t, v_reset, delta_t,
                tau_a, a_inc, tau_f, a_fast_inc, v_init):
    """AdEx with exponential Na+ ignition, realistic +30 mV AP upstroke/repolarization,
    fast AHP potassium current (tau_f, a_fast_inc), and slow adaptation (tau_a, a_inc).
    Uses 4 substeps per 0.1 ms step for numerical stability during exponential upswing.
    """
    n = len(drive_a)
    volt = np.empty(n + 1)
    volt[0] = v_init
    v = v_init
    a_slow = 0.0
    a_fast = 0.0
    sub = 4
    h = dt / sub
    dec_a = np.exp(-dt / tau_a)
    dec_f = np.exp(-dt / tau_f)
    v_cut = 0.030
    ap_rem = 0
    ap_total = 15
    refrac_rem = 0
    spikes = np.empty(n, dtype=np.int64)
    n_sp = 0
    onset_idx = -1
    for k in range(n):
        if ap_rem > 0:
            frac = (ap_total - ap_rem + 1) / ap_total
            v = v_cut + (v_reset - v_cut) * (0.5 - 0.5 * np.cos(np.pi * frac))
            ap_rem -= 1
            if ap_rem == 0:
                refrac_rem = 10
            a_slow *= dec_a
            a_fast *= dec_f
            volt[k + 1] = v
            continue
        if refrac_rem > 0:
            v = v_reset
            refrac_rem -= 1
            a_slow *= dec_a
            a_fast *= dec_f
            volt[k + 1] = v
            continue

        cur_net = drive_a[k] - a_slow - a_fast
        v_prev = v
        spiked = False
        for _ in range(sub):
            arg = (v - v_t) / delta_t
            if arg > 40.0:
                arg = 40.0
            exp_term = delta_t * np.exp(arg)
            dv = ((e_l - v) + exp_term + r_ohm * cur_net) / tau_m
            v += h * dv
            if v >= v_cut:
                v = v_cut
                spiked = True
                break
        if (v - v_prev) / dt >= 20.0 and onset_idx < 0:
            onset_idx = k
        a_slow *= dec_a
        a_fast *= dec_f
        if spiked:
            spikes[n_sp] = onset_idx if onset_idx >= 0 else k
            n_sp += 1
            onset_idx = -1
            ap_rem = ap_total
            a_slow += a_inc
            a_fast += a_fast_inc
        elif v < v_t - 0.005:
            onset_idx = -1
        volt[k + 1] = v
    return volt, spikes[:n_sp]


@njit(cache=True)
def sim_glif_thresh(drive_a, dt, tau_m, r_ohm, e_l, v_th0, v_reset, refrac_s,
                    tau_a, a_inc, tau_th, d_th, g_sub_ratio, tau_sub, v_init):
    """Allen GLIF4/5-like neuron: split current + unobservable dynamic threshold
    adaptation (theta_s) plus mild subthreshold voltage-coupled outward conductance.
    """
    n = len(drive_a)
    volt = np.empty(n + 1)
    volt[0] = v_init
    v = v_init
    a_cur = 0.0
    th_s = 0.0
    w_sub = 0.0
    dec_m = np.exp(-dt / tau_m)
    dec_a = np.exp(-dt / tau_a)
    dec_th = np.exp(-dt / tau_th)
    dec_sub = np.exp(-dt / tau_sub)
    until = -1.0
    spikes = np.empty(n, dtype=np.int64)
    n_sp = 0
    for k in range(n):
        t_s = k * dt
        if t_s < until:
            v = v_reset
        else:
            eq = e_l + r_ohm * (drive_a[k] - a_cur - w_sub)
            v = eq + (v - eq) * dec_m
        a_cur *= dec_a
        th_s *= dec_th
        w_target = (g_sub_ratio / r_ohm) * (v - e_l)
        w_sub = w_target + (w_sub - w_target) * dec_sub
        if t_s >= until and v >= (v_th0 + th_s):
            spikes[n_sp] = k
            n_sp += 1
            v = v_reset
            a_cur += a_inc
            th_s += d_th
            until = (k + 1) * dt + refrac_s
        volt[k + 1] = v
    return volt, spikes[:n_sp]


@njit(cache=True)
def sim_escape_soft(drive_a, dt, tau_m, r_ohm, e_l, v_th, v_reset, refrac_s,
                    tau_a, a_inc, delta_v, rho0_hz, unifs, v_init):
    """Adaptive LIF with C2-like exponential hazard escape noise on top of OU current."""
    n = len(drive_a)
    volt = np.empty(n + 1)
    volt[0] = v_init
    v = v_init
    a_cur = 0.0
    dec_m = np.exp(-dt / tau_m)
    dec_a = np.exp(-dt / tau_a)
    until = -1.0
    spikes = np.empty(n, dtype=np.int64)
    n_sp = 0
    for k in range(n):
        t_s = k * dt
        if t_s < until:
            v = v_reset
            a_cur *= dec_a
            volt[k + 1] = v
            continue
        eq = e_l + r_ohm * (drive_a[k] - a_cur)
        v = eq + (v - eq) * dec_m
        a_cur *= dec_a
        arg = (v - v_th) / delta_v
        if arg > 30.0:
            p_sp = 1.0
        elif arg < -30.0:
            p_sp = 0.0
        else:
            lam = rho0_hz * np.exp(arg) * dt
            p_sp = -np.expm1(-lam)
        if unifs[k] < p_sp:
            spikes[n_sp] = k
            n_sp += 1
            v = v_reset
            a_cur += a_inc
            until = (k + 1) * dt + refrac_s
        volt[k + 1] = v
    return volt, spikes[:n_sp]


# ---------------------------------------------------------------------------
# 3. Extended Kalman Event-Replay Likelihoods (thresh_sd + D1 gap_shift_mv)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def loglik_single_ext(z, cur, obs, events, usable, special, sd, thresh_sd, gap_shift_mv, disc=0.0):
    """Single-OU Kalman filter with configurable crossing noise thresh_sd and per-sweep
    threshold offset gap_shift_mv. Exact match to e0b_v13.loglik at (0.25, 0.0).
    """
    tau, r, el, gap = 10.0 ** z[0], 10.0 ** z[1] * 0.001, z[2], z[3] + gap_shift_mv
    a = np.exp(-0.1 / tau)
    decay = np.exp(-0.1 / (10.0 ** z[4]))
    b = np.exp(-0.1 / (10.0 ** z[8] if len(z) == 9 else 5.0))
    scale2 = (r * z[6]) ** 2
    h, noise = base.transition(a, b)
    noise *= scale2
    aa, ab, bb, d, e = h[0, 0], h[0, 1], h[1, 1], h[2, 0], h[2, 1]
    v, u, adaptation = min(cur[0] * r, gap - 0.1), 0.0, 0.0
    p00, p01, p11 = 0.0, 0.0, scale2
    score, until = 0.0, -1.0
    tvar = thresh_sd * thresh_sd
    for t in range(obs.size):
        if special[t]:
            for k in range(t * 10, t * 10 + 10):
                if k * 0.0001 < until and not events[k]:
                    v, p00, p01 = z[7], 0.0, 0.0
                else:
                    v = a * v + (1.0 - a) * (r * (cur[k] - adaptation) + u)
                    p00 = a * a * p00 + 2.0 * a * (1.0 - a) * p01 + (1.0 - a) ** 2 * p11
                    p01 = a * p01 + (1.0 - a) * p11
                adaptation *= decay
                if events[k]:
                    var = p00 + tvar
                    error = gap - v
                    score -= 0.5 * (np.log(2.0 * np.pi * var) + error * error / var)
                    u += p01 * error / var
                    p11 -= p01 * p01 / var
                    v, p00, p01 = z[7], 0.0, 0.0
                    adaptation += z[5]
                    until = (k + 1) * 0.0001 + 0.002
                u *= b
                p01 *= b
                p11 = b * b * p11 + (1.0 - b * b) * scale2
            continue
        mean = 0.0
        for k in range(t * 10, t * 10 + 10):
            v = a * v + (1.0 - a) * r * (cur[k] - adaptation)
            mean += 0.1 * v
            adaptation *= decay
        v += ab * u
        mean += e * u
        u *= bb
        s00 = aa * aa * p00 + 2.0 * aa * ab * p01 + ab * ab * p11 + noise[0, 0]
        s01 = bb * (aa * p01 + ab * p11) + noise[0, 1]
        s11 = bb * bb * p11 + noise[1, 1]
        if usable[t]:
            t0, t1 = d * p00 + e * p01, d * p01 + e * p11
            var = d * t0 + e * t1 + noise[2, 2] + sd * sd + disc * disc
            c0 = aa * t0 + ab * t1 + noise[0, 2]
            c1 = bb * t1 + noise[1, 2]
            error = obs[t] - el - mean
            score -= 0.5 * (np.log(2.0 * np.pi * var) + error * error / var)
            v += c0 * error / var
            u += c1 * error / var
            s00 -= c0 * c0 / var
            s01 -= c0 * c1 / var
            s11 -= c1 * c1 / var
        p00, p01, p11 = s00, s01, s11
    return score


@njit(cache=True, nogil=True)
def dual_ext(z, period, rho, cur, obs, events, usable, special, sd, thresh_sd, gap_shift_mv, disc=0.0):
    """Dual/switching/correlated-AR(1) Kalman filter with configurable crossing noise
    thresh_sd and per-sweep threshold offset gap_shift_mv. Exact match to e0b_v16.dual
    at (0.25, 0.0).
    """
    a, r, el, gap = np.exp(-0.1 / 10.0 ** z[0]), 10.0 ** z[1] * 0.001, z[2], z[3] + gap_shift_mv
    decay = np.exp(-0.1 / 10.0 ** z[4])
    scale = (r * z[6]) ** 2
    f = z[10] if len(z) == 11 else 1.0
    s, l = scale * f, scale * (1.0 - f)
    fast = np.exp(-0.1 / (10.0 ** z[8]))
    slow = np.exp(-0.1 / (10.0 ** z[9] if len(z) > 9 else 5.0))
    hf, qf = base.transition(a, fast)
    hl, ql = base.transition(a, slow)
    v, x, y, adapt = min(cur[0] * r, gap - 0.1), 0.0, 0.0, 0.0
    vv, vx, vy, xx, xy, yy = 0.0, 0.0, 0.0, s, 0.0, l
    score, until = 0.0, -1.0
    tvar = thresh_sd * thresh_sd
    phi = rho ** 10
    denom = 10.0
    for lag in range(1, 10):
        denom += 2.0 * (10 - lag) * rho ** lag
    c1 = sd * sd * rho * ((1.0 - phi) / (1.0 - rho)) ** 2 / denom
    mn, dv, vn, xn, yn = 0.0, 0.0, 0.0, 0.0, 0.0
    g = 1.0 - a
    for t in range(len(obs)):
        alt = period > 0 and (t // period) % 2 == 1
        boundary = period > 0 and (t + 1) % period == 0
        h = hl if alt else hf
        q = ql if alt else qf
        b = slow if alt else fast
        if special[t]:
            for k in range(10 * t, 10 * t + 10):
                if k * 0.0001 < until and not events[k]:
                    v, vv, vx, vy = z[7], 0.0, 0.0, 0.0
                    vn = 0.0
                else:
                    vn = a * vn + g * (xn + yn)
                    v = a * v + g * (r * (cur[k] - adapt) + x + y)
                    vv = a * a * vv + 2.0 * a * g * (vx + vy) + g * g * (xx + 2.0 * xy + yy)
                    vx, vy = a * vx + g * (xx + xy), a * vy + g * (xy + yy)
                adapt *= decay
                if events[k]:
                    var, err = vv + tvar, gap - v
                    score -= 0.5 * (np.log(2.0 * np.pi * var) + err * err / var)
                    mn += vn * err / var
                    dv -= vn * vn / var
                    xn, yn = xn - vx * vn / var, yn - vy * vn / var
                    x, y = x + vx * err / var, y + vy * err / var
                    xx, xy, yy = xx - vx * vx / var, xy - vx * vy / var, yy - vy * vy / var
                    v, vv, vx, vy = z[7], 0.0, 0.0, 0.0
                    vn = 0.0
                    adapt += z[5]
                    until = (k + 1) * 0.0001 + 0.002
                if boundary and k % 10 == 9:
                    b = fast if alt else slow
                xn, yn = b * xn, slow * yn
                x, y, vx, vy = b * x, slow * y, b * vx, slow * vy
                xx, xy, yy = b * b * xx + (1.0 - b * b) * s, b * slow * xy, slow * slow * yy + (1.0 - slow * slow) * l
            mn, dv, vn, xn, yn = phi * mn, phi * phi * dv, phi * vn, phi * xn, phi * yn
            continue
        mean = 0.0
        for k in range(10 * t, 10 * t + 10):
            v = a * v + g * r * (cur[k] - adapt)
            mean += 0.1 * v
            adapt *= decay
        A, B, C, D, E = h[0, 0], h[0, 1], hl[0, 1], h[1, 1], hl[1, 1]
        d, e, j = h[2, 0], h[2, 1], hl[2, 1]
        v, mean, x, y = v + B * x + C * y, mean + e * x + j * y, D * x, E * y
        av, ax, ay = A * vv + B * vx + C * vy, A * vx + B * xx + C * xy, A * vy + B * xy + C * yy
        nv = A * av + B * ax + C * ay + s * q[0, 0] + l * ql[0, 0]
        nx, ny = D * ax + s * q[0, 1], E * ay + l * ql[0, 1]
        ux, cross, uy = D * D * xx + s * q[1, 1], D * E * xy, E * E * yy + l * ql[1, 1]
        cross_obs = d * vn + e * xn + j * yn
        vn, xn, yn = A * vn + B * xn + C * yn, D * xn, E * yn
        if usable[t]:
            tv, tx, ty = d * vv + e * vx + j * vy, d * vx + e * xx + j * xy, d * vy + e * xy + j * yy
            var = d * tv + e * tx + j * ty + s * q[2, 2] + l * ql[2, 2] + sd * sd + disc * disc
            cv, cx, cy = A * tv + B * tx + C * ty + s * q[0, 2] + l * ql[0, 2], D * tx + s * q[1, 2], E * ty + l * ql[1, 2]
            var += dv + 2.0 * cross_obs
            cv, cx, cy = cv + vn, cx + xn, cy + yn
            err = obs[t] - el - mean - mn
            cn = c1 + phi * (dv + cross_obs)
            mn, dv = phi * mn + cn * err / var, phi * phi * dv - cn * cn / var
            vn, xn, yn = phi * vn - cv * cn / var, phi * xn - cx * cn / var, phi * yn - cy * cn / var
            score -= 0.5 * (np.log(2.0 * np.pi * var) + err * err / var)
            v, x, y = v + cv * err / var, x + cx * err / var, y + cy * err / var
            nv, nx, ny = nv - cv * cv / var, nx - cv * cx / var, ny - cv * cy / var
            ux, cross, uy = ux - cx * cx / var, cross - cx * cy / var, uy - cy * cy / var
        else:
            mn, dv, vn, xn, yn = phi * mn, phi * phi * dv, phi * vn, phi * xn, phi * yn
        if boundary:
            ratio = (fast if alt else slow) / b
            x, nx, cross, xn = ratio * x, ratio * nx, ratio * cross, ratio * xn
            ux = s + ratio ** 2 * (ux - s)
        vv, vx, vy, xx, xy, yy = nv, nx, ny, ux, cross, uy
    return score


# ---------------------------------------------------------------------------
# 4. Recording Preparation (LIF ramp detector OR biological AP detector)
# ---------------------------------------------------------------------------

def prepare(current, raw_mv, labels, template, *, correct=True, detector="lif",
            mask_before=0.001, mask_after=0.005):
    """Build a Recording from calibration-only current and raw voltage.

    detector="lif": v1.5 ramp-edge LIF reset detector (exact v1.7 behavior at default mask).
    detector="ap":  src/spikes.py biological dV/dt >= 20 V/s + peak >= -20 mV detector.
    """
    noise = v17.estimate_recording_noise(raw_mv)
    if detector == "ap":
        det = detect_spikes(
            np.asarray(raw_mv, float) * 1e-3,
            10_000.0,
            dvdt_threshold_v_per_s=20.0,
            min_peak_v=-0.020,
            max_rise_s=0.003,
            smoothing_s=2e-4,
        )
        events = det.threshold_index.astype(int)
    elif detector == "lif":
        events = old.detect(raw_mv, labels, noise["raw_sd"]) if correct else np.unique(labels)
    else:
        raise ValueError(f"Unknown detector {detector!r}")
    flags = np.zeros(len(current), bool)
    flags[events] = True
    times = (events + 1) * 0.0001
    y = np.asarray(raw_mv, float).reshape(-1, 10).mean(1)
    keep = F.spike_mask_1khz(times, len(y), before=mask_before, after=mask_after)
    rec = base.Recording(np.asarray(current, float) * 1e12, y, flags, keep, noise["block_sd"])
    rec.measurement_rho = noise["rho"]
    rec.se_log_sd = noise["se_log_sd"]
    rec.se_rho = noise["se_rho"]
    _, start, n_bins, _ = template
    counts = np.histogram(times, (start + np.arange(n_bins + 1) * 200) * 0.0001)[0]
    return rec, counts, noise


# ---------------------------------------------------------------------------
# 5. Extended Nuisance Schema, Bounds, Laplace, Proposal, and Estimation
# ---------------------------------------------------------------------------

def _meta(records, *, infer_rho=True, infer_thresh=False, drift_times=None, discrepancy=False, wide_noise=False,
          sweep_offsets=False):
    m = v17._pooled_measurement(records, infer_rho=infer_rho)
    m["log_sd_bound"] = _LOG_SD_BOUND_WIDE if wide_noise else v17._LOG_SD_BOUND
    if wide_noise:
        m["r_lo"] = max(0.0, m["rho_raw"] - _RHO_HALFWIDTH_WIDE)
        m["r_hi"] = min(v17._RHO_MAX, m["rho_raw"] + _RHO_HALFWIDTH_WIDE)
    m["wide_noise"] = bool(wide_noise)
    n_events = int(sum(int(r.events.sum()) for r in records))
    use_th = bool(infer_thresh and n_events >= _THRESH_GATE_EVENTS)
    use_drift = bool(
        drift_times is not None and len(records) >= 2 and n_events >= _DRIFT_GATE_EVENTS
    )
    if drift_times is not None and len(drift_times) != len(records):
        raise ValueError("drift_times must match number of records")
    tail_names = ["log_sd"]
    if m["extra_rho"]:
        tail_names.append("rho")
    if use_th:
        tail_names.append("log_th")
    if use_drift:
        tail_names.append("beta")
    if discrepancy:
        tail_names.append("log_disc")
    m["use_disc"] = bool(discrepancy)
    use_off = bool(sweep_offsets and len(records) >= 2 and n_events >= _DRIFT_GATE_EVENTS)
    if use_off:
        tail_names += [f"off_{i}" for i in range(len(records))] + ["log_tau_off"]
    m["use_off"] = use_off
    m["n_events"] = n_events
    m["use_th"] = use_th
    m["use_drift"] = use_drift
    m["drift_times"] = tuple(float(t) for t in drift_times) if use_drift else ()
    m["tail_names"] = tuple(tail_names)
    m["n_extra"] = len(tail_names)
    return m


def bounds(dim, meta):
    n_extra = meta["n_extra"]
    lo_b, hi_b = ref.bounds(dim - n_extra)
    lo_t, hi_t = [-meta["log_sd_bound"]], [meta["log_sd_bound"]]
    if meta["extra_rho"]:
        lo_t.append(meta["r_lo"])
        hi_t.append(meta["r_hi"])
    if meta["use_th"]:
        lo_t.append(_THRESH_LO)
        hi_t.append(_THRESH_HI)
    if meta["use_drift"]:
        lo_t.append(-_DRIFT_BOUND)
        hi_t.append(_DRIFT_BOUND)
    if meta["use_disc"]:
        lo_t.append(_DISC_LO)
        hi_t.append(_DISC_HI)
    if meta.get("use_off"):
        n_off = sum(t.startswith("off_") for t in meta["tail_names"])
        lo_t += [-_OFF_BOUND] * n_off + [_TAU_OFF_LO]
        hi_t += [_OFF_BOUND] * n_off + [_TAU_OFF_HI]
    return np.r_[lo_b, lo_t], np.r_[hi_b, hi_t]


def scales(dim, meta):
    n_extra = meta["n_extra"]
    st_b = ref.scales(dim - n_extra)
    st_t = [0.01]
    if meta["extra_rho"]:
        st_t.append(0.01)
    if meta["use_th"]:
        st_t.append(0.05)
    if meta["use_drift"]:
        st_t.append(0.15)
    if meta["use_disc"]:
        st_t.append(0.05)
    if meta.get("use_off"):
        n_off = sum(t.startswith("off_") for t in meta["tail_names"])
        st_t += [0.1] * n_off + [0.05]
    return np.r_[st_b, st_t]


def admissible(z, meta):
    lo, hi = bounds(z.shape[1], meta)
    return np.all((z >= lo) & (z <= hi), axis=1) & (z[:, 7] < z[:, 3])


def _tail_start(meta):
    t = [0.0]
    if meta["extra_rho"]:
        t.append(meta["rho_hat"])
    if meta["use_th"]:
        t.append(_THRESH_PRIOR_LOC)
    if meta["use_drift"]:
        t.append(0.0)
    if meta["use_disc"]:
        t.append(_DISC_START)
    if meta.get("use_off"):
        n_off = sum(t_.startswith("off_") for t_ in meta["tail_names"])
        t += [0.0] * n_off + [0.0]
    return np.array(t, float)


def criterion(records, period=0, *, meta):
    sd_hat, rho_hat = meta["sd_hat"], meta["rho_hat"]
    extra_rho, use_th, use_drift = meta["extra_rho"], meta["use_th"], meta["use_drift"]
    use_disc = meta["use_disc"]
    use_off = meta.get("use_off", False)
    se_log_sd, se_rho = meta["se_log_sd"], meta["se_rho"]
    n_extra = meta["n_extra"]
    drift_times = meta["drift_times"]
    args = [r.args()[:-1] for r in records]
    silent_peaks = [
        (k_i, float(r.voltage_mv[r.usable].max()))
        for k_i, r in enumerate(records)
        if not r.events.any()
    ]

    def ll(point):
        z = point[:-n_extra]
        idx = len(z)
        log_mult = point[idx]
        idx += 1
        score = -0.5 * (log_mult / se_log_sd) ** 2
        scale = sd_hat * np.exp(log_mult)
        if extra_rho:
            rho = point[idx]
            idx += 1
            score += -0.5 * ((rho - rho_hat) / se_rho) ** 2
        else:
            rho = rho_hat
        if use_th:
            log_th = point[idx]
            idx += 1
            thresh_sd = 10.0 ** log_th
            score += -0.5 * ((log_th - _THRESH_PRIOR_LOC) / _THRESH_PRIOR_SD) ** 2
        else:
            thresh_sd = 0.25
        if use_drift:
            beta = point[idx]
            idx += 1
            score += -0.5 * (beta / _DRIFT_PRIOR_SD) ** 2
        else:
            beta = 0.0
        # Log-uniform prior on disc: constant density in log10(disc) within bounds.
        disc = 10.0 ** point[idx] if use_disc else 0.0
        if use_disc:
            idx += 1
        if use_off:
            offs = point[idx:idx + len(records)]
            tau_off = 10.0 ** point[idx + len(records)]
            # Hierarchical sweep offsets: N(0, tau^2) each; log-uniform prior on tau (constant in log10 tau).
            score += float(np.sum(-0.5 * (offs / tau_off) ** 2 - np.log(tau_off) - 0.5 * np.log(2.0 * np.pi)))
        for k_i, peak in silent_peaks:
            shift = (beta * drift_times[k_i] if use_drift else 0.0) + (offs[k_i] if use_off else 0.0)
            score += log_ndtr((z[2] + z[3] + shift - peak) / np.sqrt(thresh_sd ** 2 + scale ** 2 + disc ** 2))
        for k_i, a in enumerate(args):
            shift = (beta * drift_times[k_i] if use_drift else 0.0) + (offs[k_i] if use_off else 0.0)
            if len(z) == 9 and not rho:
                score += loglik_single_ext(z, *a, scale, thresh_sd, shift, disc)
            else:
                score += dual_ext(z, period, rho, *a, scale, thresh_sd, shift, disc)
        return score

    return ll


def laplace(ll, start, anchor=None, *, pin_idx=4, pin_sd=0.10, meta):
    dim = len(start)
    step = scales(dim, meta)
    lo, hi = bounds(dim, meta)
    n_extra = meta["n_extra"]
    center = np.array(start, float)
    if anchor is not None:
        if pin_idx == 4:
            center[4] = np.log10(anchor)
            center[5] = np.clip(start[5] * 10 ** start[4] / anchor, 0.0, 300.0)
        elif pin_idx == 7:
            # Linear reset-voltage ridge anchor for wide post-spike masks (e.g. 50 ms biological mask).
            center[7] = float(np.clip(anchor, lo[7] + 1e-3, min(hi[7], center[3]) - 0.5))
        elif pin_idx == 8 and (dim - n_extra) == 11:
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
    opt = minimize(
        loss, np.zeros(dim), method="L-BFGS-B", bounds=limits,
        options={"eps": 2e-5, "ftol": 1e-12, "maxiter": 300, "maxls": 40},
    )
    if not opt.success:
        retry = minimize(
            loss, opt.x, method="L-BFGS-B", bounds=limits,
            options={"eps": 5e-6, "ftol": 1e-10, "maxiter": 300, "maxls": 50},
        )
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


def location_cov(z, logw, meta):
    w = np.exp(logw - logsumexp(logw))
    w = np.minimum(w, 0.025)
    w /= w.sum()
    mu = w @ z
    dx = z - mu
    return mu, (dx.T * w) @ dx + np.diag(0.001 * scales(z.shape[1], meta) ** 2)


def sample(components, n, rng, silent_priors, meta, gap_floor=None):
    """Draw from df=6 multivariate-t proposal mixture, supporting WeakPrior,
    WeakInformativePrior, and StudentTPrior on silent right-truncated gap/adaptation coords.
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
            draws = prior_sample(prior, len(rows), rng)
            if use_floor:
                in_hi = rng.random(len(rows)) < 0.90
                g_vals = np.empty(len(rows))
                n_hi = int(in_hi.sum())
                if n_hi:
                    g_vals[in_hi] = (
                        prior.sample_gap_trunc(c_floor, g_hi, n_hi, rng)
                        if isinstance(prior, WeakInformativePrior)
                        else v17._sample_gap_1d(prior, c_floor, g_hi, n_hi, rng)
                    )
                if n_hi < len(rows):
                    g_vals[~in_hi] = (
                        prior.sample_gap_trunc(g_lo, g_hi, len(rows) - n_hi, rng)
                        if isinstance(prior, WeakInformativePrior)
                        else v17._sample_gap_1d(prior, g_lo, g_hi, len(rows) - n_hi, rng)
                    )
                draws[:, 3] = g_vals
                draws[:, 7] = rng.uniform(-10.0, np.minimum(10.0, g_vals))
            z[np.ix_(rows, [3, 4, 5, 7])] = draws[:, [3, 4, 5, 7]]
    z = z[admissible(z, meta)]
    if len(z) < 2:
        raise ValueError("Insufficient support for proposal")
    q = logsumexp([np.log(p) + t.logpdf(z[:, idx]) for p, t in zip(probs, dist)], axis=0)
    if not silent_priors:
        return z, q
    factors = []
    sl_a = slice(4, 6)
    lo_a, hi_a = F.SPACE.lo[sl_a], F.SPACE.hi[sl_a]
    for prior in silent_priors:
        if isinstance(prior, WeakInformativePrior):
            if use_floor:
                lp_gap = np.logaddexp(
                    np.log(0.90) + prior.logpdf_gap_trunc(z[:, 3], c_floor, g_hi),
                    np.log(0.10) + prior.logpdf_gap_trunc(z[:, 3], g_lo, g_hi),
                )
            else:
                lp_gap = prior.logpdf_gap_trunc(z[:, 3], g_lo, g_hi)
            lp_adapt = -np.log(hi_a[0] - lo_a[0]) + prior.logpdf_a(z[:, 5])
        else:
            if use_floor:
                lp_gap = np.logaddexp(
                    np.log(0.90) + v17._logpdf_gap_1d(prior, z[:, 3], c_floor, g_hi),
                    np.log(0.10) + v17._logpdf_gap_1d(prior, z[:, 3], g_lo, g_hi),
                )
            else:
                lp_gap = v17._logpdf_gap_1d(prior, z[:, 3], g_lo, g_hi)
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


def _weighted_summary(vals, w):
    order = vals.argsort()
    return [
        float(w @ vals),
        *np.interp([0.05, 0.95], np.cumsum(w[order]), vals[order]).tolist(),
    ]


def proposal_logpdf(components, z):
    """Log density of the df = 6 multivariate-t proposal mixture (non-silent case), as drawn by sample()."""
    probs = np.array([p for p, _, _ in components], float)
    probs /= probs.sum()
    return logsumexp(
        [np.log(p) + stats.multivariate_t(m, old.regularize(c), df=6).logpdf(z) for p, (_, m, c) in zip(probs, components)],
        axis=0,
    )


def reference_logprior(z_bio, priors):
    """Equal mixture of the arm priors: support covers every arm, so per-arm reweighting is exact."""
    vals = np.array([base.prior_logpdf(z_bio, pr) for pr in priors.values()])
    return logsumexp(vals, axis=0) - np.log(len(priors))


def _systematic(logw, rng):
    w = np.exp(logw - logsumexp(logw))
    pos = (rng.random() + np.arange(len(w))) / len(w)
    return np.minimum(np.searchsorted(np.cumsum(w), pos), len(w) - 1)


def _next_beta(beta, delta_ll, frac):
    """Largest beta' <= 1 with ESS of exp((beta' - beta) * delta_ll) >= frac * n (bisection)."""
    n = len(delta_ll)
    if F.ess(delta_ll * (1.0 - beta)) >= frac * n:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if F.ess(delta_ll * (mid - beta)) >= frac * n:
            lo = mid
        else:
            hi = mid
    return max(lo, beta + 1e-12)


def smc_replica(ll, components, priors, meta, rng, n=_SMC_N):
    """One tempered-SMC replica from the proposal mixture q to the reference posterior.

    Target at temperature beta: q(z)^(1 - beta) * (L(z) p_ref(z))^beta, with z inside bounds.
    Returns equal-weight particles at beta = 1 and stage diagnostics.
    """
    n_extra = meta["n_extra"]
    dim = len(components[0][1])
    z, _ = sample(components, n, rng, [], meta)
    while len(z) < n:
        extra, _ = sample(components, n, rng, [], meta)
        z = np.vstack([z, extra])
    z = z[:n]

    def full(x):
        lq = proposal_logpdf(components, x)
        lp = reference_logprior(x[:, :-n_extra], priors)
        ok = admissible(x, meta) & np.isfinite(lp)
        lt = np.full(len(x), -np.inf)
        idx = np.flatnonzero(ok)
        lt[idx] = np.array([ll(row) for row in x[idx]]) + lp[idx]
        return lq, lt

    logq, logt = full(z)
    beta, stages, scale = 0.0, [], 0.5
    cov_floor = np.diag(1e-6 * scales(dim, meta) ** 2)
    for stage in range(_SMC_MAX_STAGES):
        new = _next_beta(beta, logt - logq, _SMC_ESS_FRAC)
        inc = (new - beta) * (logt - logq)
        ess_inc = F.ess(inc)
        idx = _systematic(inc, rng)
        z, logq, logt = z[idx], logq[idx], logt[idx]
        beta = new
        final = beta >= 1.0
        target = _SMC_FINAL_ACCEPTED if final else _SMC_ACCEPTED
        cap = _SMC_FINAL_MAX_MOVES if final else _SMC_MAX_MOVES
        acc_hist = []
        while sum(acc_hist) < target and len(acc_hist) < cap:
            cov = np.cov(z.T) + cov_floor
            step = rng.multivariate_normal(np.zeros(dim), cov * (2.38 ** 2 / dim) * scale ** 2, size=n)
            prop = z + step
            pq, pt = full(prop)
            cur = (1.0 - beta) * logq + beta * logt
            nxt = np.where(np.isfinite(pt), (1.0 - beta) * pq + beta * pt, -np.inf)
            accept = np.log(rng.random(n)) < (nxt - cur)
            z[accept], logq[accept], logt[accept] = prop[accept], pq[accept], pt[accept]
            acc = float(accept.mean())
            acc_hist.append(acc)
            scale *= float(np.exp(acc - 0.234))
        stages.append(dict(beta=float(beta), ess_before_resample=float(ess_inc), moves=len(acc_hist),
                           mean_accepted=float(sum(acc_hist)), acceptance=acc_hist, scale=float(scale)))
        if beta >= 1.0:
            break
    unique = len(np.unique(z, axis=0))
    return z, dict(stages=stages, n_stages=len(stages), reached_beta=float(beta), unique=int(unique), n=int(n))


def smc(ll, components, priors, meta, seed, n=_SMC_N, replicas=_SMC_REPLICAS):
    """Independent SMC replicas, pooled.

    Mixing ESS: for each of the 7 transferred coordinates, replicas x (pooled variance / variance of the
    replica means), i.e. how many independent draws the spread of replica means corresponds to (capped at
    the pooled particle count); the minimum over coordinates is reported as mixing_ess. Each arm's gate ESS
    is its importance ESS from p_arm / p_ref scaled by mixing_ess / pooled count."""
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(replicas)]
    runs = [smc_replica(ll, components, priors, meta, r, n) for r in rngs]
    zs = [z for z, _ in runs]
    pooled = np.vstack(zs)
    sd = pooled[:, :7].std(0) + 1e-12
    means = np.array([z[:, :7].mean(0) for z in zs])
    agree = float(np.max(np.abs(means.max(0) - means.min(0)) / sd))
    between = means.var(0, ddof=1) + 1e-300
    mix_by = np.minimum(replicas * sd ** 2 / between, len(pooled))
    mixing_ess = float(mix_by.min())
    reached = all(d["reached_beta"] >= 1.0 for _, d in runs)
    unique_frac = sum(d["unique"] for _, d in runs) / len(pooled)
    diag = dict(replicas=[d for _, d in runs], agreement_max_sd=agree, mixing_ess=mixing_ess,
                mixing_ess_by_coord=mix_by.tolist(),
                agreement_by_coord=(np.abs(means.max(0) - means.min(0)) / sd).tolist(),
                replica_means=means.tolist(), pooled_sd=sd.tolist(), unique_fraction=float(unique_frac),
                reached_beta_1=bool(reached), n_total=int(len(pooled)))
    return pooled, diag


def estimate(records, priors, seed, n=16384, *, infer_rho=True, infer_thresh=False,
             drift_times=None, single_only=False, discrepancy=False, wide_noise=True, smc_mode="fallback",
             smc_n=_SMC_N, smc_replicas=_SMC_REPLICAS, sweep_offsets=False):
    """Jointly fit all arms with shared importance draws and exact weights.

    When infer_thresh=False, drift_times=None, and single_only=False, matches v1.7.
    When drift_times is provided (and k >= 2, n_events >= 2), also stores aligned
    per-particle beta arrays in diagnostics["beta_particles"] for joint D1 forecasting.
    """
    meta = _meta(records, infer_rho=infer_rho, infer_thresh=infer_thresh, drift_times=drift_times,
                 discrepancy=discrepancy, wide_noise=wide_noise, sweep_offsets=sweep_offsets)
    n_extra = meta["n_extra"]
    tail0 = _tail_start(meta)
    silent = list(priors.values()) if meta["n_events"] == 0 else []

    ll = criterion(records, 0, meta=meta)
    single = laplace(ll, np.r_[base.CENTER, np.log10(5.0), tail0], meta=meta)
    if single_only:
        family, period = "single", 0
        scores = dict(single=float(ll(single[0])))
        mode, cov, success, shift = single
    else:
        initial = single[0][:8]
        mix = laplace(ll, np.r_[initial, np.log10([1.3, 20.0]), 0.5, tail0], meta=meta)
        start_sw = np.r_[initial, np.log10([2.0, 16.0]), tail0]
        period = max((400, 500, 600), key=lambda p: criterion(records, p, meta=meta)(start_sw))
        alternating = criterion(records, period, meta=meta)
        switch = laplace(alternating, start_sw, meta=meta)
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
    anchors = [] if silent else [laplace(ll, mode, a, pin_idx=4, pin_sd=0.10, meta=meta) for a in np.geomspace(11.0, 450.0, 8)]
    fast_anchors = (
        [laplace(ll, mode, tf, pin_idx=8, pin_sd=0.10, meta=meta) for tf in v17._FAST_ANCHORS_MS]
        if family == "mixture" else []
    )
    # When wide post-spike masks leave reset_mv weakly identified (posterior SD > 1.5 mV),
    # add 3 linear reset-voltage ridge anchors so (reset, A, tau_a) trade-offs stay covered across all arms.
    reset_anchors = (
        [laplace(ll, mode, rv, pin_idx=7, pin_sd=2.8, meta=meta) for rv in _RESET_ANCHORS_MV]
        if (not silent and float(cov[7, 7]) > _RESET_SD_TRIGGER ** 2) else []
    )
    wide = []
    groups_w = [g for g in (
        (anchors, 0.55 if (fast_anchors or reset_anchors) else 1.0),
        (fast_anchors, 0.25 if reset_anchors else 0.45),
        (reset_anchors, 0.25 if fast_anchors else 0.45),
    ) if g[0]]
    if groups_w:
        w_sum = sum(wt for _, wt in groups_w)
        for grp, wt in groups_w:
            share = (wt / w_sum) / len(grp)
            wide += [(share, m + sh, c) for m, c, _, sh in grp]

    components = [(1.0, mode + shift, cov), (0.25, mode, cov * 4.0)] + wide
    diagnostics = dict(
        family=family,
        period=period,
        profile=scores,
        silent=bool(silent),
        n_events=meta["n_events"],
        mode=mode.tolist(),
        optimizer_success=success,
        pilot=[],
        final_n=n,
        anchors_successful=sum(int(a[2]) for a in anchors),
        fast_anchors_successful=sum(int(a[2]) for a in fast_anchors),
        reset_anchors_successful=sum(int(a[2]) for a in reset_anchors),
        measurement_model=dict(
            sd_hat=meta["sd_hat"],
            rho_hat=meta["rho_hat"],
            extra_rho=meta["extra_rho"],
            se_log_sd=meta["se_log_sd"],
            se_rho=meta["se_rho"],
            use_th=meta["use_th"],
            use_drift=meta["use_drift"],
            use_disc=meta["use_disc"],
            tail_names=list(meta["tail_names"]),
        ),
    )

    gap_floor = (
        float(max(r.voltage_mv[r.usable].max() for r in records) - mode[2] - 2.0)
        if silent else None
    )
    arm_share = 0.55 if len(priors) > 5 else 0.50
    mode_share = 0.12 if len(priors) > 5 else 0.15
    wide_share = 0.28 if len(priors) > 5 else 0.30
    cov_infl = 1.25 if reset_anchors else 1.15
    for size in (1024, 2048):
        z, logq = sample(components, size, pilot_rng, silent, meta, gap_floor=gap_floor)
        logratio = np.array([ll(row) for row in z]) - logq
        components = [(mode_share, mode + shift, cov), (0.05, mode, cov * 4.0)] + [(wide_share * p, m, c) for p, m, c in wide]
        phase = {}
        for name, prior in priors.items():
            lw = base.prior_logpdf(z[:, :-n_extra], prior) + logratio
            phase[name] = F.ess(lw)
            mu, c = location_cov(z, lw, meta)
            components.append((arm_share / len(priors), mu, c * cov_infl))
        diagnostics["pilot"].append(phase)

    z, logq = sample(components, n, final_rng, silent, meta, gap_floor=gap_floor)
    logratio = np.array([ll(row) for row in z]) - logq
    diagnostics["in_support"] = len(z)
    results = {}
    diagnostics["block_sd"] = {}
    diagnostics["rho"] = {}
    diagnostics["thresh_sd"] = {}
    diagnostics["beta"] = {}
    diagnostics["disc_mv"] = {}

    arm_lw = {name: base.prior_logpdf(z[:, :-n_extra], prior) + logratio for name, prior in priors.items()}
    for lw in arm_lw.values():
        if not np.isfinite(lw).all():
            raise ValueError("Nonfinite weights")
    arm_eff = {name: F.ess(lw) for name, lw in arm_lw.items()}
    arm_ok = {name: e >= 200.0 for name, e in arm_eff.items()}
    diagnostics["sampler"] = "is"
    diagnostics["is_ess"] = dict(arm_eff)
    run_smc = smc_mode == "always" or (smc_mode == "fallback" and not all(arm_ok.values()))
    if run_smc and not silent:
        z, smc_diag = smc(ll, components, priors, meta, int(np.random.SeedSequence(seed).generate_state(1)[0]) + 1,
                          n=smc_n, replicas=smc_replicas)
        diagnostics["sampler"] = "smc"
        diagnostics["smc"] = smc_diag
        lref = reference_logprior(z[:, :-n_extra], priors)
        arm_lw = {name: base.prior_logpdf(z[:, :-n_extra], prior) - lref for name, prior in priors.items()}
        gate = smc_diag["reached_beta_1"]
        arm_eff, arm_ok = {}, {}
        for name, lw in arm_lw.items():
            if not np.isfinite(lw).all():
                raise ValueError("Nonfinite SMC arm weights")
            arm_eff[name] = F.ess(lw) * smc_diag["mixing_ess"] / smc_diag["n_total"]
            arm_ok[name] = bool(gate and arm_eff[name] >= 200.0)
        diagnostics["in_support"] = len(z)
    elif run_smc:
        diagnostics["sampler"] = "is (silent: SMC fallback not defined)"

    tail_map = {tname: z.shape[1] - n_extra + k for k, tname in enumerate(meta["tail_names"])}
    beta_col = z[:, tail_map["beta"]].copy() if meta["use_drift"] else None

    for name, prior in priors.items():
        lw = arm_lw[name]
        eff = arm_eff[name]
        res = F.PMCResult(z[:, :-n_extra], lw, eff, 1, bool(arm_ok[name]))
        if res.converged:
            w = res.weights
            sd_vals = meta["sd_hat"] * np.exp(z[:, tail_map["log_sd"]])
            diagnostics["block_sd"][name] = _weighted_summary(sd_vals, w)
            if meta["extra_rho"]:
                diagnostics["rho"][name] = _weighted_summary(z[:, tail_map["rho"]], w)
            if meta["use_th"]:
                diagnostics["thresh_sd"][name] = _weighted_summary(10.0 ** z[:, tail_map["log_th"]], w)
            if meta["use_drift"]:
                diagnostics["beta"][name] = _weighted_summary(beta_col, w)
            if meta["use_disc"]:
                diagnostics["disc_mv"][name] = _weighted_summary(10.0 ** z[:, tail_map["log_disc"]], w)
        if beta_col is not None:
            res.beta_particles = beta_col
        if meta["use_th"]:
            res.thresh_particles = 10.0 ** z[:, tail_map["log_th"]]
        if meta.get("use_off"):
            res.offset_tau_particles = 10.0 ** z[:, tail_map["log_tau_off"]]
        results[name] = res
    return results, diagnostics


# ---------------------------------------------------------------------------
# Development option (v2.1 choice 3, not adopted): forecasts with threshold jitter
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def count_kernel_jitter(current, normal, initial_noise, rho, scale, v, dt, rest, resistance,
                        threshold, reset, refractory, increment, decay, adapt, lead, width, out,
                        thresh_sd, jitter):
    """src/e0b_v12.count_kernel with a threshold redrawn after every spike from N(threshold, thresh_sd^2),
    the generative counterpart of the Gaussian threshold-crossing term in the likelihood.
    thresh_sd = 0 reproduces count_kernel exactly."""
    a, until, eta = 0.0, -np.inf, initial_noise
    j = 0
    th = threshold + thresh_sd * jitter[0]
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
        if v >= th:
            v = reset
            a += increment
            until = (k + 1) * dt + refractory
            offset = k + 1 - lead
            if offset >= 0:
                out[min(offset // width, out.size - 1)] += 1
            j = (j + 1) % jitter.size
            th = threshold + thresh_sd * jitter[j]


def forecast_jitter(draws, thresh_mv, template, seed_value, family, period):
    """scripts/e0b_v16_validation.forecast with per-particle threshold jitter (thresh_mv, in mV).

    Uses the same noise streams as forecast (identical seeds), plus an independent jitter stream, so
    hard-threshold and jittered forecasts of the same draws differ only through the threshold."""
    from scripts import e0b_v13_validation as R
    current, start, bins, _ = template
    cur = current[start - 10000:start + 200 * bins] - 5e-12
    out = np.zeros((len(draws), bins), dtype=np.int64)
    normals = np.empty(len(cur))
    for j, zz in enumerate(draws):
        rho = np.exp(-0.1 / (10 ** zz[8] if len(zz) == 9 else 5.0))
        p, sigma = F.to_model_parameters(zz[:7], reset_offset_mv=zz[7])
        v = min(p.rest_v + p.resistance_ohm * cur[0], p.threshold_v - 1e-4)
        rng = np.random.default_rng(R.seed(seed_value, j))
        rng.standard_normal(out=normals)
        initial = sigma * rng.standard_normal()
        if family != "single":
            normals[0] = initial / sigma if sigma else 0.0
            extra = rng.standard_normal(len(cur))
            if len(zz) == 8:
                old.template_noise(normals, extra, family == "switching", start - 10000)
            else:
                ref.process_noise(normals, extra, zz, period, start - 10000)
            initial, rho = sigma * normals[0], 0.0
        jitter = np.random.default_rng(R.seed(seed_value, j, "threshold_jitter")).standard_normal(4096)
        count_kernel_jitter(cur, normals, initial, rho, sigma * np.sqrt(1 - rho * rho),
                            v, 0.0001, p.rest_v, p.resistance_ohm, p.threshold_v, p.reset_v, p.refractory_s,
                            p.adaptation_increment_a, np.exp(-0.0001 / p.tau_m_s), np.exp(-0.0001 / p.tau_a_s),
                            10000, 200, out[j], float(thresh_mv[j]) * 1e-3, jitter)
    return out
