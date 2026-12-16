"""E0b v1.8 synthetic realism validation:
  Suite 1: Weak-prior geometry (W vs W_weak) & cross-population mismatch (S_cross)
           across 6 diverse cortical population archetypes under silence & fixed-input repeats.
  Suite 2: Biophysical model mismatch surrogate transfer (AdEx+AP, GLIF dynamic threshold,
           C2 escape soft spiking) at sparse (1-5 spikes) and full strength, comparing
           5 ms vs 50 ms biological masking and fixed 0.25 mV vs adaptive thresh_sd.
  Suite 3: Non-stationary session excitability drift (zero_drift, drift_linear, drift_decel)
           comparing frozen noise_process.md D0 vs D1 linear threshold drift at k=2.
  Suite 4: v1.7 measurement-noise calibration parity check (correlated_mix).
Strictly synthetic. No real recordings, NWB readers, or cohort data are accessed.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import e0b_synthetic_check as C
from scripts import e0b_v13_validation as R
from scripts import e0b_v15_validation as v15v
from scripts import e0b_v16_validation as v16v
from scripts import e0b_v17_validation as v17v
from src import e0b_fit as F, e0b_v13 as M, e0b_v14 as V, e0b_v15 as A, e0b_v16 as B, e0b_v17 as v17, e0b_v18 as v18

DEV = "v18-dev"
CONFIRM = "v18-confirm-01"
N = 16384

# Six fresh population archetypes: (name, gap_mv, a_pa, tau_a_ms, cross_partner_idx, stim_scale)
ARCHETYPES = (
    ("base",        30.0,  40.0,  50.0, 4, 1.00),
    ("fast",        30.0,  80.0,  25.0, 2, 1.05),
    ("slow",        30.0,  20.0, 100.0, 1, 0.95),
    ("high_adapt",  24.0, 130.0,  40.0, 5, 0.95),
    ("high_thresh", 35.0,  50.0,  70.0, 0, 1.25),
    ("excitable",   23.0,  25.0,  80.0, 3, 0.80),
)

# Interleaved E0b sweep clock in minutes: Noise 1 cal at (0, 2), Noise 2 pred at (1, 3)
T_CAL = (0.0, 2.0)
T_PRED = (1.0, 3.0)

# Matched source pipelines: name -> (bio_kind, detector, mask_before, mask_after, infer_thresh)
SOURCE_MODES = {
    "lif":          ("lif",         "lif", 0.001, 0.005, True),
    "lif_fixed":    ("lif",         "lif", 0.001, 0.005, False),
    "adex_m50":     ("adex_ap",     "ap",  0.003, 0.050, True),
    "adex_m5":      ("adex_ap",     "ap",  0.003, 0.005, True),
    "glif_m50":     ("glif_thresh", "lif", 0.003, 0.050, True),
    "glif_m5":      ("glif_thresh", "lif", 0.001, 0.005, True),
    "escape_adapt": ("escape_soft", "lif", 0.001, 0.005, True),
    "escape_fixed": ("escape_soft", "lif", 0.001, 0.005, False),
}

REPEATS = ("near0", "near1", "near2")

# Target condition specs:
# (cond_name, source_mode, bio_kind, level_mode, drift_kind, cov_kind, rho)
CONDITION_SPECS = (
    # Suite 1: Prior geometry & scarcity (LIF)
    ("quarter",             "lif",          "lif",         "quarter",  "none",   "continuous", 0.0),
    ("near0",               "lif",          "lif",         "near0",    "none",   "continuous", 0.0),
    ("near1",               "lif",          "lif",         "near1",    "none",   "continuous", 0.0),
    ("near2",               "lif",          "lif",         "near2",    "none",   "continuous", 0.0),
    ("continuous",          "lif",          "lif",         "full",     "zero",   "continuous", 0.0),
    ("continuous_fixed",    "lif_fixed",    "lif",         "full",     "none",   "continuous", 0.0),
    # Suite 2: Biophysical mismatch surrogate transfer
    ("adex_sparse",         "adex_m50",     "adex_ap",     "sparse",   "none",   "continuous", 0.0),
    ("adex_full",           "adex_m50",     "adex_ap",     "full",     "none",   "continuous", 0.0),
    ("adex_full_m5",        "adex_m5",      "adex_ap",     "full",     "none",   "continuous", 0.0),
    ("glif_sparse",         "glif_m50",     "glif_thresh", "sparse",   "none",   "continuous", 0.0),
    ("glif_full",           "glif_m50",     "glif_thresh", "full",     "none",   "continuous", 0.0),
    ("glif_full_m5",        "glif_m5",      "glif_thresh", "full",     "none",   "continuous", 0.0),
    ("escape_sparse",       "escape_adapt", "escape_soft", "sparse",   "none",   "continuous", 0.0),
    ("escape_sparse_fixed", "escape_fixed", "escape_soft", "sparse",   "none",   "continuous", 0.0),
    ("escape_full",         "escape_adapt", "escape_soft", "full",     "none",   "continuous", 0.0),
    ("escape_full_fixed",   "escape_fixed", "escape_soft", "full",     "none",   "continuous", 0.0),
    # Suite 3: Non-stationary session excitability drift (D0 vs D1)
    ("drift_linear",        "lif",          "lif",         "full",     "linear", "continuous", 0.0),
    ("drift_decel",         "lif",          "lif",         "full",     "decel",  "continuous", 0.0),
    # Suite 4: Measurement-noise calibration parity (correlated mixture)
    ("correlated_mix",      "lif",          "lif",         "full",     "none",   "random_mix", 0.65),
)
COND_BY_NAME = {row[0]: row for row in CONDITION_SPECS}
DRIFT_CONDITIONS = ("continuous", "drift_linear", "drift_decel")


def stimuli(ns, i):
    scale = ARCHETYPES[i][5]
    out = []
    for k in range(2):
        cur, start, nb, seg = R.D.template(R.seed(ns, i, "input", k), 1.0)
        out.append((cur * scale, start, nb, seg))
    return out


def parameters(key):
    ns, i, role, j = key
    _, gap_c, a_c, tau_c, _, _ = ARCHETYPES[i]
    rng = np.random.default_rng(R.seed(*key, "cell"))
    z = C.draw_population(1, np.random.default_rng(R.seed(*key, "params")))[0]
    z[3] += (gap_c - 30.0)
    z[4] += np.log10(tau_c / 50.0)
    z[5] *= a_c / 40.0
    z = np.clip(z, F.SPACE.lo + 1e-6, F.SPACE.hi - 1e-6)
    return np.r_[z, rng.uniform(-3.0, 3.0)], float(rng.uniform(2.5, 11.5)), float(rng.uniform(0.20, 0.69))


def covariance(key, cov_kind):
    if cov_kind == "random_mix":
        rng = np.random.default_rng(R.seed(*key, "process"))
        return (float(rng.uniform(0.75, 2.3)), float(rng.uniform(13.0, 29.0)), float(rng.uniform(0.30, 0.72)))
    return (parameters(key)[1],)


def bio_extras(key, bio_kind):
    """Cell-specific biophysical nuisance parameters (deterministic from cell identity)."""
    if bio_kind == "adex_ap":
        rng = np.random.default_rng(R.seed(*key, "adex_cell"))
        return dict(
            delta_t=float(rng.uniform(0.0018, 0.0026)),
            tau_f=float(rng.uniform(0.009, 0.015)),
            a_fast=float(rng.uniform(45e-12, 85e-12)),
        )
    if bio_kind == "glif_thresh":
        rng = np.random.default_rng(R.seed(*key, "glif_cell"))
        return dict(
            d_th=float(rng.uniform(0.0035, 0.0065)),
            tau_th=float(rng.uniform(0.050, 0.110)),
            g_sub=float(rng.uniform(0.06, 0.14)),
            tau_sub=0.060,
            cur_frac=0.45,
        )
    if bio_kind == "escape_soft":
        rng = np.random.default_rng(R.seed(*key, "esc_cell"))
        return dict(delta_v=float(rng.uniform(0.0012, 0.0020)), rho0=200.0)
    return {}


def drift_profile(key, drift_kind):
    """Return (shift_fn(t_min), meta_dict) for non-stationary session drift."""
    if drift_kind in ("none", "zero"):
        return (lambda t: 0.0), dict(kind=drift_kind, true_beta=0.0, dmax=0.0, tau_d=0.0)
    rng = np.random.default_rng(R.seed(*key, "drift", drift_kind))
    if drift_kind == "linear":
        beta = float(rng.uniform(0.8, 1.8))
        return (lambda t, b=beta: b * t), dict(kind="linear", true_beta=beta, dmax=0.0, tau_d=0.0)
    if drift_kind == "decel":
        dmax = float(rng.uniform(3.0, 5.5))
        tau_d = float(rng.uniform(1.0, 1.6))
        fn = lambda t, dm=dmax, td=tau_d: dm * (1.0 - np.exp(-t / td))
        secant = float((fn(T_CAL[1]) - fn(T_CAL[0])) / (T_CAL[1] - T_CAL[0]))
        return fn, dict(kind="decel", true_beta=secant, dmax=dmax, tau_d=tau_d,
                        shifts_cal=[float(fn(t)) for t in T_CAL], shifts_pred=[float(fn(t)) for t in T_PRED])
    raise ValueError(f"Unknown drift_kind {drift_kind!r}")


def _simulate_bio(bio_kind, key, z, drive, cur0, seed_dyn):
    p, _ = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
    v0 = min(p.rest_v + p.resistance_ohm * cur0, p.threshold_v - 1e-4)
    ex = bio_extras(key, bio_kind)
    if bio_kind == "lif":
        path = R.simulate_stochastic_lif(
            drive, 0.0001, p, R.CurrentNoise(0.0, 0.005),
            np.random.default_rng(seed_dyn), initial_v=v0,
        )
        sp_idx = np.rint(path.spike_times_s * 1e4).astype(int) - 1
        return path.voltage_v[1:] * 1000.0, sp_idx
    if bio_kind == "adex_ap":
        dt_e = ex["delta_t"]
        volt, sp = v18.sim_adex_ap(
            drive, 0.0001, p.tau_m_s, p.resistance_ohm, p.rest_v,
            p.threshold_v - 1.5 * dt_e, p.reset_v, dt_e,
            p.tau_a_s, p.adaptation_increment_a, ex["tau_f"], ex["a_fast"], v0,
        )
        return volt[1:] * 1000.0, sp
    if bio_kind == "glif_thresh":
        volt, sp = v18.sim_glif_thresh(
            drive, 0.0001, p.tau_m_s, p.resistance_ohm, p.rest_v,
            p.threshold_v, p.reset_v, p.refractory_s,
            p.tau_a_s, ex["cur_frac"] * p.adaptation_increment_a,
            ex["tau_th"], ex["d_th"], ex["g_sub"], ex["tau_sub"], v0,
        )
        return volt[1:] * 1000.0, sp
    if bio_kind == "escape_soft":
        dv = ex["delta_v"]
        unifs = np.random.default_rng(seed_dyn).random(len(drive))
        volt, sp = v18.sim_escape_soft(
            drive, 0.0001, p.tau_m_s, p.resistance_ohm, p.rest_v,
            p.threshold_v + 1.8 * dv, p.reset_v, p.refractory_s,
            p.tau_a_s, p.adaptation_increment_a, dv, ex["rho0"], unifs, v0,
        )
        return volt[1:] * 1000.0, sp
    raise ValueError(f"Unknown bio_kind {bio_kind!r}")


def pilot(key, bio_kind):
    """Median of seven independently seeded spike-onset amplitudes for one target & bio_kind."""
    z, _, _ = parameters(key)
    _, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
    current = stimuli(*key[:2])[0][0]
    nt = covariance(key, "continuous")
    thresholds = []
    for rep in range(7):
        seed_p = R.seed(*key, "pilot", bio_kind, rep)
        noise = sigma * v16v.process(seed_p, len(current), "continuous", nt)

        def spikes_at(lvl):
            cur = lvl * current - 5e-12
            _, sp = _simulate_bio(bio_kind, key, z, cur + noise, cur[0], R.seed(*key, "pilot_dyn", bio_kind, rep))
            return len(sp) > 0

        lo, hi = 0.1, 1.6
        while hi < 6.4 and not spikes_at(hi):
            hi *= 2.0
        while lo > 0.01 and spikes_at(lo):
            lo *= 0.5
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if spikes_at(mid):
                hi = mid
            else:
                lo = mid
        thresholds.append(0.5 * (lo + hi))
    return float(np.median(thresholds)), [float(x) for x in thresholds]


def generate_sweep(key, bio_kind, cov_kind, rho, template, rep, calibration, *,
                   level=1.0, gap_shift_mv=0.0, detector="lif", mask_before=0.001, mask_after=0.005):
    z, _, raw_sd = parameters(key)
    z_eff = z.copy()
    if gap_shift_mv != 0.0:
        z_eff[3] = float(np.clip(z_eff[3] + gap_shift_mv, 5.0, 65.0))
    _, sigma = F.to_model_parameters(z_eff[:7], reset_offset_mv=z_eff[7])
    nt = covariance(key, cov_kind)
    cur = level * template[0] - 5e-12
    # Keep drive & dynamics seeds identical across masks/fixed-vs-adapt for exact matched comparisons!
    drive = cur + sigma * v16v.process(R.seed(*key, "drive", bio_kind, cov_kind, rep, calibration), len(cur), cov_kind, nt)
    volt_mv, actual = _simulate_bio(
        bio_kind, key, z_eff, drive, cur[0],
        R.seed(*key, "dynamics", bio_kind, cov_kind, rep, calibration),
    )
    if not calibration:
        edges = (template[1] + np.arange(template[2] + 1) * 200) * 0.0001
        return np.histogram((actual + 1) * 0.0001, edges)[0]

    rng = np.random.default_rng(R.seed(*key, "measurement", bio_kind, cov_kind, rep))
    severe = rho > 0.0
    e = rng.standard_normal(len(cur))
    if severe:
        e[1:] *= np.sqrt(1.0 - rho * rho)
        raw = volt_mv + raw_sd * lfilter([1.0], [1.0, -rho], e)
    else:
        raw = volt_mv + raw_sd * e

    if detector == "ap":
        supplied = actual  # AP detector ignores supplied labels and detects blindly from raw voltage
        rec, counts, est = v18.prepare(
            cur, raw, supplied, template, correct=True, detector="ap",
            mask_before=mask_before, mask_after=mask_after,
        )
        supplied_stats = V.detection_stats(actual, np.flatnonzero(rec.events))
    else:
        detected = actual[rng.random(len(actual)) >= (0.10 if severe else 0.03)]
        detected = detected + np.rint(rng.normal(0.0, 4.0 if severe else 2.0, len(detected))).astype(int)
        extra = rng.integers(0, len(cur), size=rng.poisson(1.5 if severe else 0.5))
        supplied = np.unique(np.clip(np.r_[detected, extra], 0, len(cur) - 1))
        rec, counts, est = v18.prepare(
            cur, raw, supplied, template, correct=True, detector="lif",
            mask_before=mask_before, mask_after=mask_after,
        )
        supplied_stats = V.detection_stats(actual, supplied)

    observed_bins = (len(cur) - template[1]) // 200
    truth_sd = raw_sd * np.sqrt((10.0 + 2.0 * sum((10 - l) * rho ** l for l in range(1, 10))) / 100.0)
    info = dict(
        bins=observed_bins,
        input_hash=hashlib.sha256(cur.tobytes()).hexdigest(),
        raw_sd=float(raw_sd),
        block_sd=float(truth_sd),
        rho=float(rho),
        gap_shift_mv=float(gap_shift_mv),
        estimate=est,
        peak_mv=float(rec.voltage_mv[rec.usable].max()),
        supplied=supplied_stats,
        used=V.detection_stats(actual, np.flatnonzero(rec.events)),
        masked=float(1.0 - rec.usable.mean()),
    )
    return rec, counts, info


def case(key, cond_name, pilot_levels):
    _, src_mode, bio_kind, lvl_mode, drift_kind, cov_kind, rho = COND_BY_NAME[cond_name]
    _, detector, mbef, maft, infer_thresh = SOURCE_MODES[src_mode]
    z, _, _ = parameters(key)
    cal, pred = stimuli(*key[:2])
    shift_fn, d_meta = drift_profile(key, drift_kind)

    if lvl_mode in REPEATS:
        rep0 = 10 + REPEATS.index(lvl_mode)
        lvl0 = pilot_levels[bio_kind]
    elif lvl_mode == "quarter":
        rep0, lvl0 = 0, 0.25
    elif lvl_mode == "sparse":
        rep0 = 0
        mult = 1.10 if bio_kind == "escape_soft" else 1.12
        lvl0 = mult * pilot_levels[bio_kind]
    else:
        rep0, lvl0 = 0, 1.0

    sw0 = generate_sweep(
        key, bio_kind, cov_kind, rho, cal, rep0, True,
        level=lvl0, gap_shift_mv=shift_fn(T_CAL[0]),
        detector=detector, mask_before=mbef, mask_after=maft,
    )
    sw1 = generate_sweep(
        key, bio_kind, cov_kind, rho, cal, 1, True,
        level=1.0, gap_shift_mv=shift_fn(T_CAL[1]),
        detector=detector, mask_before=mbef, mask_after=maft,
    )
    recs, counts, meta = zip(sw0, sw1)
    ys = np.stack([
        generate_sweep(
            key, bio_kind, cov_kind, rho, pred, r, False,
            level=1.0, gap_shift_mv=shift_fn(T_PRED[r]),
        )
        for r in range(2)
    ])
    return z, pred, recs, np.stack(counts), ys, meta, d_meta, float(lvl0), infer_thresh


def scores_with_drift(draws, beta_draws, template, key, observed, calib, b1, family, period, t_pred):
    """Score held-out sweeps, optionally shifting each particle's gap by beta_i * t_pred[rep]."""
    raw, rate_only = [], []
    for rep, (y, tp) in enumerate(zip(observed, t_pred)):
        if beta_draws is not None:
            d_eff = draws.copy()
            d_eff[:, 3] = np.clip(d_eff[:, 3] + beta_draws * tp, 2.0, 80.0)
        else:
            d_eff = draws
        ens = v16v.forecast(d_eff, template, R.seed(*key, "prediction", rep), family, period)
        for rows, pred_arr in ((raw, ens), (rate_only, R.segment_constant_rate(ens, template[3]))):
            row = R.score_target(pred_arr, y, template[3], calibration_counts=calib, population_rate=b1)
            row["predicted_spikes"] = float(ens.sum(1).mean())
            rows.append(row)
    return dict(sweeps=raw, rate_only=rate_only)


def draws_joint_from_fit(res, key):
    rng = np.random.default_rng(R.seed(*key, "resample"))
    idx = rng.choice(len(res.particles), R.FORECAST, p=res.weights)
    betas = res.beta_particles[idx] if hasattr(res, "beta_particles") else None
    return res.particles[idx], betas


def make_arms(src_fits, cross_prior=None):
    """Build all 7 arms: W, W_weak, S, (S_cross), S-, S+, Sx3."""
    s_prior, info = M.source_prior(src_fits)
    means = np.array([r.weights @ r.particles[:, :7] for r in src_fits])
    tau = np.std(means, axis=0)
    out = {
        "W": F.WeakPrior(),
        "W_weak": v18.WeakInformativePrior(),
        "S": s_prior,
    }
    if cross_prior is not None:
        out["S_cross"] = cross_prior
    out["S-"] = F.mismatched(s_prior, tau, shift_sd=2.0)
    s_plus = F.mismatched(s_prior, tau, shift_sd=-2.0)
    s_plus.name = "S+"
    out["S+"] = s_plus
    out["Sx3"] = F.widened(s_prior, factor=3.0)
    return out, info


def source_job(ns, i, j, src_mode, n):
    bio_kind, detector, mbef, maft, infer_thresh = SOURCE_MODES[src_mode]
    key = (ns, i, "source", j)
    z, _, _ = parameters(key)
    cal, pred = stimuli(ns, i)
    sw0 = generate_sweep(key, bio_kind, "continuous", 0.0, cal, 0, True,
                         detector=detector, mask_before=mbef, mask_after=maft)
    sw1 = generate_sweep(key, bio_kind, "continuous", 0.0, cal, 1, True,
                         detector=detector, mask_before=mbef, mask_after=maft)
    recs, counts, meta = zip(sw0, sw1)
    ys = np.stack([generate_sweep(key, bio_kind, "continuous", 0.0, pred, r, False) for r in range(2)])
    fits, diag = v18.estimate(
        recs, {"W": F.WeakPrior()}, R.seed(*key, "fit", src_mode), n,
        infer_rho=True, infer_thresh=infer_thresh, drift_times=None,
    )
    res = fits["W"]
    row = dict(
        cell=j,
        truth=z.tolist(),
        noise_truth=list(covariance(key, "continuous")),
        bio_extras=bio_extras(key, bio_kind),
        measurement=list(meta),
        diagnostics=diag,
        fit=v16v.summary(res, z),
    )
    if res.converged:
        draws, _ = draws_joint_from_fit(res, key)
        row["prediction"] = scores_with_drift(
            draws, None, pred, key, ys, np.stack(counts), None,
            diag["family"], diag["period"], T_PRED,
        )
    print("source", i, j, src_mode, round(res.ess), flush=True)
    return i, j, src_mode, row, res, ys


def target_job(ns, i, j, cond_name, priors, b1, n, pilot_levels):
    start = time.perf_counter()
    key = (ns, i, "target", j)
    z, temp, recs, counts, ys, meta, d_meta, lvl0, infer_thresh = case(key, cond_name, pilot_levels)
    _, src_mode, bio_kind, _, drift_kind, cov_kind, rho = COND_BY_NAME[cond_name]
    row = dict(
        panel=i,
        archetype=ARCHETYPES[i][0],
        cell=j,
        condition=cond_name,
        source_mode=src_mode,
        bio_kind=bio_kind,
        level=lvl0,
        truth=z.tolist(),
        noise_truth=list(covariance(key, cov_kind)),
        bio_extras=bio_extras(key, bio_kind),
        drift_truth=d_meta,
        outcome_hash=hashlib.sha256(ys.tobytes()).hexdigest(),
        measurement=list(meta),
        observed=ys.sum(1).tolist(),
        budgets={},
    )
    for k in (0, 1, 2):
        item = {"arms": {}}
        base_key = (*key, k)
        if k:
            fits, item["diagnostics"] = v18.estimate(
                recs[:k], priors, R.seed(*base_key, "fit", cond_name), n,
                infer_rho=True, infer_thresh=infer_thresh, drift_times=None,
            )
        calib = v16v.exposure_rates(counts[:k], meta[:k], temp[3]) if k else None
        for name, prior in priors.items():
            if k:
                fit = fits[name]
                arm = v16v.summary(fit, z)
                item["arms"][name] = arm
                if not fit.converged:
                    continue
                draws, _ = draws_joint_from_fit(fit, base_key)
            else:
                draws = v18.prior_sample(prior, R.FORECAST, np.random.default_rng(R.seed(*base_key, "prior")))
                arm = item["arms"][name] = {}
            arm["prediction"] = scores_with_drift(
                draws, None, temp, base_key, ys, calib, b1,
                item["diagnostics"]["family"] if k else "single",
                item["diagnostics"]["period"] if k else 0,
                T_PRED,
            )
        row["budgets"][str(k)] = item

    # Pre-registered D1 linear threshold drift sensitivity at k=2 on drift conditions (+ zero_drift null)
    if cond_name in DRIFT_CONDITIONS:
        base_key = (*key, 2)
        fits_d1, diag_d1 = v18.estimate(
            recs[:2], priors, R.seed(*base_key, "fit_d1", cond_name), n,
            infer_rho=True, infer_thresh=infer_thresh, drift_times=T_CAL,
        )
        calib = v16v.exposure_rates(counts[:2], meta[:2], temp[3])
        d1_item = {"diagnostics": diag_d1, "arms": {}}
        for name, prior in priors.items():
            fit = fits_d1[name]
            arm = v16v.summary(fit, z)
            d1_item["arms"][name] = arm
            if not fit.converged:
                continue
            draws, b_draws = draws_joint_from_fit(fit, base_key)
            arm["prediction"] = scores_with_drift(
                draws, b_draws, temp, base_key, ys, calib, b1,
                diag_d1["family"], diag_d1["period"], T_PRED,
            )
        row["budgets"]["2_D1"] = d1_item

    row["seconds"] = time.perf_counter() - start
    min_ess = min(
        a["ess"]
        for bk, bval in row["budgets"].items()
        if bk != "0"
        for a in bval["arms"].values()
    )
    print("target", i, j, cond_name, round(row["seconds"]), round(min_ess), flush=True)
    return row


def guarded(task, args):
    try:
        return task(*args)
    except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print("failure", task.__name__, args[:4], str(exc), flush=True)
        return {"task": task.__name__, "key": list(args[:4]), "reason": str(exc)}


def run(mode):
    full = mode == "full"
    ns = CONFIRM if full else DEV
    # Smoke runs 2 partnered archetypes (0=base, 4=high_thresh) so S_cross is exercised too!
    groups = tuple(range(6)) if full else (0, 4)
    n = N if full else 4096
    path = ROOT / "results" / f"e0b_v18_{mode}.json"
    if full and path.exists():
        raise FileExistsError("Preserve first confirmation run")
    start = time.perf_counter()
    files = (
        __file__, v18.__file__, v17.__file__, B.__file__, A.__file__, V.__file__, M.__file__, F.__file__,
        v17v.__file__, v16v.__file__, v15v.__file__, R.__file__, R.D.__file__, C.__file__,
        ROOT / "src/spikes.py", ROOT / "src/e0b_v12.py", ROOT / "src/stochastic.py",
        ROOT / "src/e0b.py", ROOT / "src/scoring.py",
    )
    result = dict(
        namespace=ns,
        final_n=n,
        completed=False,
        groups=list(groups),
        archetypes=[dict(index=idx, name=a[0], gap_mv=a[1], a_pa=a[2], tau_a_ms=a[3],
                         cross_partner=a[4], stim_scale=a[5]) for idx, a in enumerate(ARCHETYPES)],
        panels={},
        targets=[],
        errors=[],
        hashes={
            Path(f).name: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files
        },
    )
    for i in groups:
        result["panels"][str(i)] = dict(
            index=i,
            name=ARCHETYPES[i][0],
            cross_partner=ARCHETYPES[i][4],
            sources={m: [] for m in SOURCE_MODES},
            inputs=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(ns, i)],
            learned={},
            pilots={},
        )

    store = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        # Step 1: Fit all 8 matched source pipelines across active groups
        src_futures = [
            pool.submit(guarded, source_job, (ns, i, j, m, n))
            for i in groups for m in SOURCE_MODES for j in range(8)
        ]
        src_done = 0
        for fut in as_completed(src_futures):
            out = fut.result()
            if isinstance(out, dict):
                result["errors"].append(out)
            else:
                i, j, m, row, res, ys = out
                store[(i, m, j)] = (res, ys)
                rows = result["panels"][str(i)]["sources"][m]
                rows.append(row)
                rows.sort(key=lambda r: r["cell"])
            src_done += 1
            if src_done % 16 == 0:
                R.write(path, result)
        R.write(path, result)

        # Step 2: Learn per-(group, source_mode) hierarchical priors S (blocking any incomplete set)
        s_priors = {}
        b1_map = {}
        for i in groups:
            for m in SOURCE_MODES:
                if not all((i, m, j) in store for j in range(8)):
                    continue
                fits, ys_list = zip(*(store[(i, m, j)] for j in range(8)))
                if not all(r.converged for r in fits):
                    continue
                s_prior, info = M.source_prior(fits)
                s_priors[(i, m)] = (fits, s_prior, info)
                b1_map[(i, m)] = R.segment_constant_rate(np.concatenate(ys_list), stimuli(ns, i)[1][3])
                result["panels"][str(i)]["learned"][m] = info

        # Step 3: Run independent pilot thresholds for each target x bio_kind
        bio_kinds = ("lif", "adex_ap", "glif_thresh", "escape_soft")
        pilot_futures = {
            pool.submit(pilot, (ns, i, "target", j), bk): (i, j, bk)
            for i in groups for j in range(3) for bk in bio_kinds
        }
        pilots = {(i, j): {} for i in groups for j in range(3)}
        for fut in as_completed(pilot_futures):
            i, j, bk = pilot_futures[fut]
            lvl, raw_th = fut.result()
            pilots[(i, j)][bk] = lvl
            result["panels"][str(i)]["pilots"].setdefault(str(j), {})[bk] = dict(level=lvl, thresholds=raw_th)
        R.write(path, result)

        # Step 4: Submit all target jobs with S_cross paired from cross_partner
        tgt_futures = []
        for i in groups:
            partner = ARCHETYPES[i][4]
            for cond_spec in CONDITION_SPECS:
                cond_name, src_mode = cond_spec[0], cond_spec[1]
                if (i, src_mode) not in s_priors:
                    continue
                fits_i, _, _ = s_priors[(i, src_mode)]
                cross_p = s_priors[(partner, src_mode)][1] if (partner, src_mode) in s_priors else None
                priors, _ = make_arms(fits_i, cross_prior=cross_p)
                b1 = b1_map[(i, src_mode)]
                for j in range(3):
                    tgt_futures.append(
                        pool.submit(guarded, target_job, (ns, i, j, cond_name, priors, b1, n, pilots[(i, j)]))
                    )
        tgt_done = 0
        for fut in as_completed(tgt_futures):
            out = fut.result()
            if isinstance(out, dict) and "task" in out:
                result["errors"].append(out)
            else:
                result["targets"].append(out)
            tgt_done += 1
            if tgt_done % 16 == 0:
                R.write(path, result)

    result["targets"].sort(key=lambda r: (r["panel"], r["cell"], r["condition"]))
    result["seconds"] = time.perf_counter() - start
    result["completed"] = True
    R.write(path, result)
    print("done", mode, round(result["seconds"]), "errors", len(result["errors"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "full"))
    run(parser.parse_args().mode)
