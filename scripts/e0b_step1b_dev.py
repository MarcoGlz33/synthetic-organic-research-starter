"""E0b fitting spec v2.0, Step 1b: real-recording engineering check on development cell 469803127.

Not a cohort cell; every sweep used here was already inspected in E0a, so nothing is blind and
nothing here bears on prior transfer. It checks that the adopted v2.0 pipeline (src/e0b_v18.py)
runs on a real Allen NWB-1 recording:

  1. adapter: native-rate src/spikes.py detection, stimulus + bias current and voltage boxcar-averaged
     to 10 kHz, 1 kHz block observations, -3..+X ms post-spike masks (spec v2.0 section 3);
  2. recording noise: d2 estimates (raw_sd, rho, block_sd) per sweep, and a Welch PSD slope of the
     pre-stimulus baseline at 300-3000 Hz as a coarse white vs 1/f check;
  3. fits: v18.estimate at N = 16,384 with arms W and W_weak (no source cells exist here, so no S),
     budgets k = 1 (sweep 55) and k = 2 (55, 57), masks 50 ms (primary) and 100 ms, and D1 at k = 2;
  4. prediction: held-out Noise 2 sweeps 56, 58, 60 scored by 20 ms CRPS against B0 and B2,
     with predicted vs observed spike counts; k = 0 forecasts from each prior alone.

Deviation (logged in DECISIONS.md): this file's NWB starting_time values are rounded to 256 s steps
(sweeps 55-57 read 1024 s, 58-61 read 1280 s), so D1 uses recording order as its clock: t = sweep
number - 55, in units of one sweep step (the v1.8 synthetic clock was t_cal = (0, 2), t_pred = (1, 3)).

Usage: python -B scripts/e0b_step1b_dev.py [smoke|full]. Writes results/e0b_step1b_dev[_smoke].json.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import e0b_v16_validation as v16v  # noqa: E402
from src import e0b_fit as F, e0b_v13 as base, e0b_v17 as v17, e0b_v18 as v18, e0b_v21 as v21  # noqa: E402
from src.e0b import score_target  # noqa: E402
from src.nwb1 import read_sweep, read_sweep_settings  # noqa: E402
from src.spikes import detect_spikes  # noqa: E402
from src.stimulus import noise_layout  # noqa: E402

PATH = ROOT / "data/dev_469803127.nwb"
SPECIMEN = 469803127
NOISE1, NOISE2 = (55, 57), (56, 58, 60)
RATE = 10_000.0
MASK_BEFORE = 0.003
MASKS_MS = (50, 100)
N_FINAL = 16384
FORECAST = 200
NS = "step1b-469803127"
# Pipeline: "v18" (adopted v2.0), "v21disc" (v2.1 attempt 1, discrepancy term) or "v21" (v2.1 candidate:
# widened noise bounds + tempered SMC fallback). Set by argv[2]; SMC particles per replica by E0B_STEP1B_SMC_N.
MODEL = os.environ.get("E0B_STEP1B_MODEL", "v18")
# SMC particles per replica: the v2.1 default unless overridden for a smoke run (the 16 Dec Step 1b v2.1 run used 4,096).
SMC_N = int(os.environ.get("E0B_STEP1B_SMC_N", str(v21._SMC_N)))

_CACHE = {}


def seed(*parts):
    return F.seed_for(NS, *parts)


def load(n):
    """One sweep at 10 kHz from t = 0 to the scored stop, plus native-rate spike times."""
    if n in _CACHE:
        return _CACHE[n]
    s = read_sweep(PATH, n, SPECIMEN)
    fs = s.sampling_rate_hz
    factor = int(round(fs / RATE))
    lay = noise_layout(s.current_a, fs)
    if lay.scored_start % factor or lay.scored_stop % (factor * 10):
        raise ValueError("scored interval does not align with 10 kHz / 1 kHz blocks")
    stop = lay.scored_stop
    cur = s.total_current_a[:stop].reshape(-1, factor).mean(1)
    mv = (s.voltage_v[:stop] * 1e3).reshape(-1, factor).mean(1)
    det = detect_spikes(s.voltage_v[:stop], fs)
    t_sp = det.threshold_index / fs
    edges, segments = lay.bins(0.020)
    counts = np.histogram(det.threshold_index, edges)[0]
    start10 = lay.scored_start // factor
    # Baseline from 0.1 s after the test pulse to 10 ms before the first noise epoch (bias current only).
    base_lo, base_stop = lay.test_pulse[1] // factor + 1000, start10 - 100
    out = dict(cur_a=cur, mv=mv, t_sp=t_sp, counts=counts, segments=segments, start10=start10,
               n_bins=len(counts), bias_a=s.bias_current_a, base_mv=mv[base_lo:base_stop] if base_stop - base_lo > 2048 else None,
               fs=fs, n_spikes_scored=int(counts.sum()), n_spikes_total=int(len(t_sp)))
    _CACHE[n] = out
    return out


def recording(n, mask_ms):
    d = load(n)
    noise = v17.estimate_recording_noise(d["mv"])
    events = np.clip(np.rint(d["t_sp"] * RATE).astype(int) - 1, 0, len(d["cur_a"]) - 1)
    flags = np.zeros(len(d["cur_a"]), bool)
    flags[events] = True
    y = d["mv"].reshape(-1, 10).mean(1)
    keep = F.spike_mask_1khz(d["t_sp"], len(y), before=MASK_BEFORE, after=mask_ms / 1000.0)
    rec = base.Recording(d["cur_a"] * 1e12, y, flags, keep, noise["block_sd"])
    rec.measurement_rho = noise["rho"]
    rec.se_log_sd = noise["se_log_sd"]
    rec.se_rho = noise["se_rho"]
    return rec, noise, float(1.0 - keep.mean())


def template(n):
    d = load(n)
    # v16v.forecast subtracts the synthetic -5 pA convention; add it back so the real drive is exact.
    return d["cur_a"] + 5e-12, d["start10"], d["n_bins"], d["segments"]


def priors():
    return {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()}


def psd_check(n):
    d = load(n)
    if d["base_mv"] is None:
        return None
    x = d["base_mv"] - d["base_mv"].mean()
    f, p = welch(x, fs=RATE, nperseg=2048)
    sel = (f >= 300) & (f <= 3000)
    slope = float(np.polyfit(np.log10(f[sel]), np.log10(p[sel]), 1)[0])
    return dict(baseline_s=len(x) / RATE, slope_300_3000hz=slope, sd_mv=float(x.std()))


def score_draws(draws, betas, family, period, calib_counts, tag):
    rows = []
    for n in NOISE2:
        d = load(n)
        dd = draws
        if betas is not None:
            dd = draws.copy()
            dd[:, 3] = np.clip(dd[:, 3] + betas * (n - NOISE1[0]), 2.0, 80.0)
        ens = v16v.forecast(dd, template(n), seed(tag, "prediction", n), family, period)
        r = score_target(ens, d["counts"], d["segments"], calibration_counts=calib_counts)
        r["predicted_spikes"] = float(ens.sum(1).mean())
        r["predicted_spikes_90"] = np.percentile(ens.sum(1), [5, 95]).tolist()
        r["sweep"] = n
        rows.append(r)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    mean["observed_spikes"] = float(np.mean([r["observed_spikes"] for r in rows]))
    return dict(sweeps=rows, mean=mean)


def physical(z):
    return dict(tau_m_ms=10 ** z[0], r_mohm=10 ** z[1], e_l_mv=z[2], gap_mv=z[3], tau_a_ms=10 ** z[4],
                a_pa=z[5], sigma_pa=z[6], reset_minus_el_mv=z[7])


def fit_job(k, mask_ms, d1, n_final):
    t0 = time.perf_counter()
    tag = (k, mask_ms, "D1" if d1 else "D0")
    recs = [recording(n, mask_ms)[0] for n in NOISE1[:k]]
    drift_times = tuple(float(n - NOISE1[0]) for n in NOISE1[:k]) if d1 else None
    if MODEL == "v21disc":  # v2.1 attempt 1 (rejected): v1.8 sampler and bounds plus the discrepancy term
        fits, diag = v21.estimate(recs, priors(), seed(*tag, "fit"), n_final, infer_rho=True, infer_thresh=True,
                                  drift_times=drift_times, discrepancy=True, wide_noise=False, smc_mode="off")
    elif MODEL == "v21":  # v2.1 candidate: widened noise bounds + tempered SMC fallback
        fits, diag = v21.estimate(recs, priors(), seed(*tag, "fit"), n_final, infer_rho=True, infer_thresh=True,
                                  drift_times=drift_times, smc_n=SMC_N)
    else:
        fits, diag = v18.estimate(recs, priors(), seed(*tag, "fit"), n_final, infer_rho=True,
                                  infer_thresh=True, drift_times=drift_times)
    calib = np.stack([load(n)["counts"] for n in NOISE1[:k]])
    arms = {}
    for name, res in fits.items():
        arm = dict(ess=float(res.ess), converged=bool(res.converged), max_weight=float(res.weights.max()))
        if res.converged:
            w, x = res.weights, res.particles
            mu = w @ x
            arm["posterior_mean"] = physical(mu)
            arm["posterior_sd_z"] = np.sqrt(w @ ((x - mu) ** 2)).tolist()
            if x.shape[1] > 8:
                arm["noise_coords_mean"] = mu[8:].tolist()
            idx = np.random.default_rng(seed(*tag, name, "resample")).choice(len(x), FORECAST, p=w)
            betas = res.beta_particles[idx] if d1 and hasattr(res, "beta_particles") else None
            arm["prediction"] = score_draws(x[idx], betas, diag["family"], diag["period"], calib, (*tag, name))
        arms[name] = arm
    diag = json.loads(json.dumps(diag, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    diag.pop("pilot", None)
    secs = time.perf_counter() - t0
    print("fit", tag, "ESS", {a: round(v["ess"]) for a, v in arms.items()}, diag["family"], round(secs), "s",
          flush=True)
    return dict(budget=k, mask_ms=mask_ms, drift="D1" if d1 else "D0",
                drift_clock="sweep number - 55" if d1 else None, diagnostics=diag, arms=arms, seconds=secs)


def prior_job():
    out = {}
    for name, prior in priors().items():
        draws = v18.prior_sample(prior, FORECAST, np.random.default_rng(seed(0, name, "prior")))
        out[name] = score_draws(draws, None, "single", 0, None, (0, name))
    print("k=0 done", flush=True)
    return out


def adapter_report():
    rows = {}
    for n in NOISE1 + NOISE2:
        d = load(n)
        row = dict(bias_pa=d["bias_a"] * 1e12, spikes_scored=d["n_spikes_scored"], spikes_total=d["n_spikes_total"],
                   samples_10khz=len(d["cur_a"]), scored_start_10khz=d["start10"], n_bins=d["n_bins"],
                   starting_time_s_nwb=read_sweep_settings(PATH, n, SPECIMEN).starting_time_s,
                   psd=psd_check(n))
        if n in NOISE1:
            for m in MASKS_MS:
                rec, noise, masked = recording(n, m)
                row[f"mask_{m}ms"] = dict(masked_fraction=masked, events=int(rec.events.sum()))
                row["d2"] = {a: float(b) for a, b in noise.items()}
            # Spike times survive the 10 kHz adapter: 10 kHz detection against native detection.
            d10 = detect_spikes(d["mv"] * 1e-3, RATE, smoothing_s=2e-4)
            row["spikes_10khz_detector"] = int(len(d10.threshold_index))
            m = min(len(d10.threshold_index), len(d["t_sp"]))
            if len(d10.threshold_index) == len(d["t_sp"]):
                row["spike_time_mae_ms"] = float(np.mean(np.abs(d10.threshold_index / RATE - d["t_sp"])) * 1e3)
            row["spike_count_matched"] = len(d10.threshold_index) == len(d["t_sp"]) and m > 0
        rows[str(n)] = row
    return rows


def main(mode):
    t0 = time.perf_counter()
    smoke = mode == "smoke"
    n_final = 2048 if smoke else N_FINAL
    jobs = [(1, 50, False)] if smoke else [(1, 50, False), (1, 100, False), (2, 50, False), (2, 100, False),
                                           (2, 50, True), (2, 100, True)]
    out = dict(status="v2.0 Step 1b on development cell 469803127; engineering check only; not blind; "
                      "no cohort file opened; arms W and W_weak only (no source cells)",
               spec="experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0.md", model=MODEL, mode=mode,
               n_final=n_final,
               calibration=list(NOISE1), held_out=list(NOISE2), adapter=adapter_report())
    print(json.dumps({k: {a: b for a, b in v.items() if a in ("spikes_scored", "d2", "psd", "spike_count_matched")}
                      for k, v in out["adapter"].items()}, default=str)[:3000], flush=True)
    with ProcessPoolExecutor(max_workers=min(len(jobs) + 1, 8)) as ex:
        pj = None if smoke else ex.submit(prior_job)
        futs = [ex.submit(fit_job, k, m, d1, n_final) for k, m, d1 in jobs]
        out["fits"] = [f.result() for f in futs]
        out["budget_0"] = pj.result() if pj else None
    out["elapsed_s"] = time.perf_counter() - t0
    suffix = ("" if MODEL == "v18" else "_" + MODEL) + os.environ.get("E0B_STEP1B_SUFFIX", "")
    path = ROOT / "results" / (f"e0b_step1b_dev{suffix}_smoke.json" if smoke else f"e0b_step1b_dev{suffix}.json")
    path.write_text(json.dumps(out, indent=1, allow_nan=True, default=str) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name, "elapsed", round(out["elapsed_s"]), "s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        os.environ["E0B_STEP1B_MODEL"] = MODEL = sys.argv[2]  # workers inherit it through the environment
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
