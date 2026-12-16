"""E0b v1.7 synthetic validation: near-threshold fixed-input repeated measures
and joint recording-noise uncertainty propagation. No real recordings or cohort data.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
from pathlib import Path
import sys
import time
import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import e0b_v13_validation as R
from scripts import e0b_v15_validation as old
from scripts import e0b_v16_validation as prev
from src import e0b_fit as F, e0b_v13 as M, e0b_v14 as V, e0b_v15 as A, e0b_v16 as B, e0b_v17 as joint

DEV = "v17-dev"
CONFIRM = "v17-confirm-01"
REPEATS = tuple(f"near{i}" for i in range(5))
REFERENCE = ("continuous", "random_mix", "offgrid", "correlated", "correlated_high", "correlated_mix")
CONDITIONS = (*REPEATS, "quarter", *REFERENCE, "variable_switch", "offgrid_switch", "gradual")
METHODS = ("joint",)
N = 16384

stimuli, parameters = prev.stimuli, prev.parameters
summary, scores = prev.summary, prev.scores


def covariance(key, condition):
    if condition == "correlated_high":
        return prev.covariance(key, "continuous")
    if condition == "correlated_mix":
        return prev.covariance(key, "random_mix")
    if condition == "offgrid_switch":
        rng = np.random.default_rng(R.seed(*key, "process"))
        return (float(rng.uniform(1.3, 2.8)), float(rng.uniform(13.0, 22.0)), int(rng.choice([320, 450, 700])))
    return prev.covariance(key, condition)


def _process_kind(condition):
    if condition == "correlated_high":
        return "continuous"
    if condition == "correlated_mix":
        return "random_mix"
    if condition == "offgrid_switch":
        return "variable_switch"
    return condition


def _measurement_rho(condition):
    if condition in ("correlated", "correlated_mix"):
        return 0.65
    if condition == "correlated_high":
        return 0.80
    return 0.0


def pilot(key):
    """Median of seven independently seeded spike-onset thresholds for one fixed waveform."""
    z, _, _ = parameters(key)
    p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
    current = stimuli(*key[:2])[0][0]
    times = covariance(key, "continuous")
    v0 = min(p.rest_v + p.resistance_ohm * (-5e-12), p.threshold_v - 1e-4)
    thresholds = []
    for rep in range(7):
        seed = R.seed(*key, "pilot", rep)
        noise = sigma * prev.process(seed, len(current), "continuous", times)

        def spikes_at(lvl):
            path = R.simulate_stochastic_lif(
                lvl * current - 5e-12 + noise, 0.0001, p,
                R.CurrentNoise(0.0, 0.005), np.random.default_rng(seed), initial_v=v0,
            )
            return len(path.spike_times_s) > 0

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


def generate_sweep(key, condition, template, rep, calibration, *, level=1.0, frontend="d2"):
    """Generate one synthetic sweep with identical dynamics/raw voltage across front ends."""
    z, _, raw_sd = parameters(key)
    p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
    pkind = _process_kind(condition)
    nt = covariance(key, condition)
    factor = level if (calibration and rep != 1) else 1.0
    if condition == "quarter" and calibration and rep == 0:
        factor = 0.25
    current = factor * template[0] - 5e-12
    drive = current + sigma * prev.process(R.seed(*key, "drive", rep, calibration), len(current), pkind, nt)
    path = R.simulate_stochastic_lif(
        drive, 0.0001, p, R.CurrentNoise(0.0, 0.005),
        np.random.default_rng(R.seed(*key, "dynamics", rep, calibration)),
        initial_v=min(p.rest_v + p.resistance_ohm * current[0], p.threshold_v - 1e-4),
    )
    if not calibration:
        edges = (template[1] + np.arange(template[2] + 1) * 200) * 0.0001
        return np.histogram(path.spike_times_s, edges)[0]

    rng = np.random.default_rng(R.seed(*key, "measurement", rep))
    rho = _measurement_rho(condition)
    severe = rho > 0.0
    e = rng.standard_normal(len(current))
    e[1:] *= np.sqrt(1.0 - rho * rho)
    raw = path.voltage_v[1:] * 1000.0 + raw_sd * lfilter([1.0], [1.0, -rho], e)
    actual = np.rint(path.spike_times_s * 1e4).astype(int) - 1
    if condition == "gradual":
        ramp_rng = np.random.default_rng(R.seed(*key, "ramp", rep))
        clean = path.voltage_v[1:] * 1000.0
        for k in actual:
            width = min(int(ramp_rng.integers(6, 19)), len(raw) - k)
            if k:
                raw[k:k + width] += np.linspace(clean[k - 1], clean[k], width + 1)[1:] - clean[k:k + width]
    detected = actual[rng.random(len(actual)) >= (0.10 if severe else 0.03)]
    detected = detected + np.rint(rng.normal(0.0, 4.0 if severe else 2.0, len(detected))).astype(int)
    extra = rng.integers(0, len(current), size=rng.poisson(1.5 if severe else 0.5))
    supplied = np.unique(np.clip(np.r_[detected, extra], 0, len(current) - 1))

    est_d1 = V.estimate_recording_noise(raw)
    if frontend == "d2":
        rec, counts, est = joint.prepare(current, raw, supplied, template, correct=True)
    else:
        labels = A.detect(raw, supplied, est_d1["raw_sd"])
        rec, counts, est = V.prepare(current, raw, labels, template, False)
        rec.measurement_rho = est_d1["rho"]
        est = est_d1

    observed_bins = (len(current) - template[1]) // 200
    truth_sd = raw_sd * np.sqrt((10.0 + 2.0 * sum((10 - l) * rho ** l for l in range(1, 10))) / 100.0)
    info = dict(
        bins=observed_bins,
        input_hash=hashlib.sha256(current.tobytes()).hexdigest(),
        raw_sd=float(raw_sd),
        block_sd=float(truth_sd),
        rho=float(rho),
        estimate=est,
        estimate_d1=est_d1,
        peak_mv=float(rec.voltage_mv[rec.usable].max()),
        supplied=V.detection_stats(actual, supplied),
        used=V.detection_stats(actual, np.flatnonzero(rec.events)),
        masked=float(1.0 - rec.usable.mean()),
    )
    return rec, counts, info


def case(key, condition, level=1.0, frontend="d2"):
    z, _, _ = parameters(key)
    cal, pred = stimuli(*key[:2])
    if condition in REPEATS:
        rep0 = 10 + REPEATS.index(condition)
        sw0 = generate_sweep(key, "continuous", cal, rep0, True, level=level, frontend=frontend)
        sw1 = generate_sweep(key, "continuous", cal, 1, True, level=1.0, frontend=frontend)
        recs, counts, meta = zip(sw0, sw1)
        y = np.stack([generate_sweep(key, "continuous", pred, r, False) for r in range(2)])
        return z, pred, recs, np.stack(counts), y, meta
    lvl0 = 0.25 if condition == "quarter" else 1.0
    sw0 = generate_sweep(key, condition, cal, 0, True, level=lvl0, frontend=frontend)
    sw1 = generate_sweep(key, condition, cal, 1, True, level=1.0, frontend=frontend)
    recs, counts, meta = zip(sw0, sw1)
    y = np.stack([generate_sweep(key, condition, pred, r, False) for r in range(2)])
    return z, pred, recs, np.stack(counts), y, meta


def estimate(records, priors, seed, n, method):
    if method == "joint":
        return joint.estimate(records, priors, seed, n)
    return B.estimate(records, priors, seed, n)


def source_job(ns, i, j, method, n):
    key = (ns, i, "source", j)
    z, temp, recs, counts, y, meta = case(key, "continuous", 1.0, frontend="d2" if method == "joint" else "d1")
    fits, diag = estimate(recs, {"W": F.WeakPrior()}, R.seed(*key, "fit"), n, method)
    res = fits["W"]
    row = dict(
        cell=j,
        truth=z.tolist(),
        noise_truth=list(covariance(key, "continuous")),
        measurement=list(meta),
        diagnostics=diag,
        fit=summary(res, z),
    )
    if res.converged:
        row["prediction"] = scores(R.draws_from_fit(res, key), temp, key, y, counts, None, diag["family"], diag["period"])
    print("source", i, j, method, round(res.ess), flush=True)
    return i, j, method, row, res, y


def target_job(ns, i, j, condition, method, priors, b1, n, level):
    start = time.perf_counter()
    key = (ns, i, "target", j)
    frontend = "d2" if method == "joint" else "d1"
    z, temp, recs, counts, y, meta = case(key, condition, level, frontend=frontend)
    row = dict(
        panel=i,
        cell=j,
        condition=condition,
        method=method,
        corrected=True,
        level=float(level),
        truth=z.tolist(),
        noise_truth=list(covariance(key, condition)),
        outcome_hash=hashlib.sha256(y.tobytes()).hexdigest(),
        measurement=list(meta),
        observed=y.sum(1).tolist(),
        budgets={},
    )
    if method == "oracle":
        for r, info in zip(recs, meta):
            r.recording_sd = info["block_sd"]
            r.measurement_rho = info["rho"]
    for k in (0, 1, 2):
        item = {"arms": {}}
        base_key = (*key, k)
        if k:
            fits, item["diagnostics"] = estimate(recs[:k], priors, R.seed(*base_key, "fit"), n, method)
        calib = prev.exposure_rates(counts[:k], meta[:k], temp[3]) if k else None
        for name, prior in priors.items():
            if k:
                fit = fits[name]
                arm = summary(fit, z)
                item["arms"][name] = arm
                if not fit.converged:
                    continue
                draws = R.draws_from_fit(fit, base_key)
            else:
                draws = M.prior_sample(prior, R.FORECAST, np.random.default_rng(R.seed(*base_key, "prior")))
                arm = item["arms"][name] = {}
            arm["prediction"] = scores(
                draws, temp, base_key, y, calib, b1,
                item["diagnostics"]["family"] if k else "single",
                item["diagnostics"]["period"] if k else 0,
            )
        row["budgets"][str(k)] = item
    row["seconds"] = time.perf_counter() - start
    min_ess = min(a["ess"] for k in ("1", "2") for a in row["budgets"][k]["arms"].values())
    print("target", i, j, condition, method, round(row["seconds"]), round(min_ess), flush=True)
    return row


def guarded(task, args):
    try:
        return task(*args)
    except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print("failure", task.__name__, args[:5], str(exc), flush=True)
        return {"task": task.__name__, "key": list(args[:5]), "corrected": True if task == target_job else None, "reason": str(exc)}


def run(mode):
    full = mode == "full"
    ns = CONFIRM if full else DEV
    groups = range(6 if full else 1)
    n = N if full else 4096
    path = ROOT / "results" / f"e0b_v17_{mode}.json"
    if full and path.exists():
        raise FileExistsError("Preserve first confirmation run")
    start = time.perf_counter()
    files = (
        __file__, joint.__file__, prev.__file__, B.__file__, old.__file__, A.__file__,
        M.__file__, R.__file__, V.__file__, F.__file__, R.D.__file__,
        ROOT / "src/e0b_v12.py", ROOT / "src/stochastic.py", ROOT / "src/e0b.py", ROOT / "src/scoring.py",
    )
    result = dict(
        namespace=ns,
        final_n=n,
        completed=False,
        panels=[],
        targets=[],
        errors=[],
        hashes={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
    )
    for i in groups:
        result["panels"].append(dict(
            name=R.D.PANELS[i % 3][0],
            sources={m: [] for m in METHODS},
            inputs=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(ns, i)],
        ))
    store = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        jobs = [pool.submit(guarded, source_job, (ns, i, j, m, n)) for i, j, m in itertools.product(groups, range(8), METHODS)]
        for task in as_completed(jobs):
            response = task.result()
            if isinstance(response, dict):
                result["errors"].append(response)
                continue
            i, j, m, row, res, obs = response
            result["panels"][i]["sources"][m].append(row)
            store[i, j, m] = res, obs
            R.write(path, result)

        pending = []
        for i, panel in enumerate(result["panels"]):
            for m in METHODS:
                panel["sources"][m].sort(key=lambda row: row["cell"])
                if len(panel["sources"][m]) != 8 or not all(r["fit"]["valid"] for r in panel["sources"][m]):
                    panel[m] = {"blocked": True}
                    continue
                fits, y = zip(*(store[i, j, m] for j in range(8)))
                priors, panel[m] = M.arms(fits)
                b1 = R.segment_constant_rate(np.vstack(y), stimuli(ns, i)[1][3])
                panel["pilot"] = {}
                for j in range(3 if full else 1):
                    key = (ns, i, "target", j)
                    level, thresholds = pilot(key)
                    panel["pilot"][str(j)] = dict(level=level, thresholds=thresholds)
                    for condition in CONDITIONS:
                        methods = ("joint", "plugin", "oracle") if condition in REFERENCE else METHODS
                        lvl = level if condition in REPEATS else (0.25 if condition == "quarter" else 1.0)
                        for method in methods:
                            pending.append(pool.submit(guarded, target_job, (ns, i, j, condition, method, priors, b1, n, lvl)))
        R.write(path, result)
        for task in as_completed(pending):
            response = task.result()
            if "reason" in response:
                result["errors"].append(response)
            else:
                result["targets"].append(response)
            if (len(result["targets"]) + len(result["errors"])) % 12 == 0:
                R.write(path, result)

    result["targets"].sort(key=lambda t: (t["panel"], t["cell"], t["method"], t["condition"], t["corrected"]))
    result["seconds"] = time.perf_counter() - start
    result["completed"] = True
    R.write(path, result)
    print("completed", len(result["targets"]), round(result["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    run(parser.parse_args().mode)
