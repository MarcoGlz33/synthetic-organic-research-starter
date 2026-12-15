"""E0a: compare the two draft noise processes on development cell 469803127.

Starts from the deterministic stimulus + bias fit (results/e0a/drift_fit.json,
condition B): passive parameters and adaptation stay fixed. For each candidate
(OU input-current noise, escape noise), a small grid over noise level and
threshold height is scored by mean 20 ms spike-count CRPS on the four Noise 1
sweeps (ensembles of CAL_REPS). The best setting per candidate is then scored on
the three held-out Noise 2 sweeps (ensembles of EVAL_REPS) against B0 and B2,
and its repeat reliability is compared with the cell's.

Development cell only; one cell; this informs the draft and decides nothing.
Writes results/e0a/noise_compare.json.
"""
import os

# One maths-library thread per process. Each worker runs one simulation at a time, and
# OpenBLAS otherwise reserves buffers for every core in every process: about 1.6 GB of
# committed memory per process, about 40 GB for a 24-worker pool (2026-12-15 incident).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dynamics import AdaptiveLIFParameters  # noqa: E402
from src.e0b import BIN_S, load_cell, score_target  # noqa: E402
from src.stochastic import CurrentNoise, EscapeNoise, simulate_stochastic_lif  # noqa: E402

NOISE1, NOISE2 = [55, 57, 59, 61], [56, 58, 60]
CAL_REPS, EVAL_REPS = 12, 60
GAPS_MV = [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 44.0]
LEVELS = {"current": [5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0], "escape": [0.5, 1.0, 2.0, 4.0, 8.0]}  # pA SD / mV softness
TAU_N_S, RATE0_HZ = 0.005, 1000.0
RELIABILITY_WINDOW_S = 0.005

_CELL = None


def cell():
    global _CELL
    if _CELL is None:
        _CELL = load_cell(ROOT / "data/dev_469803127.nwb", 469803127, NOISE1 + NOISE2)
    return _CELL


def params(gap_mv):
    b = json.loads((ROOT / "results/e0a/drift_fit.json").read_text(encoding="utf-8"))["conditions"]["B"]
    ps, sp = b["passive"], b["spiking"]
    el = ps["e_l_mv"] / 1e3
    return AdaptiveLIFParameters(tau_m_s=ps["tau_m_ms"] / 1e3, resistance_ohm=ps["r_mohm"] * 1e6, rest_v=el,
                                 threshold_v=el + gap_mv / 1e3, reset_v=el, refractory_s=sp["refractory_s"],
                                 tau_a_s=sp["tau_a_s"], adaptation_increment_a=sp["increment_pa"] * 1e-12)


def noise(kind, level):
    return CurrentNoise(level * 1e-12, TAU_N_S) if kind == "current" else EscapeNoise(level * 1e-3, RATE0_HZ)


def simulate(kind, level, gap, sweep, reps, seed):
    """Binned counts (reps, n_bins) and spike times (scored-interval clock) for one sweep."""
    s = cell()[sweep]
    p, nz = params(gap), noise(kind, level)
    edges, _ = s.layout.bins(BIN_S)
    edges_s = (edges - s.layout.scored_start) / s.layout.sampling_rate_hz
    rng = np.random.default_rng(seed)
    v0 = p.rest_v + p.resistance_ohm * s.total_current_a[0]
    counts, times = [], []
    for _ in range(reps):
        r = simulate_stochastic_lif(s.total_current_a, 1.0 / s.model_rate_hz, p, nz, rng, initial_v=v0)
        t = r.spike_times_s - s.lead_steps / s.model_rate_hz
        counts.append(np.histogram(t, bins=edges_s)[0])
        times.append(t[(t >= 0) & (t < edges_s[-1])].tolist())
    return np.array(counts), times


def calib_job(args):
    kind, level, gap = args
    crps = []
    for k, n in enumerate(NOISE1):
        sim, _ = simulate(kind, level, gap, n, CAL_REPS, seed=zlib.crc32(repr((kind, level, gap, n)).encode()))
        s = cell()[n]
        _, seg = s.layout.bins(BIN_S)
        crps.append(score_target(sim, s.counts, seg)["method_crps"])
    return kind, level, gap, float(np.mean(crps))


def reliability(trains, window=RELIABILITY_WINDOW_S):
    """Fraction of spikes with a spike in another repeat within the window (mean over ordered pairs)."""
    vals = []
    for i, a in enumerate(trains):
        for j, b in enumerate(trains):
            if i == j or not len(a):
                continue
            b = np.sort(np.asarray(b))
            if not b.size:
                vals.append(0.0)
                continue
            idx = np.clip(np.searchsorted(b, a), 1, b.size - 1) if b.size > 1 else np.zeros(len(a), int)
            d = np.minimum(np.abs(b[idx] - a), np.abs(b[np.maximum(idx - 1, 0)] - a))
            vals.append(float(np.mean(d <= window)))
    return float(np.mean(vals)) if vals else None


def observed_trains(sweeps):
    spikes = json.loads((ROOT / "results/e0a/spikes.json").read_text(encoding="utf-8"))["sweeps"]
    out = []
    for n in sweeps:
        s = cell()[n]
        t0 = s.layout.scored_start / s.layout.sampling_rate_hz
        out.append([t - t0 for t in spikes[str(n)]["threshold_times_s"]])
    return out


def main():
    t_start = time.perf_counter()
    jobs = [(k, lv, g) for k in LEVELS for lv in LEVELS[k] for g in GAPS_MV]
    with ProcessPoolExecutor(max_workers=min(20, (os.cpu_count() or 2) - 4)) as ex:
        grid = list(ex.map(calib_job, jobs))
    results = {"grid": [{"kind": k, "level": lv, "gap_mv": g, "calibration_crps": c} for k, lv, g, c in grid]}

    b2_rate_inputs = {n: cell()[n].counts for n in NOISE1}
    calib = np.array([b2_rate_inputs[n] for n in NOISE1])
    best = {}
    for kind in LEVELS:
        rows = [r for r in results["grid"] if r["kind"] == kind]
        top = min(rows, key=lambda r: r["calibration_crps"])
        edge = {"level": top["level"] in (min(LEVELS[kind]), max(LEVELS[kind])),
                "gap_mv": top["gap_mv"] in (min(GAPS_MV), max(GAPS_MV))}
        held, sims_n1_trains = {}, None
        with ProcessPoolExecutor(max_workers=min(20, (os.cpu_count() or 2) - 4)) as ex:
            futs = {n: ex.submit(simulate, kind, top["level"], top["gap_mv"], n, EVAL_REPS, 1000 + n) for n in NOISE2}
            fut_n1 = ex.submit(simulate, kind, top["level"], top["gap_mv"], 57, 20, 7)
            for n, f in futs.items():
                sim, _ = f.result()
                s = cell()[n]
                _, seg = s.layout.bins(BIN_S)
                held[str(n)] = score_target(sim, s.counts, seg, calibration_counts=calib)
                held[str(n)]["predicted_mean_spikes"] = float(sim.sum(1).mean())
            sims_n1_trains = fut_n1.result()[1]
        best[kind] = {"setting": top, "at_grid_edge": edge, "held_out_noise2": held,
                      "held_out_mean": {k: float(np.mean([h[k] for h in held.values()]))
                                        for k in ("method_crps", "B0_always_silent_crps", "B2_target_rate_crps",
                                                  "skill_vs_B0_always_silent", "skill_vs_B2_target_rate")},
                      "model_reliability_5ms": reliability(sims_n1_trains)}
    results["best"] = best
    results["observed_reliability_5ms"] = {"Noise 1": reliability(observed_trains(NOISE1)),
                                           "Noise 2": reliability(observed_trains(NOISE2))}
    results["settings"] = {"cal_reps": CAL_REPS, "eval_reps": EVAL_REPS, "tau_n_s": TAU_N_S, "rate0_hz": RATE0_HZ,
                           "integration_hz": 10_000, "base_fit": "results/e0a/drift_fit.json condition B"}
    results["status"] = "E0a development cell only; informs noise_process.md; not an E0b result"
    results["elapsed_s"] = time.perf_counter() - t_start
    (ROOT / "results/e0a/noise_compare.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"setting": v["setting"], "edge": v["at_grid_edge"], "held_out_mean": v["held_out_mean"],
                          "reliability": v["model_reliability_5ms"],
                          "pred_spikes": {n: h["predicted_mean_spikes"] for n, h in v["held_out_noise2"].items()}}
                      for k, v in best.items()} | {"observed_rel": results["observed_reliability_5ms"],
                                                    "elapsed_s": round(results["elapsed_s"])}, indent=1))


if __name__ == "__main__":
    main()
