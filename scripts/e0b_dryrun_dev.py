"""E0b end-to-end dry run on development cell 469803127 (not a cohort cell).

Exercises the whole E0b target-cell path as currently drafted, for budgets
k = 1, 2, 4:
  1. calibration = first k Noise 1 sweeps in recording order (55, 57, 59, 61);
     prediction = the Noise 2 sweeps (56, 58, 60);
  2. passive fit (tau_m, R, E_L) on the calibration sweeps' spike-free voltage only;
  3. grid over threshold height, adaptation increment and OU noise sigma (draft
     C1, tau_n = 5 ms; sigma = 0 is the deterministic model), scored by mean
     20 ms CRPS on the calibration sweeps;
  4. predict the Noise 2 sweeps and score against B0 and B2 (B2 from the same
     k calibration sweeps); report predicted against observed counts.

It is the weak-prior/no-transfer arm only (each budget fitted from scratch); it
tests plumbing and gives a feel for the numbers, and it decides nothing. This
cell has been inspected throughout E0a, so nothing here is blind.
Writes results/e0b_dryrun_dev.json.
"""
import os

# One maths-library thread per process. Each worker runs one simulation at a time, and
# OpenBLAS otherwise reserves buffers for every core in every process: about 1.6 GB of
# committed memory per process, about 40 GB for a 24-worker pool (2026-12-15 incident).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import importlib.util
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
from src.stochastic import CurrentNoise, simulate_stochastic_lif  # noqa: E402

_spec = importlib.util.spec_from_file_location("drift_fit", ROOT / "scripts/e0a_drift_fit.py")
drift_fit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drift_fit)

PATH = ROOT / "data/dev_469803127.nwb"
SPECIMEN = 469803127
NOISE1, NOISE2 = [55, 57, 59, 61], [56, 58, 60]
BUDGETS = [1, 2, 4]
GAPS_MV = [22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 44.0]
SIGMAS_PA = [0.0, 10.0, 20.0, 40.0, 80.0]
INCS_PA = [40.0, 160.0]
TAU_A_S, TAU_N_S, REFRACTORY_S = 0.05, 0.005, 0.002
CAL_REPS, EVAL_REPS = 12, 60

_CELL = None


def cell():
    global _CELL
    if _CELL is None:
        _CELL = load_cell(PATH, SPECIMEN, NOISE1 + NOISE2)
    return _CELL


def make_params(passive, gap, inc):
    el = passive["e_l_mv"] / 1e3
    return AdaptiveLIFParameters(tau_m_s=passive["tau_m_ms"] / 1e3, resistance_ohm=passive["r_mohm"] * 1e6,
                                 rest_v=el, threshold_v=el + gap / 1e3, reset_v=el, refractory_s=REFRACTORY_S,
                                 tau_a_s=TAU_A_S, adaptation_increment_a=inc * 1e-12)


def simulate(passive, gap, inc, sigma, sweep, reps, seed):
    s = cell()[sweep]
    p = make_params(passive, gap, inc)
    edges, _ = s.layout.bins(BIN_S)
    edges_s = (edges - s.layout.scored_start) / s.layout.sampling_rate_hz
    rng = np.random.default_rng(seed)
    v0 = min(p.rest_v + p.resistance_ohm * s.total_current_a[0], p.threshold_v - 1e-4)
    reps = 1 if sigma == 0 else reps  # deterministic: one run is the whole ensemble
    out = []
    for _ in range(reps):
        r = simulate_stochastic_lif(s.total_current_a, 1.0 / s.model_rate_hz, p, CurrentNoise(sigma * 1e-12, TAU_N_S),
                                    rng, initial_v=v0)
        out.append(np.histogram(r.spike_times_s - s.lead_steps / s.model_rate_hz, bins=edges_s)[0])
    return np.array(out)


def calib_job(args):
    passive, calib, gap, inc, sigma = args
    vals = []
    for n in calib:
        sim = simulate(passive, gap, inc, sigma, n, CAL_REPS, zlib.crc32(repr((gap, inc, sigma, n)).encode()))
        _, seg = cell()[n].layout.bins(BIN_S)
        vals.append(score_target(sim, cell()[n].counts, seg)["method_crps"])
    return gap, inc, sigma, float(np.mean(vals))


def main():
    t0 = time.perf_counter()
    raw = drift_fit.load()
    out = {"status": "E0b dry run on the development cell only; weak-prior arm; not blind; decides nothing",
           "draft_settings": {"noise": "C1 OU current noise", "tau_n_s": TAU_N_S, "tau_a_s": TAU_A_S,
                              "grid": {"gap_mv": GAPS_MV, "sigma_pa": SIGMAS_PA, "increment_pa": INCS_PA},
                              "cal_reps": CAL_REPS, "eval_reps": EVAL_REPS},
           "budgets": {}}
    with ProcessPoolExecutor(max_workers=min(20, (os.cpu_count() or 2) - 4)) as ex:
        for k in BUDGETS:
            calib = NOISE1[:k]
            passive = drift_fit.fit_passive({n: raw[n] for n in calib}, "B")
            jobs = [(passive, calib, g, i, s) for g in GAPS_MV for i in INCS_PA for s in SIGMAS_PA]
            grid = list(ex.map(calib_job, jobs))
            gap, inc, sigma, cal = min(grid, key=lambda r: r[3])
            det = min((r for r in grid if r[2] == 0.0), key=lambda r: r[3])
            calib_counts = np.array([cell()[n].counts for n in calib])
            held = {}
            for label, (g, i, s) in (("best", (gap, inc, sigma)), ("best_deterministic", det[:3])):
                futs = {n: ex.submit(simulate, passive, g, i, s, n, EVAL_REPS, 5000 + n) for n in NOISE2}
                rows = {}
                for n, f in futs.items():
                    sim = f.result()
                    _, seg = cell()[n].layout.bins(BIN_S)
                    r = score_target(sim, cell()[n].counts, seg, calibration_counts=calib_counts)
                    r["predicted_mean_spikes"] = float(sim.sum(1).mean())
                    rows[str(n)] = r
                held[label] = {"setting": {"gap_mv": g, "increment_pa": i, "sigma_pa": s}, "sweeps": rows,
                               "mean": {key: float(np.mean([v[key] for v in rows.values()]))
                                        for key in ("method_crps", "B0_always_silent_crps", "B2_target_rate_crps",
                                                    "skill_vs_B0_always_silent", "skill_vs_B2_target_rate",
                                                    "predicted_mean_spikes", "observed_spikes")}}
            edge = {"gap_mv": gap in (GAPS_MV[0], GAPS_MV[-1]), "sigma_pa": sigma == SIGMAS_PA[-1]}
            out["budgets"][str(k)] = {"calibration_sweeps": calib, "prediction_sweeps": NOISE2,
                                      "passive": {a: b for a, b in passive.items() if not isinstance(b, dict)},
                                      "calibration_crps": cal, "best_at_grid_edge": edge, "held_out": held}
            print(k, json.dumps({"passive": {a: round(b, 2) for a, b in out["budgets"][str(k)]["passive"].items()},
                                 "best": held["best"]["setting"], "edge": edge,
                                 "mean": {a: round(b, 4) for a, b in held["best"]["mean"].items()},
                                 "det": held["best_deterministic"]["setting"],
                                 "det_mean": {a: round(b, 4) for a, b in held["best_deterministic"]["mean"].items()}}),
                  flush=True)
    out["elapsed_s"] = time.perf_counter() - t0
    (ROOT / "results/e0b_dryrun_dev.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("elapsed", round(out["elapsed_s"]))


if __name__ == "__main__":
    main()
