"""E0b fitting specification v1.0, section 7 step 1: synthetic known-truth check.

Synthetic cells are drawn from a known population in the model's own family and driven
by the development cell's Noise 1 / Noise 2 stimuli (inputs only). For each cell we
simulate 2 calibration (Noise 1) and 2 prediction (Noise 2) sweeps, with voltage at
1 kHz (plus 0.1 mV recording noise) and 20 ms spike counts. Then:

  smoke  one source-style fit and one target fit at small N, tempered and untempered,
         to measure rounds, ESS and cost with the real likelihood.
  full   8 source cells fitted under W -> learned source prior S (and S-, Sx3);
         3 target cells x budgets 0, 1, 2 x arms W, S, S-, Sx3, scored on the held-out
         sweeps against B0 and B2; then the same targets generated with an omitted
         mechanism (reset 8 mV above E_L, which the model fixes at E_L).

Usage: python scripts/e0b_synthetic_check.py smoke|full [--untempered] [--n N]
Writes results/e0b_synthetic_<mode>.json. No cohort data is touched.
"""
import os

# One maths-library thread per process. Each worker runs one simulation at a time, and
# OpenBLAS otherwise reserves buffers for every core in every process: about 1.6 GB of
# committed memory per process, about 40 GB for a 24-worker pool (2026-12-15 incident).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import e0b_fit as F  # noqa: E402
from src.e0b import score_target  # noqa: E402
from src.nwb1 import read_stimulus  # noqa: E402
from src.scoring import segment_constant_rate  # noqa: E402
from src.stimulus import noise_layout  # noqa: E402
from src.stochastic import CurrentNoise, simulate_stochastic_lif  # noqa: E402

RATE = 10_000.0
DEV = ROOT / "data/dev_469803127.nwb"
TRUE_MU = {"tau_m_ms": 40.0, "r_mohm": 350.0, "e_l_mv": -75.0, "gap_mv": 30.0, "tau_a_ms": 50.0,
           "a_pa": 40.0, "sigma_pa": 20.0}
TRUE_TAU_Z = {"tau_m_ms": 0.06, "r_mohm": 0.06, "e_l_mv": 2.0, "gap_mv": 2.5, "tau_a_ms": 0.08,
              "a_pa": 12.0, "sigma_pa": 6.0}  # population SD in inference coordinates
RECORDING_NOISE_V = 0.1e-3


def stimulus_template(sweep):
    stim, _, fs, _ = read_stimulus(DEV, sweep, 469803127)
    layout = noise_layout(stim, fs)
    factor = int(round(fs / RATE))
    cur = stim[: layout.scored_stop]
    cur = cur[: cur.size // factor * factor].reshape(-1, factor).mean(1)
    edges, segment = layout.bins(0.020)
    return cur, int(round(layout.scored_start / factor)), len(edges) - 1, segment


def make_cell(z_true, templates, seed, bias_a=-5e-12, reset_offset_mv=0.0):
    """Calibration and prediction FitSweeps for one synthetic cell."""
    rng = np.random.default_rng(seed)
    p, sigma = F.to_model_parameters(z_true, reset_offset_mv=reset_offset_mv)
    out = {}
    for role, (cur, start, n_bins, segment) in templates.items():
        sweeps = []
        for rep in range(2):
            total = cur + bias_a
            v0 = min(p.rest_v + p.resistance_ohm * total[0], p.threshold_v - 1e-4)
            r = simulate_stochastic_lif(total, 1 / RATE, p, CurrentNoise(sigma, F.TAU_N_S), rng, initial_v=v0)
            edges_s = (start + np.arange(n_bins + 1) * 200) / RATE
            counts = np.histogram(r.spike_times_s, bins=edges_s)[0]
            n1k = int(round(F.VOLTAGE_WINDOW_S * 1000))
            v = r.voltage_v[1:][: n1k * 10].reshape(n1k, 10).mean(1) + RECORDING_NOISE_V * rng.standard_normal(n1k)
            mask = F.spike_mask_1khz(r.spike_times_s, n1k)
            sweeps.append(F.FitSweep(rep, total, RATE, start, 200, n_bins, np.asarray(segment), counts,
                                     v if role == "calibration" else None, mask if role == "calibration" else None))
        out[role] = sweeps
    return out


def draw_population(n, rng):
    mu = F.SPACE.to_z([TRUE_MU[k] for k in F.SPACE.names])
    tau = np.array([TRUE_TAU_Z[k] for k in F.SPACE.names])
    z = mu + tau * rng.standard_normal((n, F.SPACE.dim))
    return np.clip(z, F.SPACE.lo + 1e-6, F.SPACE.hi - 1e-6)


def fit(pool, key, prior, settings, seed_parts):
    t = time.perf_counter()
    res = F.pmc(prior, F.parallel_loglik(pool, key, settings, seed_parts), settings, F.seed_for(*seed_parts, "pmc"))
    return res, time.perf_counter() - t


def score(pool, res, cell, settings, seed_parts, calib_counts, rng):
    draws = F.resample(res, settings.ensemble, rng) if res is not None else None
    return _score(pool, draws, cell, settings, seed_parts, calib_counts)


def _score(pool, draws, cell, settings, seed_parts, calib_counts):
    rows = []
    for k, s in enumerate(cell["prediction"]):
        ens = F.predict(draws, s, seed_parts + (k,), settings, pool=pool)
        r = score_target(ens, s.counts, s.segment, calibration_counts=calib_counts)
        r["predicted_mean_spikes"] = float(ens.sum(1).mean())
        rows.append(r)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)] + ["observed_spikes"]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


def run_smoke(args):
    templates = {"calibration": stimulus_template(55), "prediction": stimulus_template(56)}
    rng = np.random.default_rng(0)
    z = draw_population(1, rng)[0]
    cell = make_cell(z, templates, seed=1)
    out = {"truth": F.SPACE.as_dict(z), "observed_calibration_spikes": [int(s.counts.sum()) for s in cell["calibration"]],
           "runs": {}}
    sets = {"k1": cell["calibration"][:1], "k2": cell["calibration"][:2]}
    with F.make_pool(sets) as pool:
        for tempered in ([False, True] if not args.untempered else [False]):
            for key in ("k1", "k2"):
                st = F.Settings(n_particles=args.n, tempered=tempered)
                res, sec = fit(pool, key, F.WeakPrior(), st, ("smoke", key, tempered))
                calib = np.array([s.counts for s in sets[key]])
                sc = score(pool, res, cell, F.replace(st, ensemble=100), ("smoke-pred", key), calib, rng)
                label = f"{key}_{'tempered' if tempered else 'untempered'}"
                out["runs"][label] = {"seconds": sec, "rounds": res.rounds, "final_ess": res.ess,
                                      "converged": res.converged,
                                      "betas": [h["beta"] for h in res.history],
                                      "posterior_mean": res.mean_natural(), "held_out": sc,
                                      "sims": int(res.rounds * args.n * st.m_sims * len(sets[key]))}
                print(label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["runs"][label].items()
                                         if k not in ("betas",)}, default=str)[:900], flush=True)
    return out


def run_full(args):
    templates = {"calibration": stimulus_template(55), "prediction": stimulus_template(56)}
    rng = np.random.default_rng(100)
    z_all = draw_population(11, rng)
    z_src, z_tgt = z_all[:8], z_all[8:]
    src_cells = [make_cell(z, templates, seed=1000 + j) for j, z in enumerate(z_src)]
    tgt = {"in_family": [make_cell(z, templates, seed=2000 + j) for j, z in enumerate(z_tgt)],
           "omitted_reset": [make_cell(z, templates, seed=3000 + j, reset_offset_mv=8.0) for j, z in enumerate(z_tgt)]}
    st = F.Settings(n_particles=args.n, tempered=not args.untempered)
    sets = {f"src{j}": c["calibration"] for j, c in enumerate(src_cells)}
    for kind, cells in tgt.items():
        for j, c in enumerate(cells):
            for k in (1, 2):
                sets[f"{kind}{j}k{k}"] = c["calibration"][:k]
    out = {"settings": st.__dict__, "truth_population": {"mu": TRUE_MU, "tau_z": TRUE_TAU_Z},
           "source": [], "targets": {}}
    with F.make_pool(sets) as pool:
        parts, weights = [], []
        for j in range(8):
            res, sec = fit(pool, f"src{j}", F.WeakPrior(), st, ("src", j))
            parts.append(res.particles); weights.append(res.weights)
            out["source"].append({"truth": F.SPACE.as_dict(z_src[j]), "posterior_mean": res.mean_natural(),
                                  "ess": res.ess, "rounds": res.rounds, "converged": res.converged, "seconds": sec})
            print("source", j, round(sec), "s rounds", res.rounds, "ess", round(res.ess), flush=True)
        S, info = F.learn_source_prior(parts, weights)
        priors = {"W": F.WeakPrior(), "S": S, "S-": F.mismatched(S, info["tau_z"]), "Sx3": F.widened(S)}
        out["source_prior"] = info
        prng = np.random.default_rng(7)
        for kind, cells in tgt.items():
            out["targets"][kind] = []
            for j, c in enumerate(cells):
                row = {"truth": F.SPACE.as_dict(z_tgt[j]), "budgets": {}}
                for k in (0, 1, 2):
                    calib = np.array([s.counts for s in c["calibration"][:k]]) if k else None
                    arms = {}
                    for name, prior in priors.items():
                        if k == 0:
                            draws = prior.sample(st.ensemble, prng)
                            sc = _score(pool, draws, c, st, (kind, j, k, "pred"), calib)
                            arms[name] = {"held_out": sc}
                        else:
                            res, sec = fit(pool, f"{kind}{j}k{k}", prior, st, (kind, j, k))
                            sc = score(pool, res, c, st, (kind, j, k, "pred"), calib, prng)
                            arms[name] = {"held_out": sc, "ess": res.ess, "rounds": res.rounds,
                                          "converged": res.converged, "seconds": sec,
                                          "posterior_mean": res.mean_natural()}
                        print(kind, j, k, name, json.dumps({a: round(b, 4) for a, b in arms[name]["held_out"].items()}),
                              flush=True)
                    row["budgets"][str(k)] = arms
                out["targets"][kind].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "full"])
    ap.add_argument("--untempered", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    args.n = args.n or (300 if args.mode == "smoke" else 2000)
    t = time.perf_counter()
    out = run_smoke(args) if args.mode == "smoke" else run_full(args)
    out["status"] = ("E0b section 7 step 1, synthetic known truth; stimuli from the development cell "
                     "(inputs only); no cohort data")
    out["tempering"] = "untempered (spec v1.0 as written)" if args.untempered else "adaptive tempering (proposed v1.1)"
    out["elapsed_s"] = time.perf_counter() - t
    path = ROOT / f"results/e0b_synthetic_{args.mode}{'_untempered' if args.untempered else ''}.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
    print("wrote", path.name, "elapsed", round(out["elapsed_s"]))


if __name__ == "__main__":
    main()
