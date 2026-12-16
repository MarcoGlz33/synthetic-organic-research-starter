"""E0b fitting specification v1.1 or --v12, section 7 step 1: synthetic known-truth check.

Synthetic cells are drawn from a known population in the model's own family and driven
by the development cell's Noise 1 / Noise 2 stimuli (inputs only). For each cell we
simulate 2 calibration (Noise 1) and 2 prediction (Noise 2) sweeps, with voltage at
1 kHz (plus 0.1 mV recording noise) and 20 ms spike counts. Then:

  smoke  weak-prior fits of one synthetic cell at budgets 1 and 2 with v1.1 settings
         (--untempered: the v1.0 sampler, for the record), checking ESS, recovery of the
         true parameters and held-out skill.
  full   8 source cells fitted under W -> learned source prior S (and S-, Sx3);
         3 target cells x budgets 0, 1, 2 x arms W, S, S-, Sx3, scored on the held-out
         sweeps against B0, B1 and (when available) B2; then the same targets generated with an omitted
         mechanism (reset 8 mV above E_L, which the model fixes at E_L).

Usage: python scripts/e0b_synthetic_check.py smoke|full [--v12 | --untempered] [--n N]
Writes results/e0b_synthetic_<mode>.json. No cohort data is touched.
"""
import os

# One maths-library thread per process. Each worker runs one simulation at a time, and
# OpenBLAS otherwise reserves buffers for every core in every process: about 1.6 GB of
# committed memory per process, about 40 GB for a 24-worker pool (2026-12-15 incident).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import e0b_v12 as V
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


def fit(pool, key, prior, settings, seed_parts, v12=False):
    t = time.perf_counter()
    if v12:
        def report(h):
            print(key, prior.name, h["stage"], h["round"], "beta", round(h["beta"], 5),
                  "ESS", round(h["tempered_ess"], 2), "combined", round(h["combined_ess"], 2),
                  "elapsed_s", round(time.perf_counter() - t), flush=True)
        res = V.staged(prior, V.parallel_blocks(pool, key, settings, seed_parts), settings,
                       F.seed_for(*seed_parts, "pmc"), report)
        return res, time.perf_counter() - t
    likelihood = F.parallel_loglik(pool, key, settings, seed_parts)

    def logged(z, index):
        print(key, prior.name, "round", index + 1, "elapsed_s", round(time.perf_counter() - t), flush=True)
        return likelihood(z, index)

    res = F.pmc(prior, logged, settings, F.seed_for(*seed_parts, "pmc"))
    return res, time.perf_counter() - t


def population_rate(sources):
    sweeps = [sw for c in sources for sw in c["prediction"]]
    return segment_constant_rate(np.stack([sw.counts for sw in sweeps]), sweeps[0].segment)


def score(pool, res, cell, settings, seed_parts, calib_counts, rng, b1):
    if not res.converged:
        return None
    draws = F.resample(res, settings.ensemble, rng)
    return _score(pool, draws, cell, settings, seed_parts, calib_counts, b1)


def _score(pool, draws, cell, settings, seed_parts, calib_counts, b1):
    rows = []
    for k, s in enumerate(cell["prediction"]):
        ens = F.predict(draws, s, seed_parts + (k,), settings, pool=pool)
        r = score_target(ens, s.counts, s.segment, calibration_counts=calib_counts, population_rate=b1)
        r["predicted_mean_spikes"] = float(ens.sum(1).mean())
        rows.append(r)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)] + ["observed_spikes"]
    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    summary["sweeps"] = rows
    return summary


def run_smoke(args):
    templates = {"calibration": stimulus_template(55), "prediction": stimulus_template(56)}
    rng = np.random.default_rng(0)
    z = draw_population(1, rng)[0]
    cell = make_cell(z, templates, seed=1)
    # Same eight independent sources as full, without advancing the smoke RNG.
    sources = draw_population(8, np.random.default_rng(100))
    b1 = population_rate([make_cell(v, templates, seed=1000 + j) for j, v in enumerate(sources)])
    out = {"truth": F.SPACE.as_dict(z), "observed_calibration_spikes": [int(s.counts.sum()) for s in cell["calibration"]],
           "runs": {}}
    out["settings"] = F.Settings(n_particles=args.n, tempered=not args.untempered).__dict__
    sets = {"k1": cell["calibration"][:1], "k2": cell["calibration"][:2]}
    with F.make_pool(sets) as pool:
        for tempered in ([False] if args.untempered else [True]):
            for key in ("k1", "k2"):
                st = F.Settings(n_particles=args.n, tempered=tempered)
                res, sec = fit(pool, key, F.WeakPrior(), st, ("smoke", key, tempered), args.v12)
                calib = np.array([s.counts for s in sets[key]])
                sc = score(pool, res, cell, st, ("smoke-pred", key), calib, rng, b1)
                label = f"{key}_{'tempered' if tempered else 'untempered'}"
                w = res.weights
                mean_z = np.sum(w[:, None] * res.particles, 0)
                sd_z = np.sqrt(np.sum(w[:, None] * (res.particles - mean_z) ** 2, 0))
                zscore = {n: float((mean_z[i] - z[i]) / sd_z[i]) if sd_z[i] > 0 else None
                          for i, n in enumerate(F.SPACE.names)}
                out["runs"][label] = {"seconds": sec, "rounds": res.rounds, "history": getattr(res, "history", []), "final_ess": res.ess,
                                      "truth_z_error_in_posterior_sd": zscore if res.converged else None,
                                      "converged": res.converged,
                                      "betas": [h["beta"] for h in res.history],
                                      "posterior_mean": res.mean_natural() if res.converged else None, "held_out": sc,
                                      "sims": int(sum(h.get("stage") != "voltage" for h in res.history) * args.n * st.m_sims * len(sets[key]))}
                print(label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["runs"][label].items()
                                         if k not in ("betas", "history")}, default=str)[:900], flush=True)
    return out


def run_full(args):
    templates = {"calibration": stimulus_template(55), "prediction": stimulus_template(56)}
    rng = np.random.default_rng(100)
    z_all = draw_population(11, rng)
    z_src, z_tgt = z_all[:8], z_all[8:]
    src_cells = [make_cell(z, templates, seed=1000 + j) for j, z in enumerate(z_src)]
    b1 = population_rate(src_cells)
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
            res, sec = fit(pool, f"src{j}", F.WeakPrior(), st, ("src", j), getattr(args, "v12", False))
            if res.converged:
                parts.append(res.particles)
                weights.append(res.weights)
            out["source"].append({"truth": F.SPACE.as_dict(z_src[j]), "posterior_mean": res.mean_natural() if res.converged else None,
                                  "ess": res.ess, "rounds": res.rounds, "history": getattr(res, "history", []), "converged": res.converged, "seconds": sec})
            if res.converged and getattr(args, "v12", False):
                w = res.weights
                mu = w @ res.particles
                sd = np.sqrt(w @ ((res.particles - mu) ** 2))
                out["source"][-1]["truth_z_error_in_posterior_sd"] = {
                    n: float((mu[d] - z_src[j, d]) / sd[d]) if sd[d] > 0 else None
                    for d, n in enumerate(F.SPACE.names)}
                calib = np.stack([sw.counts for sw in src_cells[j]["calibration"]])
                out["source"][-1]["held_out"] = score(
                    pool, res, src_cells[j], st, ("src", j, "pred"), calib,
                    np.random.default_rng(F.seed_for("src", j, "check")), b1)
            print("source", j, round(sec), "s rounds", res.rounds, "ess", round(res.ess), flush=True)
        if len(parts) != len(src_cells):
            out["failure"] = "Source fits failed. Prior learning and target comparisons blocked."
            return out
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
                            sc = _score(pool, draws, c, st, (kind, j, k, "pred"), calib, b1)
                            arms[name] = {"held_out": sc}
                        else:
                            res, sec = fit(pool, f"{kind}{j}k{k}", prior, st, (kind, j, k), args.v12)
                            sc = score(pool, res, c, st, (kind, j, k, "pred"), calib, prng, b1)
                            arms[name] = {"held_out": sc, "ess": res.ess, "rounds": res.rounds, "history": getattr(res, "history", []),
                                          "converged": res.converged, "seconds": sec,
                                          "posterior_mean": res.mean_natural() if res.converged else None}
                        print(kind, j, k, name, sc["method_crps"] if sc is not None else "fit failed",
                              flush=True)
                    row["budgets"][str(k)] = arms
                out["targets"][kind].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "full"])
    ap.add_argument("--untempered", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--v12", action="store_true")
    args = ap.parse_args()
    if args.v12 and args.untempered:
        ap.error("--v12 requires staged tempering")
    args.n = args.n or 1000
    t = time.perf_counter()
    out = run_smoke(args) if args.mode == "smoke" else run_full(args)
    runs = (out["runs"].values() if args.mode == "smoke" else
            [arm for rows in out["targets"].values() for row in rows
             for arms in row["budgets"].values() for arm in arms.values()])
    failed = bool(out.get("failure")) or any(not r.get("converged", True) for r in runs)
    out["all_fits_converged"] = not failed
    out["status"] = ("E0b section 7 step 1, synthetic known truth; stimuli from the development cell "
                     "(inputs only); no cohort data")
    out["tempering"] = "untempered diagnostic with v1.1 likelihood" if args.untempered else "adaptive tempering (adopted v1.1)"
    if args.v12:
        out["tempering"] = "v1.2 candidate B staged conditional ESS"
    out["elapsed_s"] = time.perf_counter() - t
    path = ROOT / f"results/e0b_synthetic_{args.mode}{'_v12' if args.v12 else ''}{'_untempered' if args.untempered else ''}.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name, "elapsed", round(out["elapsed_s"]))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
