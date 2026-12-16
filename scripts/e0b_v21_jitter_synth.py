"""v2.1 choice 3 synthetic check: hard-threshold vs threshold-jitter forecasts on the same posterior draws.

Engineering check, not a new synthetic round. Fresh namespace "v21-jitter-01"; v1.8 generators; 6 archetypes x
1 target cell x {continuous (exact LIF), glif_full, escape_full, adex_full} x k = 1, 2; fits by src/e0b_v21
(defaults) at N = 16,384, arms W and W_weak. Reports CRPS, skill against B2 and 90% count-interval coverage
for both forecast kinds. Writes results/e0b_v21_jitter_synth.json.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import e0b_v13_validation as R  # noqa: E402
from scripts import e0b_v16_validation as v16v  # noqa: E402
from scripts import e0b_v18_validation as V  # noqa: E402
from src import e0b_fit as F, e0b_v18 as v18, e0b_v21 as v21  # noqa: E402

NS = "v21-jitter-01"
N = 16384
CONDITIONS = ("continuous", "glif_full", "escape_full", "adex_full")


def job(i, cond, k):
    t0 = time.perf_counter()
    key = (NS, i, "target", 0)
    z, temp, recs, counts, ys, meta, _, lvl, infer_thresh = V.case(key, cond, None)
    calib = v16v.exposure_rates(counts[:k], meta[:k], temp[3])
    fits, diag = v21.estimate(recs[:k], {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()},
                              R.seed(*key, k, "fit", cond), N, infer_rho=True, infer_thresh=infer_thresh)
    out = dict(panel=i, condition=cond, budget=k, sampler=diag["sampler"], observed=ys.sum(1).tolist(), arms={})
    for name, res in fits.items():
        if not res.converged:
            out["arms"][name] = dict(converged=False, ess=float(res.ess))
            continue
        draws, _ = V.draws_joint_from_fit(res, (*key, k, name))
        rng = np.random.default_rng(R.seed(*key, k, name, "resample"))
        idx = rng.choice(len(res.particles), R.FORECAST, p=res.weights)
        draws = res.particles[idx]
        th = res.thresh_particles[idx] if hasattr(res, "thresh_particles") else np.full(len(idx), 0.25)
        kinds = {}
        for kind in ("hard", "jitter"):
            rows = []
            for rep, y in enumerate(ys):
                seed = R.seed(*key, k, name, "prediction", rep)
                ens = (v16v.forecast(draws, temp, seed, diag["family"], diag["period"]) if kind == "hard"
                       else v21.forecast_jitter(draws, th, temp, seed, diag["family"], diag["period"]))
                r = R.score_target(ens, y, temp[3], calibration_counts=calib, population_rate=None)
                tot = ens.sum(1)
                lo, hi = np.percentile(tot, [5, 95])
                rows.append(dict(crps=r["method_crps"], skill_b2=r["skill_vs_B2_target_rate"],
                                 predicted=float(tot.mean()), observed=int(y.sum()),
                                 covered=bool(lo <= y.sum() <= hi)))
            kinds[kind] = rows
        out["arms"][name] = dict(converged=True, ess=float(res.ess), thresh_sd_mv=float(np.median(th)),
                                 forecasts=kinds)
    out["seconds"] = time.perf_counter() - t0
    print(i, cond, k, diag["sampler"], round(out["seconds"]), flush=True)
    return out


def main():
    t0 = time.perf_counter()
    jobs = [(i, c, k) for i in range(6) for c in CONDITIONS for k in (1, 2)]
    rows = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(job, *a) for a in jobs]
        for f in as_completed(futs):
            try:
                rows.append(f.result())
            except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
                rows.append(dict(failure=str(exc)))
    out = dict(status="v2.1 choice 3 synthetic check; engineering check, not a new synthetic round", namespace=NS,
               rows=rows, elapsed_s=time.perf_counter() - t0)
    path = ROOT / "results/e0b_v21_jitter_synth.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name, round(out["elapsed_s"]))


if __name__ == "__main__":
    main()
