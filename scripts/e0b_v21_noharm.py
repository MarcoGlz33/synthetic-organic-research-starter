"""v2.1 synthetic no-harm check: does v2.1 (widened noise bounds + SMC fallback) match v1.8 where v1.8 works?

Engineering check, not a new synthetic round (owner directive of 2026-12-16 stands). The v1.8 generators run
in a fresh namespace ("v21-noharm-01"): 6 archetypes x 2 target cells x 4 conditions (continuous LIF, quarter =
silent at k = 1, correlated_mix with AR(1) recording noise, glif_full with a 50 ms mask) x budgets k = 1, 2.
Each case is fitted by src/e0b_v18.estimate and src/e0b_v21.estimate (defaults) at N = 16,384 with arms W and
W_weak. The run reports, per pipeline: gate passes, ESS, posterior z-error against the generating truth, 90%
coverage, and held-out CRPS against B2. Writes results/e0b_v21_noharm.json.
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

NS = "v21-noharm-01"
N = 16384
CONDITIONS = ("continuous", "quarter", "correlated_mix", "glif_full")
CELLS = (0, 1)
FORECAST_SEED = "v21-noharm-forecast"


def priors():
    return {"W": F.WeakPrior(), "W_weak": v18.WeakInformativePrior()}


PIPELINES = {
    "full": (("v18", v18, {}), ("v21", v21, {})),
    "smoke": (("v18", v18, {}), ("v21", v21, {})),
    # SMC correctness: force SMC on the same synthetic cases and compare with v2.1 importance sampling.
    "smccheck": (("v21_is", v21, dict(smc_mode="off")), ("v21_smc", v21, dict(smc_mode="always"))),
}


def job(i, j, cond, k, n, mode="full"):
    t0 = time.perf_counter()
    key = (NS, i, "target", j)
    z, temp, recs, counts, ys, meta, _, lvl, infer_thresh = V.case(key, cond, None)
    calib = v16v.exposure_rates(counts[:k], meta[:k], temp[3])
    out = dict(panel=i, archetype=V.ARCHETYPES[i][0], cell=j, condition=cond, budget=k, level=lvl,
               observed=ys.sum(1).tolist(), cal_spikes=[int(r.events.sum()) for r in recs[:k]], pipelines={})
    for name, mod, kw in PIPELINES[mode]:
        t1 = time.perf_counter()
        fits, diag = mod.estimate(recs[:k], priors(), R.seed(*key, k, "fit", cond), n, infer_rho=True,
                                  infer_thresh=infer_thresh, drift_times=None, **kw)
        arms = {}
        for arm, res in fits.items():
            row = v16v.summary(res, z)
            row["ess"] = float(res.ess)
            row["converged"] = bool(res.converged)
            if res.converged:
                draws, _ = V.draws_joint_from_fit(res, (*key, k, arm))
                pred = V.scores_with_drift(draws, None, temp, (*key, k, FORECAST_SEED), ys, calib, None,
                                           diag["family"], diag["period"], V.T_PRED)
                row["crps"] = float(np.mean([s["method_crps"] for s in pred["sweeps"]]))
                row["b2_crps"] = float(np.mean([s["B2_target_rate_crps"] for s in pred["sweeps"]]))
                row["predicted_spikes"] = [s["predicted_spikes"] for s in pred["sweeps"]]
            arms[arm] = row
        out["pipelines"][name] = dict(arms=arms, sampler=diag.get("sampler", "is"), family=diag["family"],
                                      is_ess=diag.get("is_ess"), smc=diag.get("smc", None) and {
                                          a: diag["smc"][a] for a in ("mixing_ess", "agreement_max_sd",
                                                                      "unique_fraction", "reached_beta_1")},
                                      seconds=time.perf_counter() - t1)
    out["seconds"] = time.perf_counter() - t0
    print(i, j, cond, k, {p: ({a: round(v["ess"]) for a, v in d["arms"].items()}, d["sampler"])
                          for p, d in out["pipelines"].items()}, round(out["seconds"]), flush=True)
    return out


def guarded(*args):
    try:
        return job(*args)
    except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print("failure", args, exc, flush=True)
        return dict(failure=list(args), reason=str(exc))


def main(mode="full"):
    global N
    t0 = time.perf_counter()
    jobs = [(i, j, c, k) for i in range(6) for j in CELLS for c in CONDITIONS for k in (1, 2)]
    if mode == "smoke":
        N = 2048
        jobs = [(0, 0, c, 1) for c in CONDITIONS]
    if mode == "smccheck":
        # Quarter is silent at k = 1 (no SMC there); one cell per archetype keeps the run near an hour.
        jobs = [(i, 0, c, k) for i in range(6) for c in CONDITIONS for k in (1, 2) if not (c == "quarter" and k == 1)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(16 if mode == "smccheck" else 18, len(jobs))) as ex:
        futs = [ex.submit(guarded, *a, N, mode) for a in jobs]
        for f in as_completed(futs):
            rows.append(f.result())
    rows.sort(key=lambda r: (r.get("panel", 99), r.get("cell", 0), r.get("condition", ""), r.get("budget", 0)))
    out = dict(status="v2.1 synthetic no-harm check against v1.8; engineering check, not a new synthetic round",
               namespace=NS, n=N, conditions=list(CONDITIONS), rows=rows, elapsed_s=time.perf_counter() - t0)
    path = ROOT / {"full": "results/e0b_v21_noharm.json", "smoke": "results/e0b_v21_noharm_smoke.json",
                   "smccheck": "results/e0b_v21_smccheck.json"}[mode]
    path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name, round(out["elapsed_s"]), "s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
