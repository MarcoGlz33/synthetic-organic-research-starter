"""v2.1 choice 3 development check on development cell 469803127 only: threshold jitter in forecasts.

For each fit, the same 200 posterior draws are forecast twice: with the hard threshold (v2.0/v2.1 primary)
and with the threshold redrawn after every spike from N(gap, thresh_sd^2), using each draw's inferred
thresh_sd (src/e0b_v21.forecast_jitter). Reports CRPS, skill against B2, predicted counts and 90%-interval
coverage on held-out sweeps 56, 58 and 60. Writes results/e0b_v21_jitter_dev.json.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import e0b_step1b_dev as S  # noqa: E402
from scripts import e0b_v16_validation as v16v  # noqa: E402
from src import e0b_v21 as v21  # noqa: E402
from src.e0b import score_target  # noqa: E402

FITS = ((2, 50, False), (2, 100, False), (1, 50, False), (2, 50, True))


def job(k, mask, d1):
    t0 = time.perf_counter()
    tag = (k, mask, "D1" if d1 else "D0")
    recs = [S.recording(n, mask)[0] for n in S.NOISE1[:k]]
    drift = tuple(float(n - S.NOISE1[0]) for n in S.NOISE1[:k]) if d1 else None
    fits, diag = v21.estimate(recs, S.priors(), S.seed(*tag, "fit"), S.N_FINAL, infer_rho=True,
                              infer_thresh=True, drift_times=drift)
    calib = np.stack([S.load(n)["counts"] for n in S.NOISE1[:k]])
    out = dict(budget=k, mask_ms=mask, drift=tag[2], sampler=diag["sampler"], arms={})
    for name, res in fits.items():
        if not res.converged:
            out["arms"][name] = dict(converged=False, ess=float(res.ess))
            continue
        idx = np.random.default_rng(S.seed(*tag, name, "resample")).choice(len(res.particles), S.FORECAST,
                                                                           p=res.weights)
        draws = res.particles[idx].copy()
        th = res.thresh_particles[idx]
        betas = res.beta_particles[idx] if d1 else None
        rows = {"hard": [], "jitter": []}
        for n in S.NOISE2:
            d = S.load(n)
            dd = draws.copy()
            if betas is not None:
                dd[:, 3] = np.clip(dd[:, 3] + betas * (n - S.NOISE1[0]), 2.0, 80.0)
            seed = S.seed(*tag, name, "prediction", n)
            for kind, ens in (("hard", v16v.forecast(dd, S.template(n), seed, diag["family"], diag["period"])),
                              ("jitter", v21.forecast_jitter(dd, th, S.template(n), seed, diag["family"],
                                                             diag["period"]))):
                r = score_target(ens, d["counts"], d["segments"], calibration_counts=calib)
                tot = ens.sum(1)
                lo, hi = np.percentile(tot, [5, 95])
                rows[kind].append(dict(sweep=n, observed=int(d["counts"].sum()), predicted=float(tot.mean()),
                                       interval90=[float(lo), float(hi)],
                                       covered=bool(lo <= d["counts"].sum() <= hi),
                                       crps=r["method_crps"], b2=r["B2_target_rate_crps"],
                                       skill_b2=r["skill_vs_B2_target_rate"]))
        out["arms"][name] = dict(converged=True, ess=float(res.ess),
                                 thresh_sd_mv=np.percentile(th, [5, 50, 95]).tolist(), forecasts=rows)
    out["seconds"] = time.perf_counter() - t0
    w = out["arms"].get("W", {})
    if w.get("converged"):
        print(tag, {kind: (round(np.mean([r["crps"] for r in v]), 5), sum(r["covered"] for r in v),
                           [round(r["predicted"], 1) for r in v]) for kind, v in w["forecasts"].items()},
              "thresh_sd", np.round(w["thresh_sd_mv"], 2).tolist(), round(out["seconds"]), flush=True)
    return out


def main():
    with ProcessPoolExecutor(len(FITS)) as ex:
        rows = list(ex.map(job, *zip(*FITS)))
    out = dict(status="v2.1 choice 3 development check on 469803127 only; not blind; not adopted", fits=rows)
    path = ROOT / "results/e0b_v21_jitter_dev.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name)


if __name__ == "__main__":
    main()
