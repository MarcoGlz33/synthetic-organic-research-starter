"""Exploratory check on development cell 469803127 only: sweep-level excitability offsets (candidate v2.2).

k = 2 fits with src/e0b_v21.estimate(sweep_offsets=True): each calibration sweep's threshold gets an offset
delta_s ~ N(0, tau^2) with tau inferred. Held-out sweeps are forecast with a fresh delta ~ N(0, tau^2) per
draw (hard threshold). Compared with the same fit without offsets on CRPS, skill vs B2 and 90% count
coverage. Writes results/e0b_v21_offsets_dev.json. Not adopted; evidence for an owner decision.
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

FITS = ((50, True), (100, True), (50, False), (100, False))


def job(mask, offsets):
    t0 = time.perf_counter()
    tag = (2, mask, "D0")
    recs = [S.recording(n, mask)[0] for n in S.NOISE1]
    fits, diag = v21.estimate(recs, S.priors(), S.seed(*tag, "fit"), S.N_FINAL, infer_rho=True,
                              infer_thresh=True, sweep_offsets=offsets)
    calib = np.stack([S.load(n)["counts"] for n in S.NOISE1])
    out = dict(mask_ms=mask, sweep_offsets=offsets, sampler=diag["sampler"],
               mixing_ess=(diag.get("smc") or {}).get("mixing_ess"), arms={})
    for name, res in fits.items():
        if not res.converged:
            out["arms"][name] = dict(converged=False, ess=float(res.ess))
            continue
        rng = np.random.default_rng(S.seed(*tag, name, "resample"))
        idx = rng.choice(len(res.particles), S.FORECAST, p=res.weights)
        draws = res.particles[idx].copy()
        tau = res.offset_tau_particles[idx] if offsets else None
        rows = []
        for n in S.NOISE2:
            d = S.load(n)
            dd = draws.copy()
            if tau is not None:
                delta = tau * np.random.default_rng(S.seed(*tag, name, "offset", n)).standard_normal(len(tau))
                dd[:, 3] = np.clip(dd[:, 3] + delta, 2.0, 80.0)
            ens = v16v.forecast(dd, S.template(n), S.seed(*tag, name, "prediction", n), diag["family"], diag["period"])
            r = score_target(ens, d["counts"], d["segments"], calibration_counts=calib)
            tot = ens.sum(1)
            lo, hi = np.percentile(tot, [5, 95])
            rows.append(dict(sweep=n, observed=int(d["counts"].sum()), predicted=float(tot.mean()),
                             interval90=[float(lo), float(hi)], covered=bool(lo <= d["counts"].sum() <= hi),
                             crps=r["method_crps"], skill_b2=r["skill_vs_B2_target_rate"]))
        arm = dict(converged=True, ess=float(res.ess), forecasts=rows)
        if tau is not None:
            arm["tau_off_mv"] = np.percentile(res.offset_tau_particles, [5, 50, 95]).tolist()
        out["arms"][name] = arm
    out["seconds"] = time.perf_counter() - t0
    w = out["arms"]["W"]
    print(mask, offsets, diag["sampler"], round(w["ess"]), "crps %.5f" % np.mean([r["crps"] for r in w.get("forecasts", [])] or [np.nan]),
          "cov", sum(r["covered"] for r in w.get("forecasts", [])),
          [(r["observed"], round(r["predicted"], 1), [round(x) for x in r["interval90"]]) for r in w.get("forecasts", [])],
          "tau", np.round(w.get("tau_off_mv", []), 2).tolist(), round(out["seconds"]), flush=True)
    return out


def main():
    with ProcessPoolExecutor(len(FITS)) as ex:
        rows = list(ex.map(job, *zip(*FITS)))
    path = ROOT / "results/e0b_v21_offsets_dev.json"
    path.write_text(json.dumps(dict(status="exploratory, development cell 469803127 only; not adopted", fits=rows),
                               indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path.name)


if __name__ == "__main__":
    main()
