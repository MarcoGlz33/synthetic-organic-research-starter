"""Conditional voltage likelihood on synthetic replicates. No fitting or cohort reads."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e0b_synthetic_check as check
from src import e0b_fit as F


def main():
    z = check.draw_population(1, np.random.default_rng(0))[0]
    template = {"calibration": check.stimulus_template(55)}
    rows = []
    for control in (False, True):
        truth = z.copy()
        if control:
            truth[F.SPACE.names.index("a_pa")] = 0.
        for seed in range(1, 13):
            sweeps = check.make_cell(truth, template, seed=seed)["calibration"]
            for k in (1, 2):
                def ll(tau):
                    point = truth.copy()
                    point[0] = np.log10(tau)
                    return sum(F.voltage_loglik(point, sw) for sw in sweeps[:k])
                best = minimize_scalar(lambda tau: -ll(tau), bounds=(3., 80.), method="bounded")
                if not best.success:
                    raise RuntimeError(best.message)
                rows.append(dict(no_adaptation=control, seed=seed, k=k, peak_ms=best.x,
                                 improvement_over_truth=-best.fun - ll(10 ** truth[0])))
    result = dict(truth=F.SPACE.as_dict(z), rows=rows,
                  description="Voltage log likelihood only, R and E_L held at truth. Seed 1 reproduces smoke.")
    path = ROOT / "results/e0b_synthetic_voltage_profile.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    for control in (False, True):
        for k in (1, 2):
            subset = [r for r in rows if r["no_adaptation"] == control and r["k"] == k]
            peaks = np.array([r["peak_ms"] for r in subset])
            print(subset[0], "median", np.median(peaks), "range", peaks.min(), peaks.max())


if __name__ == "__main__":
    main()
