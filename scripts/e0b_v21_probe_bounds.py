"""Scratch probe: do the stuck recording-noise bounds cause the ESS collapse on dev cell 469803127?"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import scripts.e0b_step1b_dev as S
from src import e0b_v17 as v17, e0b_v21 as v21

def job(k, mask, sd_bound, rho_half, disc):
    v17._LOG_SD_BOUND, v17._RHO_HALFWIDTH = sd_bound, rho_half
    recs = [S.recording(n, mask)[0] for n in S.NOISE1[:k]]
    fits, g = v21.estimate(recs, S.priors(), 7, 16384, infer_rho=True, infer_thresh=True, discrepancy=disc)
    m = np.array(g["mode"]); tn = g["measurement_model"]["tail_names"]
    tail = dict(zip(tn, np.round(m[-len(tn):], 3).tolist()))
    return (k, mask, sd_bound, rho_half, disc, g["family"], {a: round(r.ess, 1) for a, r in fits.items()}, tail,
            round(m[3], 1), round(m[6], 1), round(max(g["profile"].values())))

if __name__ == "__main__":
    jobs = [(k, 50, sb, rh, d) for k in (1, 2) for sb, rh in ((0.32, 0.15), (2.0, 0.40)) for d in (False, True)]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(job, *zip(*jobs)):
            print(r, flush=True)
