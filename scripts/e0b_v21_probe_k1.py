"""Scratch probe: k = 1 on dev cell 469803127 with widened noise bounds. Does ESS scale with N, and where is the mode?"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import scripts.e0b_step1b_dev as S
from src import e0b_v17 as v17, e0b_v21 as v21

def job(k, mask, n, seed):
    v17._LOG_SD_BOUND, v17._RHO_HALFWIDTH = 2.0, 0.40
    recs = [S.recording(x, mask)[0] for x in S.NOISE1[:k]]
    fits, g = v21.estimate(recs, S.priors(), seed, n, infer_rho=True, infer_thresh=True, discrepancy=False)
    m = np.array(g["mode"]); r = fits["W_weak"]
    top = np.sort(r.weights)[::-1][:5].round(3).tolist()
    return (k, mask, n, seed, round(r.ess, 1), top, "tau_a %.0f A %.1f gap %.1f reset %.1f" % (10 ** m[4], m[5], m[3], m[7]))

if __name__ == "__main__":
    jobs = [(1, 50, 16384, 1), (1, 50, 16384, 2), (1, 50, 65536, 1), (1, 100, 16384, 1), (2, 100, 16384, 1), (2, 50, 16384, 2)]
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job, *zip(*jobs)):
            print(r, flush=True)
