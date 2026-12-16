"""Separate generated-only crossed stress experiment. Never edits v1.3 confirmation."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e0b_v13_validation as R
from src import e0b_fit as F
from src import e0b_v13 as M

NS = "v13-factorial-01"
CONDITIONS = list(itertools.product((5,8),(.10,.15),(0.,.2)))
METHODS = ("fixed", "free")


def calibration(z, template, seed, condition):
    """Drive and measurement innovations are paired across the eight conditions."""
    noise_ms, sd, jitter = condition
    p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
    cur, start, bins, _ = template
    current = cur-5e-12
    rng = np.random.default_rng(seed)
    path = R.simulate_stochastic_lif(current, .0001, p, R.CurrentNoise(sigma,noise_ms*.001), rng,
                                    initial_v=min(p.rest_v+p.resistance_ohm*current[0],p.threshold_v-1e-4))
    y = path.voltage_v[1:].reshape(-1,10).mean(1)*1000 + sd*rng.standard_normal(len(cur)//10)
    events = np.zeros(len(cur),bool)
    t = path.spike_times_s
    times = np.clip(t+.001*jitter*rng.standard_normal(len(t)),.0001,len(cur)*.0001)
    events[np.rint(times*1e4).astype(int)-1] = True
    mask = F.spike_mask_1khz(times,len(y),before=.001,after=.005)
    calibration_counts = np.histogram(times,(start+np.arange(bins+1)*200)*.0001)[0]
    return M.Recording(current*1e12,y,events,mask,sd),calibration_counts


def case(i,role,j,condition):
    templates = R.stimuli(NS,i)
    z = R.generator(NS,i,role,j)
    key = (NS,i,role,j)
    records, counts = zip(*(calibration(z,templates[0],R.seed(*key,"sweep",0,rep),condition)
                            for rep in range(2)))
    scenario = "stress" if condition[0] == 8 else "matched"
    y = np.stack([R.simulate(z,templates[1],R.seed(*key,"sweep",1,rep),scenario,False)
                  for rep in range(2)])
    return z, key, templates[1], records, np.stack(counts), y


def source_job(i,j,method):
    z,key,temp,recs,counts,obs = case(i,"source",j,CONDITIONS[0])
    free = method=="free"
    fits,diag = M.estimate(recs,{"W":F.WeakPrior()},R.seed(*key,"fit"),R.N,free_noise=free)
    res = fits["W"]
    row = dict(cell=j,truth=z.tolist(),diagnostics=diag,
               fit=R.summarize(res, np.r_[z,np.log10(5.)] if free else z))
    if res.converged:
        row["prediction"] = R.scores(R.draws_from_fit(res,key),temp,key,obs,counts,None)
    print("source",i,j,method,round(res.ess),flush=True)
    return i,j,method,row,res,obs


def target_job(i,j,condition,method,priors,b1):
    started = time.perf_counter()
    z,base,temp,recs,counts,obs = case(i,"target",j,condition)
    free = method=="free"
    truth = np.r_[z,np.log10(condition[0])] if free else z
    row = dict(panel=i,cell=j,method=method,condition=condition,truth=truth.tolist(),
               observed=obs.sum(1).tolist(),budgets={})
    # No calibration observation enters budget zero. Reuse identical zero forecasts
    # across the four measurement conditions for each OU time and target identity.
    for k in ((0,1,2) if condition[1:]==(.1,0.) else (1,2)):
        key = (*base,k)
        item = dict(arms={})
        if k:
            fits,item["diagnostics"] = M.estimate(recs[:k],priors,R.seed(*key,"fit"),R.N,free_noise=free)
        for name,prior in priors.items():
            if k:
                fit = fits[name]
                arm = R.summarize(fit,truth)
                item["arms"][name] = arm
                if not fit.converged:
                    continue
                draws = R.draws_from_fit(fit,key)
            else:
                draws = M.prior_sample(prior,R.FORECAST,np.random.default_rng(R.seed(*key,"prior")))
                arm = item["arms"][name] = {}
            arm["prediction"] = R.scores(draws,temp,key,obs,counts[:k] if k else None,b1)
        row["budgets"][str(k)] = item
    row["seconds"] = time.perf_counter()-started
    print("target",i,j,condition,method,"seconds",round(row["seconds"]),"minESS",
          round(min(a["ess"] for k in ("1","2") for a in row["budgets"][k]["arms"].values())),flush=True)
    return row


def run():
    output = ROOT/"results"/"e0b_v13_factorial.json"
    if output.exists():
        raise FileExistsError("Do not overwrite the independent factorial experiment")
    started = time.perf_counter()
    result = dict(namespace=NS,completed=False,panels=[],targets=[],final_n=R.N,
                  hashes={Path(x).name:hashlib.sha256(Path(x).read_bytes()).hexdigest()
                          for x in (__file__,M.__file__,R.__file__,R.D.__file__)})
    for i in range(3):
        result["panels"].append(dict(name=R.D.PANELS[i][0],sources={m:[] for m in METHODS},
            inputs=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in R.stimuli(NS,i)]))
    store = {}
    with ProcessPoolExecutor(max_workers=12) as pool:
        jobs = [pool.submit(source_job,i,j,m) for i,j,m in itertools.product(range(3),range(8),METHODS)]
        for task in as_completed(jobs):
            i,j,m,row,res,obs = task.result()
            result["panels"][i]["sources"][m].append(row)
            store[i,j,m] = res,obs
            R.write(output,result)
        pending = []
        for i,panel in enumerate(result["panels"]):
            for m in METHODS:
                panel["sources"][m].sort(key=lambda row:row["cell"])
                fits,y = zip(*(store[i,j,m] for j in range(8)))
                if not all(f.converged for f in fits):
                    panel[m] = {"blocked":True}
                    continue
                priors,panel[m] = M.arms(fits)
                b1 = R.segment_constant_rate(np.vstack(y),R.stimuli(NS,i)[1][3])
                for condition in CONDITIONS:
                    for j in range(3):
                        pending.append(pool.submit(target_job,i,j,condition,m,priors,b1))
        for task in as_completed(pending):
            result["targets"].append(task.result())
            if len(result["targets"]) % 12 == 0:
                R.write(output,result)
    result["targets"].sort(key=lambda t:(t["panel"],t["cell"],t["method"],t["condition"]))
    result["seconds"] = time.perf_counter()-started
    result["completed"] = True
    R.write(output,result)
    print("completed",len(result["targets"]),round(result["seconds"]),flush=True)


if __name__ == "__main__":
    run()
