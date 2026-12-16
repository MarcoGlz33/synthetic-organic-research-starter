"""v1.5 synthetic study. No external data or recording readers are used."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import itertools
import sys
import time
import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e0b_v13_validation as R
from src import e0b_v13 as M
from src import e0b_v14 as V
from src import e0b_fit as F, e0b_v15 as A

DEV = "v15-dev"
CONFIRM = "v15-confirm-01"
CONDITIONS = ("continuous", "mixture", "switching", "correlated", "gradual", "quiet", "offgrid")
METHODS = ("free","adaptive")
N = 16384


def stimuli(ns, i):
    return [R.D.template(R.seed(ns,i,"input",k),(.90,1.05,1.15,1.1,.85,1.2)[i]) for k in range(2)]


def parameters(key):
    ns,i,role,j = key
    rng = np.random.default_rng(R.seed(*key,"cell"))
    z = R.D.population(i%3, 1, R.seed(*key,"params"))[0]
    return np.r_[z, rng.uniform(-3.,3.)], float(rng.uniform(2.5,11.5)), float(rng.uniform(.20,.69))


def process(seed, n, condition, tau):
    """Stationary unit variance in each OU component or switching segment."""
    rng = np.random.default_rng(seed)
    def ou(t):
        r = np.exp(-.1/t)
        e = rng.standard_normal(n)
        e[1:] *= np.sqrt(1-r*r)
        return lfilter([1.],[1.,-r],e)
    if condition == "offgrid":
        return np.sqrt(.4)*ou(1.6) + np.sqrt(.6)*ou(18.)
    if condition == "mixture":
        return np.sqrt(.6)*ou(1.) + np.sqrt(.4)*ou(24.)
    if condition == "switching":
        e = rng.standard_t(4.,n)/np.sqrt(2.)
        y = np.empty(n)
        previous = rng.standard_normal()
        for a in range(0,n,5000):
            rho = np.exp(-.1/(2. if (a//5000)%2==0 else 16.))
            segment = e[a:a+5000]
            values = lfilter([np.sqrt(1-rho*rho)], [1.,-rho],segment,zi=[rho*previous])[0]
            y[a:a+5000] = values
            previous = values[-1]
        return y
    return ou(tau)


def generate_sweep(key, condition, template, rep, calibration, correct, adaptive=False):
    z,tau,raw_sd = parameters(key)
    p,sigma = F.to_model_parameters(z[:7],reset_offset_mv=z[7])
    current = template[0]-5e-12
    if calibration and condition=="quiet" and rep==0:
        current = .25*template[0]-5e-12
    drive = current + sigma*process(R.seed(*key,"drive",rep,calibration),len(current),condition,tau)
    path = R.simulate_stochastic_lif(drive,.0001,p,R.CurrentNoise(0.,.005),
                                    np.random.default_rng(R.seed(*key,"dynamics",rep,calibration)),
                                    initial_v=min(p.rest_v+p.resistance_ohm*current[0],p.threshold_v-1e-4))
    if not calibration:
        edges = (template[1]+np.arange(template[2]+1)*200)*.0001
        return np.histogram(path.spike_times_s,edges)[0]
    rng = np.random.default_rng(R.seed(*key,"measurement",rep))
    severe = condition=="correlated"
    rho = .65 if severe else 0.
    e = rng.standard_normal(len(current))
    e[1:] *= np.sqrt(1-rho*rho)
    raw = path.voltage_v[1:]*1000 + raw_sd*lfilter([1.],[1.,-rho],e)
    actual = np.rint(path.spike_times_s*1e4).astype(int)-1
    if condition=="gradual":
        # Deform only the observed falling edge, preserving measurement noise.
        ramp_rng = np.random.default_rng(R.seed(*key,"ramp",rep))
        clean = path.voltage_v[1:]*1000
        for k in actual:
            width = min(int(ramp_rng.integers(6,19)),len(raw)-k)
            if k:
                raw[k:k+width] += np.linspace(clean[k-1],clean[k],width+1)[1:]-clean[k:k+width]
    detected = actual[rng.random(len(actual)) >= (.10 if severe else .03)]
    detected = detected + np.rint(rng.normal(0.,4. if severe else 2.,len(detected))).astype(int)
    extra = rng.integers(0,len(current),size=rng.poisson(1.5 if severe else .5))
    labels = np.unique(np.clip(np.r_[detected,extra],0,len(current)-1))
    supplied = labels
    if adaptive and correct:
        labels = A.detect(raw,labels,V.estimate_recording_noise(raw)["raw_sd"])
    rec,counts,est = V.prepare(current,raw,labels,template,correct and not adaptive)
    truth_sd = raw_sd*np.sqrt((10+2*sum((10-l)*rho**l for l in range(1,10)))/100)
    info = dict(raw_sd=raw_sd,block_sd=float(truth_sd),rho=rho,estimate=est,
                supplied=V.detection_stats(actual,supplied),
                used=V.detection_stats(actual,np.flatnonzero(rec.events)),
                masked=float(1-rec.usable.mean()))
    return rec,counts,info


def case(key,condition,correct=True,adaptive=False):
    z,tau,_ = parameters(key)
    cal, pred = stimuli(*key[:2])
    recs,counts,info = zip(*(generate_sweep(key,condition,cal,r,True,correct,adaptive) for r in range(2)))
    observed = np.stack([generate_sweep(key,condition,pred,r,False,correct) for r in range(2)])
    return z,tau,pred,recs,np.stack(counts),observed,info


def summary(res,z):
    # Score only coordinates shared by all fitted families.
    item = R.summarize(res, np.r_[z,0.] if res.particles.shape[1]==9 else z)
    if res.converged and len(item["mean_z"])==9:
        item["effective_time_ms"] = 10**item["mean_z"][8]
        for k in ("mean_z","sd_z","error_sd","truth_cdf"):
            item[k] = item[k][:8]
    return item


def estimate(records,priors,seed,n,method):
    if method=="adaptive":
        return A.estimate(records,priors,seed,n)
    fits,diag = M.estimate(records,priors,seed,n,free_noise=True)
    diag["family"] = "single"
    return fits,diag


def forecast(draws, template, seed_value, family):
    """Predict using only held-out current plus independently seeded noise."""
    from src.e0b_v12 import count_kernel
    from numba import njit
    global _counter
    if _counter is None:
        _counter = njit(cache=True, nogil=True)(count_kernel)
    current, start, bins, _ = template
    cur = current[start-10000:start+200*bins]-5e-12
    out = np.zeros((len(draws), bins), dtype=np.int64)

    normals = np.empty(len(cur))
    for j,z in enumerate(draws):
        rho = np.exp(-.1/(10**z[8] if len(z)==9 else 5.))
        p, sigma = F.to_model_parameters(z[:7], reset_offset_mv=z[7])
        v = min(p.rest_v+p.resistance_ohm*cur[0], p.threshold_v-1e-4)
        rng = np.random.default_rng(R.seed(seed_value,j))
        rng.standard_normal(out=normals)
        initial = sigma*rng.standard_normal()
        if family != "single":
            normals[0] = initial/sigma if sigma else 0.
            A.template_noise(normals,rng.standard_normal(len(cur)),family=="switching",start-10000)
            initial, rho = sigma*normals[0], 0.
        _counter(cur, normals, initial, rho, sigma*np.sqrt(1-rho*rho),
                 v, .0001, p.rest_v, p.resistance_ohm, p.threshold_v, p.reset_v, p.refractory_s,
                 p.adaptation_increment_a, np.exp(-.0001/p.tau_m_s), np.exp(-.0001/p.tau_a_s),
                 10000, 200, out[j])
    return out


_counter = None


def scores(draws, template, key, observed, calib, b1, family):
    raw, rate_only = [], []
    for rep, y in enumerate(observed):
        ens = forecast(draws, template, R.seed(*key, "prediction", rep),family)
        for rows, pred in ((raw, ens), (rate_only, R.segment_constant_rate(ens, template[3]))):
            row = R.score_target(pred, y, template[3], calibration_counts=calib, population_rate=b1)
            row["predicted_spikes"] = float(ens.sum(1).mean())
            rows.append(row)
    return dict(sweeps=raw, rate_only=rate_only)


def source_job(ns,i,j,method,n):
    key = (ns,i,"source",j)
    z,tau,temp,recs,counts,y,meta = case(key,"continuous",True,method=="adaptive")
    fits,diag = estimate(recs,{"W":F.WeakPrior()},R.seed(*key,"fit"),n,method)
    res = fits["W"]
    row = dict(cell=j,truth=z.tolist(),tau=tau,measurement=meta,diagnostics=diag,
               fit=summary(res,z))
    if res.converged:
        row["prediction"] = scores(R.draws_from_fit(res,key),temp,key,y,counts,None,diag["family"])
    print("source",i,j,method,round(res.ess),flush=True)
    return i,j,method,row,res,y


def target_job(ns,i,j,condition,method,priors,b1,n,correct):
    start = time.perf_counter()
    key = (ns,i,"target",j)
    z,tau,temp,recs,counts,y,meta = case(key,condition,correct,method=="adaptive")
    row = dict(panel=i,cell=j,condition=condition,method=method,corrected=correct,truth=z.tolist(),
               tau=tau if condition not in ("mixture","switching","offgrid") else None,
               measurement=meta,observed=y.sum(1).tolist(),budgets={})
    if not correct:
        priors = {"W":priors["W"]}
    for k in ((0,1,2) if correct else (1,2)):
        item = {"arms":{}}
        base = (*key,k)
        if k:
            fits,item["diagnostics"] = estimate(recs[:k],priors,R.seed(*base,"fit"),n,
                                                   method)
        for name,prior in priors.items():
            if k:
                fit = fits[name]
                arm = summary(fit,z)
                item["arms"][name] = arm
                if not fit.converged:
                    continue
                draws = R.draws_from_fit(fit,base)
            else:
                draws = M.prior_sample(prior,R.FORECAST,np.random.default_rng(R.seed(*base,"prior")))
                arm = item["arms"][name] = {}
            arm["prediction"] = scores(draws,temp,base,y,counts[:k] if k else None,b1,
                                           item["diagnostics"]["family"] if k else "single")
        row["budgets"][str(k)] = item
    row["seconds"] = time.perf_counter()-start
    print("target",i,j,condition,method,correct,round(row["seconds"]),
          round(min(a["ess"] for k in ("1","2") for a in row["budgets"][k]["arms"].values())),flush=True)
    return row


def guarded(task, args):
    try:
        return task(*args)
    except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print("failure",task.__name__,args[:5],str(exc),flush=True)
        return {"task":task.__name__, "key":list(args[:5]), "corrected":args[-1] if task==target_job else None, "reason":str(exc)}


def run(mode):
    full = mode=="full"
    ns = CONFIRM if full else DEV
    groups = range(6 if full else 1)
    n = N if full else 4096
    path = ROOT/"results"/f"e0b_v15_{mode}.json"
    if full and path.exists():
        raise FileExistsError("Preserve first confirmation run")
    start = time.perf_counter()
    files = (__file__,A.__file__,M.__file__,R.__file__,V.__file__,F.__file__,R.D.__file__,
             ROOT/"src/e0b_v12.py",ROOT/"src/stochastic.py",ROOT/"src/e0b.py",ROOT/"src/scoring.py")
    result = dict(namespace=ns,final_n=n,completed=False,panels=[],targets=[],errors=[],
                  hashes={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})
    for i in groups:
        result["panels"].append(dict(name=R.D.PANELS[i%3][0],sources={m:[] for m in METHODS},
            inputs=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(ns,i)]))
    store = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        jobs = [pool.submit(guarded,source_job,(ns,i,j,m,n))
                for i,j,m in itertools.product(groups,range(8),METHODS)]
        for task in as_completed(jobs):
            response = task.result()
            if isinstance(response,dict):
                result["errors"].append(response)
                continue
            i,j,m,row,res,obs = response
            result["panels"][i]["sources"][m].append(row)
            store[i,j,m] = res,obs
            R.write(path,result)
        pending = []
        for i,panel in enumerate(result["panels"]):
            for m in METHODS:
                panel["sources"][m].sort(key=lambda row:row["cell"])
                if len(panel["sources"][m])!=8 or not all(r["fit"]["valid"] for r in panel["sources"][m]):
                    panel[m] = {"blocked":True}
                    continue
                fits,y = zip(*(store[i,j,m] for j in range(8)))
                priors,panel[m] = M.arms(fits)
                b1 = R.segment_constant_rate(np.vstack(y),stimuli(ns,i)[1][3])
                for condition,j in itertools.product(CONDITIONS,range(3 if full else 1)):
                    flags = [True,False] if m=="adaptive" and condition in ("gradual","correlated") else [True]
                    for flag in flags:
                        pending.append(pool.submit(guarded,target_job,(ns,i,j,condition,m,priors,b1,n,flag)))
        R.write(path,result)
        for task in as_completed(pending):
            response = task.result()
            if "reason" in response:
                result["errors"].append(response)
            else:
                result["targets"].append(response)
            if (len(result["targets"])+len(result["errors"]))%12 == 0:
                R.write(path,result)
    result["targets"].sort(key=lambda t:(t["panel"],t["cell"],t["method"],t["condition"],t["corrected"]))
    result["seconds"] = time.perf_counter()-start
    result["completed"] = True
    R.write(path,result)
    print("completed",len(result["targets"]),round(result["seconds"]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","full"])
    run(parser.parse_args().mode)
