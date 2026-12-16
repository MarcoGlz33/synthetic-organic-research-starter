"""v1.4 synthetic study. No external data or recording readers are used."""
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
from src import e0b_fit as F

DEV = "v14-dev"
CONFIRM = "v14-confirm-01"
CONDITIONS = ("continuous", "mixture", "switching", "correlated")
METHODS = ("free","fixed")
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


def generate_sweep(key, condition, template, rep, calibration, correct):
    z,tau,raw_sd = parameters(key)
    p,sigma = F.to_model_parameters(z[:7],reset_offset_mv=z[7])
    current = template[0]-5e-12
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
    detected = actual[rng.random(len(actual)) >= (.10 if severe else .03)]
    detected = detected + np.rint(rng.normal(0.,4. if severe else 2.,len(detected))).astype(int)
    extra = rng.integers(0,len(current),size=rng.poisson(1.5 if severe else .5))
    labels = np.unique(np.clip(np.r_[detected,extra],0,len(current)-1))
    rec,counts,est = V.prepare(current,raw,labels,template,correct)
    truth_sd = raw_sd*np.sqrt((10+2*sum((10-l)*rho**l for l in range(1,10)))/100)
    info = dict(raw_sd=raw_sd,block_sd=float(truth_sd),rho=rho,estimate=est,
                supplied=V.detection_stats(actual,labels),
                used=V.detection_stats(actual,np.flatnonzero(rec.events)),
                masked=float(1-rec.usable.mean()))
    return rec,counts,info


def case(key,condition,correct=True):
    z,tau,_ = parameters(key)
    cal, pred = stimuli(*key[:2])
    recs,counts,info = zip(*(generate_sweep(key,condition,cal,r,True,correct) for r in range(2)))
    observed = np.stack([generate_sweep(key,condition,pred,r,False,correct) for r in range(2)])
    return z,tau,pred,recs,np.stack(counts),observed,info


def summary(res,z,tau,method,condition):
    truth = np.r_[z,np.log10(tau)] if method=="free" else z
    item = R.summarize(res,truth)
    if condition in ("mixture","switching") and method=="free" and res.converged:
        # There is no ground truth single timescale for these generators.
        item["effective_time_ms"] = 10**item["mean_z"][8]
        for k in ("mean_z","sd_z","error_sd","truth_cdf"):
            item[k] = item[k][:8]
    return item


def source_job(ns,i,j,method,n):
    key = (ns,i,"source",j)
    z,tau,temp,recs,counts,y,meta = case(key,"continuous")
    fits,diag = M.estimate(recs,{"W":F.WeakPrior()},R.seed(*key,"fit"),n,free_noise=method=="free")
    res = fits["W"]
    row = dict(cell=j,truth=z.tolist(),tau=tau,measurement=meta,diagnostics=diag,
               fit=summary(res,z,tau,method,"continuous"))
    if res.converged:
        row["prediction"] = R.scores(R.draws_from_fit(res,key),temp,key,y,counts,None)
    print("source",i,j,method,round(res.ess),flush=True)
    return i,j,method,row,res,y


def target_job(ns,i,j,condition,method,priors,b1,n,correct):
    start = time.perf_counter()
    key = (ns,i,"target",j)
    z,tau,temp,recs,counts,y,meta = case(key,condition,correct)
    row = dict(panel=i,cell=j,condition=condition,method=method,corrected=correct,truth=z.tolist(),
               tau=tau if condition in ("continuous","correlated") else None,
               measurement=meta,observed=y.sum(1).tolist(),budgets={})
    if not correct:
        priors = {"W":priors["W"]}
    for k in ((0,1,2) if correct else (1,2)):
        item = {"arms":{}}
        base = (*key,k)
        if k:
            fits,item["diagnostics"] = M.estimate(recs[:k],priors,R.seed(*base,"fit"),n,
                                                   free_noise=method=="free")
        for name,prior in priors.items():
            if k:
                fit = fits[name]
                arm = summary(fit,z,tau,method,condition)
                item["arms"][name] = arm
                if not fit.converged:
                    continue
                draws = R.draws_from_fit(fit,base)
            else:
                draws = M.prior_sample(prior,R.FORECAST,np.random.default_rng(R.seed(*base,"prior")))
                arm = item["arms"][name] = {}
            arm["prediction"] = R.scores(draws,temp,base,y,counts[:k] if k else None,b1)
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
        return {"task":task.__name__, "key":list(args[:5]), "reason":str(exc)}


def run(mode):
    full = mode=="full"
    ns = CONFIRM if full else DEV
    groups = range(6 if full else 1)
    n = N if full else 4096
    path = ROOT/"results"/f"e0b_v14_{mode}.json"
    if full and path.exists():
        raise FileExistsError("Preserve first confirmation run")
    start = time.perf_counter()
    files = (__file__,M.__file__,R.__file__,V.__file__,F.__file__,R.D.__file__,
             ROOT/"src/e0b_v12.py",ROOT/"src/stochastic.py",ROOT/"src/e0b.py",ROOT/"src/scoring.py")
    result = dict(namespace=ns,final_n=n,completed=False,panels=[],targets=[],errors=[],
                  hashes={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})
    for i in groups:
        result["panels"].append(dict(name=R.D.PANELS[i%3][0],sources={m:[] for m in METHODS},
            inputs=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(ns,i)]))
    store = {}
    with ProcessPoolExecutor(max_workers=12) as pool:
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
                    flags = [True,False] if m=="free" and condition in ("continuous","correlated") else [True]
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
