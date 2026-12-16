"""Generated-only E0b v1.3. No recording reader is called."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import time
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import e0b_fit as F
from src import e0b_v13 as M
from src.stochastic import simulate_stochastic_lif, CurrentNoise
from src.e0b import score_target
from src.scoring import segment_constant_rate
from scripts import e0b_synthetic_investigation as D

DEV = "v13-dev"
CONFIRM = "v13-confirm-01"
SCENARIOS = ("matched", "reset8", "stress")
N = 16384
FORECAST = 200


def seed(*keys):
    return F.seed_for("generated", *keys)


def generator(ns, i, role, j):
    rng = np.random.default_rng(seed(ns, i, role, j, "population"))
    z = D.population(i, 1, seed(ns, i, role, j, "parameters"))[0]
    # Independent within-cell reset variation. This nuisance is never transferred.
    return np.r_[z, np.clip(rng.normal(0., 1.), -3., 3.)]


def stimuli(ns, i):
    return [D.template(seed(ns, i, "current", k), (1., 1.25, .8)[i]) for k in range(2)]


def simulate(truth, template, seed_value, scenario, calibration):
    cur, start, n, seg = template
    current = cur-5e-12
    p, sigma = F.to_model_parameters(truth[:7], reset_offset_mv=truth[7])
    rng = np.random.default_rng(seed_value)
    stress = scenario == "stress"
    noise = CurrentNoise(sigma, .008 if stress else .005)
    sd = .15 if stress else .1
    path = simulate_stochastic_lif(current, .0001, p, noise, rng,
                                 initial_v=min(p.rest_v+p.resistance_ohm*current[0],p.threshold_v-1e-4))
    times = path.spike_times_s
    counts = np.histogram(times, (start+np.arange(n+1)*200)*.0001)[0]
    if not calibration:
        return counts
    voltage = path.voltage_v[1:].reshape(-1,10).mean(1)*1000 + rng.normal(0., sd, len(current)//10)
    if stress:
        times = np.clip(times+rng.normal(0., .0002, len(times)), .0001, len(current)*.0001)
    events = np.zeros(len(current), bool)
    events[np.rint(times*10000).astype(int)-1] = True
    keep = F.spike_mask_1khz(times, len(voltage), before=.001, after=.005)
    record = M.Recording(current*1e12, voltage, events, keep, sd)
    # The same detected events define the evidence for the target-rate baseline.
    return record, np.histogram(times, (start+np.arange(n+1)*200)*.0001)[0]


def generate(ns, i, role, j, scenario, templates):
    truth = generator(ns, i, role, j)
    if scenario == "reset8":
        truth[7] = min(8., truth[3]-.01)
    def pair(k):
        return [simulate(truth, templates[k], seed(ns,i,role,j,"sweep",k,r), scenario, k==0)
                for r in range(2)]
    records, counts = zip(*pair(0))
    return truth, records, np.stack(counts), np.stack(pair(1))


def summarize(result, truth):
    row = dict(ess=result.ess, valid=result.converged, max_weight=float(result.weights.max()))
    if result.converged:
        x, w = result.particles, result.weights
        mu = w@x
        sd = np.sqrt(w@((x-mu)**2))
        row.update(mean_z=mu.tolist(), sd_z=sd.tolist(), error_sd=((mu-truth)/sd).tolist(),
                   truth_cdf=(w@(x <= truth)).tolist())
    return row


def forecast(draws, template, seed_value):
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
        rng = np.random.default_rng(seed(seed_value,j))
        rng.standard_normal(out=normals)
        _counter(cur, normals, sigma*rng.standard_normal(), rho, sigma*np.sqrt(1-rho*rho),
                 v, .0001, p.rest_v, p.resistance_ohm, p.threshold_v, p.reset_v, p.refractory_s,
                 p.adaptation_increment_a, np.exp(-.0001/p.tau_m_s), np.exp(-.0001/p.tau_a_s),
                 10000, 200, out[j])
    return out


_counter = None


def scores(draws, template, key, observed, calib, b1):
    raw, rate_only = [], []
    for rep, y in enumerate(observed):
        ens = forecast(draws, template, seed(*key, "prediction", rep))
        for rows, pred in ((raw, ens), (rate_only, segment_constant_rate(ens, template[3]))):
            row = score_target(pred, y, template[3], calibration_counts=calib, population_rate=b1)
            row["predicted_spikes"] = float(ens.sum(1).mean())
            rows.append(row)
    return dict(sweeps=raw, rate_only=rate_only)


def draws_from_fit(res, key):
    # Shared uniforms for all arms in the common proposal's original order.
    rng = np.random.default_rng(seed(*key, "resample"))
    idx = rng.choice(len(res.particles), FORECAST, p=res.weights)
    return res.particles[idx]


def fit_source(job):
    ns, i, j, n = job
    start = time.perf_counter()
    templates = stimuli(ns, i)
    truth, recs, counts, observed = generate(ns,i,"source",j,"matched",templates)
    key = (ns,i,"source",j)
    fit, diagnostics = M.estimate(recs, {"W":F.WeakPrior()}, seed(*key,"fit"), n)
    res = fit["W"]
    item = dict(cell=j, truth=truth.tolist(), diagnostics=diagnostics, fit=summarize(res,truth),
                events=[int(r.events.sum()) for r in recs], masked=[float(1-r.usable.mean()) for r in recs])
    if res.converged:
        item["prediction"] = scores(draws_from_fit(res,key),templates[1],key,observed,counts,None)
    item["seconds"] = time.perf_counter()-start
    print("source",i,j,"ESS",round(res.ess),"sec",round(item["seconds"]),flush=True)
    return i,item,res,observed


def oracle_draws(i, key):
    # Generated population law, without access to this target's parameters.
    z = D.population(i,FORECAST,seed(*key,"oracle"))
    rng = np.random.default_rng(seed(*key,"offset"))
    return np.c_[z, np.clip(rng.normal(0.,1.,FORECAST),-3.,3.)]


def fit_target(job):
    ns, i, j, scenario, priors, b1, n = job
    start = time.perf_counter()
    templates = stimuli(ns,i)
    truth, recs, counts, observed = generate(ns,i,"target",j,scenario,templates)
    cell = dict(cell=j, scenario=scenario, truth=truth.tolist(), budgets={},
                events=[int(r.events.sum()) for r in recs], masked=[float(1-r.usable.mean()) for r in recs])
    for k in (0,1,2):
        key = (ns,i,"target",j,k)
        row = {"arms":{}}
        draws = {}
        if k:
            results, row["diagnostics"] = M.estimate(recs[:k],priors,seed(*key,"fit"),n)
            for name,res in results.items():
                row["arms"][name] = summarize(res,truth)
                if res.converged:
                    draws[name] = draws_from_fit(res,key)
        else:
            for name,prior in priors.items():
                draws[name] = M.prior_sample(prior,FORECAST,np.random.default_rng(seed(*key,"prior")))
            draws["oracle"] = oracle_draws(i,key)
            draws["oracle-"] = draws["oracle"].copy()
            draws["oracle-"][:,3] = np.minimum(45.,draws["oracle-"][:,3]+5.)
            draws["oracle-"][:,5] = np.minimum(300.,draws["oracle-"][:,5]+.6*D.PANELS[i][1])
        if k and scenario in ("matched","stress"):
            trial, row["noise_diagnostics"] = M.estimate(
                recs[:k],{"W":F.WeakPrior()},seed(*key,"sensitivity"),n,free_noise=True)
            sensitivity = trial["W"]
            row["arms"]["W_free_noise"] = summarize(
                sensitivity, np.r_[truth, np.log10(8. if scenario == "stress" else 5.)])
            if sensitivity.converged:
                draws["W_free_noise"] = draws_from_fit(sensitivity,key)
        for name,z in draws.items():
            row["arms"].setdefault(name,{})["prediction"] = scores(
                z,templates[1],key,observed,counts[:k] if k else None,b1)
        cell["budgets"][str(k)] = row
        print("target",i,j,scenario,k,"min ESS",round(min((v.get("ess",0) for v in row["arms"].values()))),
              "sec",round(time.perf_counter()-start),flush=True)
    cell["seconds"] = time.perf_counter()-start
    return i,cell


def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):
        return [clean(v) for v in data]
    if isinstance(data,(float,np.floating)) and not np.isfinite(data):
        return None
    return data


def write(path, output):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(output),allow_nan=False,indent=2)+"\n",encoding="utf8",newline="\n")
    tmp.replace(path)


def run(mode):
    from concurrent.futures import as_completed
    ns = CONFIRM if mode == "full" else DEV
    path = ROOT/"results"/f"e0b_v13_{mode}.json"
    if mode == "full" and path.exists():
        raise FileExistsError("Keep the first confirmation artifact and use a new namespace for a new study")
    start = time.perf_counter()
    n = N if mode != "quick" else 2048
    panels = range(3) if mode != "quick" else (0,)
    sources = {i:{} for i in panels}
    out = dict(namespace=ns, final_n=n, forecast=FORECAST, completed=False, panels={},
               code_sha256={p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                            for p in (Path(__file__),Path(M.__file__),Path(D.__file__),Path(F.__file__))})
    for i in panels:
        out["panels"][str(i)] = dict(name=D.PANELS[i][0],sources=[],targets=[],
            input_sha256=[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(ns,i)])
    with ProcessPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fit_source,(ns,i,j,n)) for i in panels for j in range(8)]
        for task in as_completed(futures):
            i,item,res,obs = task.result()
            sources[i][item["cell"]] = (res,obs)
            panel = out["panels"][str(i)]
            panel["sources"].append(item)
            panel["sources"].sort(key=lambda r:r["cell"])
            write(path,out)
        jobs = []
        for i in panels:
            panel = out["panels"][str(i)]
            fits,obs = zip(*(sources[i][j] for j in range(8)))
            if not all(r.converged for r in fits):
                panel["blocked"] = "One or more source fits failed"
                continue
            priors, panel["learned"] = M.arms(fits)
            b1 = segment_constant_rate(np.vstack(obs),stimuli(ns,i)[1][3])
            for j in range(3 if mode=="full" else 1):
                for scenario in SCENARIOS:
                    jobs.append(pool.submit(fit_target,(ns,i,j,scenario,priors,b1,n)))
        for task in as_completed(jobs):
            i,item = task.result()
            panel = out["panels"][str(i)]
            panel["targets"].append(item)
            panel["targets"].sort(key=lambda r:(r["cell"],r["scenario"]))
            write(path,out)
    out["elapsed_s"] = time.perf_counter()-start
    out["completed"] = True
    out["all_fits_valid"] = all("blocked" not in p and all(
        a.get("valid",True) for cell in p["targets"] for b in cell["budgets"].values()
        for a in b["arms"].values()) for p in out["panels"].values())
    write(path,out)
    print("wrote",path.name,"elapsed",round(out["elapsed_s"]), "valid fits",out["all_fits_valid"])
    if not out["all_fits_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["quick","smoke","full"])
    run(parser.parse_args().mode)
