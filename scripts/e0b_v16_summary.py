"""Verify and summarize the original v1.6 synthetic run without refitting."""
from collections import Counter
import hashlib
from itertools import product
import json
from e0b_v16_validation import DEV, CONFIRM, LEVELS, CONDITIONS, METHODS, REFERENCE, parameters, stimuli, covariance
import numpy as np
from e0b_v13_summary import recovery
from e0b_v14_summary import ARMS, RESULTS, ROOT, measurement, previous, read
from e0b_v16_scores import summarize, compare

PLAN = "6e153ce10d589f3a2c8903e3aafeb80c31d6c0cf2b2c30c54f0327be1dcd1356"
CONTROLS = ("gradual","correlated")


def check(data):
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    assert data["completed"] and data["namespace"]=="v16-confirm-01"
    assert data["final_n"]==16384 and len(data["panels"])==6
    plan = ROOT/"experiments/E0_cell_prior_transfer/e0b_v16_plan.md"
    assert hashlib.sha256(plan.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PLAN
    for name,digest in data["hashes"].items():
        p = next(p for d in ("scripts","src") if (p:=ROOT/d/name).exists())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, name
    old,truth = previous()
    for label in ("v14_full","v15_smoke","v15_full","v16_smoke"):
        prior = read(label)
        for panel in prior["panels"]:
            old.update(panel["inputs"])
            truth.update(tuple(r["truth"][:7]) for src in panel["sources"].values() for r in src)
        truth.update(tuple(t["truth"][:7]) for t in prior["targets"])
    for i in range(6):
        old.update(hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(DEV,i))
        for role,n in (("source",8),("target",3)):
            truth.update(tuple(parameters((DEV,i,role,j))[0][:7]) for j in range(n))
    inputs = [h for p in data["panels"] for h in p["inputs"]]
    assert len(inputs)==len(set(inputs))==12 and old.isdisjoint(inputs)
    identities,observations,annotations = {},{},{}
    fits = {m:[] for m in ("sources_flex","sources_adaptive","flex","adaptive","uncorrected")}
    blocked,expected,seen = [],set(),set()
    missing_sources = set()
    second = {}
    for i,p in enumerate(data["panels"]):
        assert p["inputs"]==[hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(CONFIRM,i)]
        for m in METHODS:
            rows = p["sources"][m]
            assert len(set(r["cell"] for r in rows))==len(rows)
            missing_sources.update((i,j,m) for j in set(range(8))-{r["cell"] for r in rows})
            for r in rows:
                cell = tuple(r["truth"][:7])
                assert identities.setdefault((i,"source",r["cell"]),cell)==cell
                fits["sources_"+m].append(r["fit"])
                assert parameters((CONFIRM,i,"source",r["cell"]))[0].tolist()==r["truth"]
                assert r["diagnostics"]["final_n"]==16384
                assert r["fit"]["valid"]==("prediction" in r)
            failed = len(rows)!=8 or not all(r["fit"]["valid"] for r in rows)
            assert failed==p[m].get("blocked",False)
            if failed:
                blocked.append([i,m])
                continue
            expected.update((i,j,c,m,True) for j,c in product(range(3),CONDITIONS if m=="flex" else REFERENCE))
            if m=="flex":
                expected.update((i,j,c,m,False) for j,c in product(range(3),CONTROLS))
    assert missing_sources=={tuple(e["key"][1:4]) for e in data["errors"] if e["task"]=="source_job"}
    for t in data["targets"]:
        i,j,c,m,correct = key = tuple(t[k] for k in ("panel","cell","condition","method","corrected"))
        assert key in expected and key not in seen
        seen.add(key)
        cell = tuple(t["truth"][:7])
        assert identities.setdefault((i,"target",j),cell)==cell
        identity = (CONFIRM,i,"target",j)
        assert parameters(identity)[0].tolist()==t["truth"]
        assert list(covariance(identity,c))==t["noise_truth"]
        group = "continuous" if c in LEVELS or c in CONTROLS else c
        observed = (t["outcome_hash"],t["observed"])
        assert observations.setdefault((i,j,group),observed)==observed
        if c in LEVELS:
            assert second.setdefault((i,j),t["measurement"][1])==t["measurement"][1]
        assert [r["bins"] for r in t["measurement"]]==[810 if c=="prefix" else 950,950]
        current = stimuli(CONFIRM,i)[0][0]
        for rep,r in enumerate(t["measurement"]):
            scale = LEVELS.get(c,1.) if rep==0 else 1.
            x = (scale*current-5e-12)[:20200+r["bins"]*200]
            assert r["input_hash"]==hashlib.sha256(x.tobytes()).hexdigest()
        labels = [r["supplied"] for r in t["measurement"]]
        assert annotations.setdefault((i,j,c),labels)==labels
        assert set(t["budgets"])==({"0","1","2"} if correct else {"1","2"})
        for k,b in t["budgets"].items():
            assert set(b["arms"])==(set(ARMS) if correct else {"W"})
            if k!="0":
                diag = b["diagnostics"]
                assert diag["final_n"]==16384
                if m in METHODS:
                    assert diag["period"] in ((400,500,600) if diag["family"]=="switching" else (0,))
                    scores = diag["profile"]
                    best = max(scores,key=scores.get)
                    assert diag["family"]==("single" if scores[best]-scores["single"]<8 else best)
                    assert diag["silent"]==all(r["used"]["detected"]==0 for r in t["measurement"][:int(k)])
            for a in b["arms"].values():
                if k!="0":
                    fits[m if correct else "uncorrected"].append(a)
                    assert a["valid"]==("prediction" in a)
                    if a["valid"]:
                        assert len(a["mean_z"])==8
                else:
                    assert "prediction" in a
                if "prediction" in a:
                    for field in ("sweeps","rate_only"):
                        rows = a["prediction"][field]
                        assert [r["observed_spikes"] for r in rows]==t["observed"]
                        for r in rows:
                            assert r["method_crps"]>=0 and "B1_population_rate_crps" in r
                            assert "B0_always_silent_crps" in r
                            assert ("B2_target_rate_crps" in r)==(k!="0")
    missing = sorted(expected-seen)
    assert missing==sorted((*e["key"][1:],e["corrected"]) for e in data["errors"]
                           if e["task"]=="target_job")
    assert len(identities)==len(set(identities.values())) and truth.isdisjoint(identities.values())
    stats = {}
    for m,rows in fits.items():
        assert all(r["valid"]==(r["ess"]>=200.) for r in rows)
        stats[m] = dict(total=len(rows),passed=sum(r["valid"] for r in rows),
                        min_ess=min((r["ess"] for r in rows),default=None),
                        max_weight=max((r["max_weight"] for r in rows),default=None))
    return dict(fits=stats,identities=len(identities),fresh_inputs=len(inputs),
                blocked=blocked,errors=data["errors"],missing_jobs=missing,seconds=data["seconds"])


def diagnostics(group,k):
    entries = [t["budgets"][str(k)] for t in group]
    silent = [b for t,b in zip(group,entries) if not any(
        r["used"]["detected"] for r in t["measurement"][:k])]
    return dict(family=dict(Counter(b["diagnostics"]["family"] for b in entries)),
                optimizer_failures=sum(not b["diagnostics"]["optimizer_success"] for b in entries),
                silent=len(silent),silent_W_valid=sum(b["arms"]["W"]["valid"] for b in silent),
                silent_valid=sum(a["valid"] for b in silent for a in b["arms"].values()),
                silent_total=sum(len(b["arms"]) for b in silent))


def noise_recovery(group,k,condition):
    """Component diagnostics conditional on correctly identified family."""
    switch = condition in ("switching","variable_switch")
    mix = condition in ("mixture","random_mix","offgrid")
    target = "switching" if switch else ("mixture" if mix else "single")
    fields = ["fast_ms","slow_ms"] if switch or mix else ["time_ms"]
    if mix:
        fields.append("fast_share")
    errors = []
    covered = []
    correct_period = 0
    for t in group:
        b = t["budgets"][str(k)]
        fit = b["arms"]["W"]
        if b["diagnostics"]["family"]!=target or not fit["valid"]:
            continue
        if switch:
            correct_period += int(b["diagnostics"]["period"]==t["noise_truth"][2])
        truth = np.array(t["noise_truth"][:len(fields)])
        mean = np.array(fit["noise_mean"])
        interval = np.array(fit["noise90"])
        assert len(mean)==len(fields)
        errors.append(abs(mean-truth))
        covered.append((interval[:,0]<=truth)&(truth<=interval[:,1]))
    result = dict(family=target,n=len(errors),period_correct=correct_period if switch else None)
    if errors:
        for i,name in enumerate(fields):
            result[name] = dict(mae=float(np.mean(errors,axis=0)[i]),
                                inside90=int(np.sum(covered,axis=0)[i]))
    return result


def events(cell):
    return cell["measurement"][0]["used"]["detected"]


def gains(cells):
    for t in cells:
        arms = t["budgets"]["1"]["arms"]
        if all("prediction" in arms[a] for a in ("S","W")):
            w,s = [np.mean([p["method_crps"] for p in arms[a]["prediction"]["sweeps"]])
                   for a in ("W","S")]
            yield (t["panel"],t["cell"]),events(t),float(w),float(w-s)


def scarcity(groups):
    levels = ("quarter","half","three_quarters","continuous")
    cells = [t for c in levels for t in groups[c]]
    results = {}
    for lo,hi,name in [(0,0,"0"),(1,3,"1-3"),(4,10,"4-10"),(11,np.inf,"11+")]:
        rows = [t for t in cells if lo<=events(t)<=hi]
        scores = list(gains(rows))
        complete = len(scores)==len(rows) and len(cells)==72 and bool(rows)
        denom = sum(r[2] for r in scores)
        results[name] = dict(n=len(rows),pairs=len(scores),targets=len({r[0] for r in scores}),
                            wins=sum(r[3]>0 for r in scores),
                            mean_raw_gain=np.mean([r[3] for r in scores]) if complete else None,
                            ratio_gain=sum(r[3] for r in scores)/denom if complete and denom else None)
    repeats = [{i:(n,w,d) for i,n,w,d in gains(groups[c])} for c in ("three_quarters","repeat75")]
    pairs = []
    for i in sorted(repeats[0].keys() & repeats[1].keys()):
        a,b = sorted(r[i] for r in repeats)
        if a[0]==0 and b[0]>0:
            pairs.append(dict(identity=i,events=b[0],silent_gain=a[2],active_gain=b[2]))
    return dict(strata=results,repeat_pairs=pairs,valid_repeats=len(repeats[0].keys() & repeats[1].keys()))


def build(data):
    result = dict(audit=check(data),sources={},conditions={},failures=[],optimizer_warnings=[])
    for m in METHODS:
        src = [r for p in data["panels"] for r in p["sources"][m]]
        result["sources"][m] = recovery([(r["fit"],r["truth"]) for r in src])
        result["sources"][m]["family"] = dict(Counter(r["diagnostics"]["family"] for r in src))
        for i,p in enumerate(data["panels"]):
            for r in p["sources"][m]:
                if not r["diagnostics"]["optimizer_success"]:
                    result["optimizer_warnings"].append([m,i,"source",r["cell"]])
                if not r["fit"]["valid"]:
                    result["failures"].append(dict(method=m,panel=i,cell=r["cell"],
                                                    role="source",ess=r["fit"]["ess"]))
    by_level = {}
    for c in CONDITIONS:
        cells = [t for t in data["targets"] if t["condition"]==c]
        groups = {m:[t for t in cells if t["corrected"] and t["method"]==m]
                  for m in METHODS if m=="flex" or c in REFERENCE}
        flex = groups["flex"]
        by_level[c] = flex
        raw = [t for t in cells if not t["corrected"]]
        item = dict(measurement=measurement(flex),budgets={},
                    true_first=[r["measurement"][0]["used"]["actual"] for r in flex],
                    detected_first=[events(r) for r in flex])
        for k in (0,1,2):
            row = {m:summarize(rows,k) for m,rows in groups.items()}
            s = row["flex"]["S"]
            if s["complete"]:
                leave = [np.mean([d for (j,_),d in zip(s["pair_ids"],s["paired_raw_gain"]) if i!=j])
                         for i in range(6)]
                s["leave_group_out_raw_range"] = [min(leave),max(leave)]
            if "adaptive" in groups:
                row["flex_vs_adaptive"] = {a:compare(flex,groups["adaptive"],k,a) for a in ARMS}
            if k:
                row["diagnostics"] = {m:diagnostics(g,k) for m,g in groups.items()}
                row["components"] = noise_recovery(flex,k,c)
                if c in CONTROLS:
                    row["uncorrected"] = summarize(raw,k)["W"]
                    row["corrected_vs_uncorrected"] = compare(flex,raw,k)
            item["budgets"][str(k)] = row
        result["conditions"][c] = item
        for t in cells:
            for k in ("1","2"):
                b = t["budgets"][k]
                if not b["diagnostics"]["optimizer_success"]:
                    result["optimizer_warnings"].append([t["method"],t["panel"],"target",
                                                         t["cell"],c,t["corrected"],int(k)])
                for name,fit in b["arms"].items():
                    if not fit["valid"]:
                        result["failures"].append(dict(panel=t["panel"],cell=t["cell"],condition=c,
                            method=t["method"],corrected=t["corrected"],budget=int(k),arm=name,
                            ess=fit["ess"],events=sum(m["used"]["detected"] for m in t["measurement"][:int(k)])))
    result["scarcity"] = scarcity(by_level)
    return result


if __name__=="__main__":
    report = build(read("v16_full"))
    dest = RESULTS/"e0b_v16_summary.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(report["audit"])
