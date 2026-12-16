"""Recompute v1.3 diagnostics from the saved generated-only validation output."""
import argparse
import json
from pathlib import Path
import itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("tau_m_ms","r_mohm","e_l_mv","gap_mv","tau_a_ms","a_pa","sigma_pa","reset_mv","tau_n_ms")


def recovery(rows):
    ok = [(r,t) for r,t in rows if r["valid"]]
    if not ok:
        return {"valid":0,"total":len(rows)}
    mu = np.array([r["mean_z"] for r,t in ok])
    truth = np.array([t for r,t in ok])
    cdf = np.array([r["truth_cdf"] for r,t in ok])
    err = np.array([r["error_sd"] for r,t in ok])
    log_dims = [0,1,4] + ([8] if mu.shape[1] == 9 else [])
    mu[:,log_dims] = 10**mu[:,log_dims]
    truth[:,log_dims] = 10**truth[:,log_dims]
    out = {"valid":len(ok), "total":len(rows)}
    for j,name in enumerate(NAMES[:mu.shape[1]]):
        diff = mu[:,j]-truth[:,j]
        out[name] = dict(bias=diff.mean(), mae=np.abs(diff).mean(),
                         median_abs_sd=np.median(abs(err[:,j])),
                         within_one=int(sum(abs(err[:,j])<=1)),
                         inside90=int(sum((cdf[:,j]>=.05)&(cdf[:,j]<=.95))))
        if j in (4,5):
            out[name]["median_absolute_fraction"] = np.median(abs(diff)/truth[:,j])
    return out


def evaluate(cells, k):
    by_cell = [c["budgets"][str(k)]["arms"] for c in cells]
    result = {}
    for name in sorted(set().union(*(set(a) for a in by_cell))):
        pairs = [(a[name]["prediction"],a["W"]["prediction"]) for a in by_cell
                 if "prediction" in a.get(name,{}) and "prediction" in a["W"]]
        entry = {"pairs":len(pairs),"expected":len(cells)}
        if k:
            fit_rows = []
            for c,a in zip(cells,by_cell):
                if name in a:
                    truth = c["truth"].copy()
                    if name == "W_free_noise":
                        truth.append(np.log10(8. if c["scenario"]=="stress" else 5.))
                    fit_rows.append((a[name],truth))
            entry["recovery"] = recovery(fit_rows)
        result[name] = entry
        if not pairs:
            continue
        def get(p, metric="method_crps", field="sweeps"):
            return np.mean([s[metric] for s in p[field]])
        w = np.array([get(b) for a,b in pairs])
        score = np.array([get(a) for a,b in pairs])
        rate = np.array([get(a,field="rate_only") for a,b in pairs])
        entry.update(mean_crps=score.mean(), W_mean=w.mean(), wins_vs_W=int(sum(score<w)),
                     predicted=np.mean([get(a,"predicted_spikes") for a,b in pairs]),
                     observed=np.mean([get(a,"observed_spikes") for a,b in pairs]),
                     rate_crps=rate.mean(), wins_vs_rate=int(sum(score<rate)),
                     paired_vs_W=[float(x/y-1) if y>0 else None for x,y in zip(score,w)],
                     mean_relative_vs_W=float(np.mean(score/w-1))
                     if np.all(w>0) and len(pairs)==len(cells) else None)
        for ref in ("B0_always_silent","B1_population_rate","B2_target_rate"):
            vals = [s["skill_vs_"+ref] for a,b in pairs for s in a["sweeps"] if "skill_vs_"+ref in s]
            if vals:
                entry[ref] = dict(skill=np.mean(vals) if None not in vals else None,
                                  undefined=vals.count(None))
    for a,b in (("S-","S"),("S+","S"),("Sx3","S"),("oracle-","oracle")):
        if a not in result or b not in result:
            continue
        valid = [x for x in by_cell if all("prediction" in x.get(n,{}) for n in (a,b,"W"))]
        diff = [get(x[a]["prediction"])-get(x[b]["prediction"]) for x in valid]
        ref = [get(x["W"]["prediction"]) for x in valid]
        result[a]["direct_vs_"+b] = dict(pairs=len(diff),wins=int(sum(d<0 for d in diff)),
            mean_delta=np.mean(diff) if diff else None,
            mean_delta_over_W=np.mean(np.array(diff)/ref) if len(diff)==len(cells) and min(ref)>0 else None)
    return result


def summarize(data):
    if not data["completed"]:
        raise ValueError("Incomplete run")
    panels = list(data["panels"].values())
    sources = [s for panel in panels for s in panel["sources"]]
    targets = [t for p in panels for t in p["targets"]]
    diagnostics = [s["diagnostics"] for s in sources]
    checks = [s["fit"] for s in sources]
    sensitivity = []
    for c in targets:
        for k in ("1","2"):
            row = c["budgets"][k]
            diagnostics.append(row["diagnostics"])
            for name, fit in row["arms"].items():
                (sensitivity if name=="W_free_noise" else checks).append(fit)
    def assess(fits):
        return dict(n=len(fits), passed=sum(int(f["valid"]) for f in fits),
                    min_ess=min((f["ess"] for f in fits),default=None),
                    max_particle_weight=max((f["max_weight"] for f in fits),default=None))
    summary = dict(primary=assess(checks), sensitivity=assess(sensitivity),
                   optimizer_warnings=sum(not d["optimizer_success"] for d in diagnostics),
                   sources=recovery([(s["fit"],s["truth"]) for s in sources]),
                   seconds=data["elapsed_s"], populations={}, pooled={})
    for p in panels:
        group = {"blocked":p.get("blocked"), "learned":p.get("learned")}
        if p["targets"]:
            group.update(comparisons=conditions(p["targets"]))
        summary["populations"][p["name"]] = group
    if all("blocked" not in p for p in panels):
        summary["pooled"] = conditions(targets)
    return summary


def conditions(cells):
    return {scenario:{str(k):evaluate([c for c in cells if c["scenario"]==scenario],k)
                      for k in range(3)} for scenario in ("matched","reset8","stress")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","full","quick"])
    mode = parser.parse_args().mode
    path = ROOT/"results"/f"e0b_v13_{mode}.json"
    result = summarize(json.loads(path.read_text(encoding="utf8")))
    dest = path.with_name(path.stem+"_summary.json")
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(result["primary"],result["sensitivity"])
