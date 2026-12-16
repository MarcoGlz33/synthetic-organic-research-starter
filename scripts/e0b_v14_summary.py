"""Verify the generated-only v1.4 artifact, then summarize paired results."""
import hashlib
import json
from pathlib import Path
from itertools import product
import numpy as np
from e0b_v13_summary import evaluate, recovery

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
CONDITIONS = ("continuous","mixture","switching","correlated")
METHODS = ("free","fixed")
ARMS = ("W","S","S-","S+","Sx3")


def read(label):
    return json.loads((RESULTS/f"e0b_{label}.json").read_text(encoding="utf8"))


def previous():
    inputs, truth = set(), set()
    for label in ("v13_smoke","v13_full","v13_factorial","v14_smoke"):
        run = read(label)
        if isinstance(run["panels"],dict):
            for panel in run["panels"].values():
                inputs.update(panel["input_sha256"])
                truth.update(tuple(r["truth"][:7]) for r in panel["sources"]+panel["targets"])
        else:
            for panel in run["panels"]:
                inputs.update(panel["inputs"])
                truth.update(tuple(r["truth"][:7]) for r in panel["sources"]["free"])
            truth.update(tuple(r["truth"][:7]) for r in run["targets"])
    return inputs,truth


def check(data):
    assert data["completed"] and data["namespace"]=="v14-confirm-01"
    assert data["final_n"] == 16384 and len(data["panels"])==6
    for file,digest in data["hashes"].items():
        path = next(p for d in ("src","scripts") if (p:=ROOT/d/file).exists())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    plan = ROOT/"experiments/E0_cell_prior_transfer/e0b_v14_plan.md"
    assert hashlib.sha256(plan.read_bytes().replace(b"\r\n",b"\n")).hexdigest() == (
        "a699cd13f59a4615e6a6004c1e604e7f98124cd7cb2b7a69cded937ed55be1ec")
    old_inputs, old_truth = previous()
    hashes = [h for p in data["panels"] for h in p["inputs"]]
    assert len(set(hashes))==12 and old_inputs.isdisjoint(hashes)
    identities = {}
    fits = {"sources":[],"free":[],"fixed":[],"uncorrected":[]}
    expected, seen, blocked = set(),set(),[]
    for i,p in enumerate(data["panels"]):
        for m in METHODS:
            src = p["sources"][m]
            for s in src:
                key = (i,"source",s["cell"])
                t = tuple(s["truth"][:7])
                assert identities.setdefault(key,t)==t
                fits["sources"].append(s["fit"])
                assert s["fit"]["valid"]==("prediction" in s)
            failed = len(src)!=8 or not all(s["fit"]["valid"] for s in src)
            assert failed==p[m].get("blocked",False)
            if failed:
                blocked.append([i,m])
            else:
                expected.update((i,j,c,m,True) for j,c in product(range(3),CONDITIONS))
                if m=="free":
                    expected.update((i,j,c,m,False) for j,c in product(range(3),("continuous","correlated")))
    obs = {}
    for t in data["targets"]:
        i,j,c,m,correct = (t[k] for k in ("panel","cell","condition","method","corrected"))
        key = (i,j,c,m,correct)
        assert key not in seen and key in expected
        seen.add(key)
        identity = tuple(t["truth"][:7])
        assert identities.setdefault((i,"target",j),identity)==identity
        assert obs.setdefault((i,j,"continuous" if c=="correlated" else c),t["observed"])==t["observed"]
        assert (t["tau"] is None)==(c in ("mixture","switching"))
        assert set(t["budgets"])==({"0","1","2"} if correct else {"1","2"})
        for k,b in t["budgets"].items():
            assert set(b["arms"]) == (set(ARMS) if correct else {"W"})
            for name,a in b["arms"].items():
                if k!="0":
                    fits[m if correct else "uncorrected"].append(a)
                    assert ("prediction" in a)==a["valid"]
                if "prediction" in a:
                    for field in ("sweeps","rate_only"):
                        scoring = a["prediction"][field]
                        assert [s["observed_spikes"] for s in scoring]==t["observed"]
                        for s in scoring:
                            assert s["method_crps"]>=0 and "B1_population_rate_crps" in s
                            assert ("B2_target_rate_crps" in s)==(k!="0")
    missing = sorted(expected-seen)
    reported = sorted((e["key"][1],e["key"][2],e["key"][3],e["key"][4])
                      for e in data["errors"] if e["task"]=="target_job")
    assert [key[:4] for key in missing]==reported
    assert len(identities)==len(set(identities.values()))
    assert old_truth.isdisjoint(identities.values())
    stats = {}
    for name,rows in fits.items():
        assert all(r["valid"]==(r["ess"]>=200) for r in rows)
        stats[name]=dict(total=len(rows), passed=sum(r["valid"] for r in rows),
                         min_ess=min((r["ess"] for r in rows),default=None),
                         max_weight=max((r["max_weight"] for r in rows),default=None))
    return dict(fits=stats,identities=len(identities),fresh_inputs=len(hashes),blocked=blocked,
                errors=data["errors"],missing_jobs=missing,seconds=data["seconds"])


def with_truth(row):
    z = row["truth"].copy()
    if row["method"]=="free" and row["tau"] is not None:
        z.append(float(np.log10(row["tau"])))
    return dict(row,truth=z)


def measurement(cells):
    items = [r for cell in cells for r in cell["measurement"]]
    if not items:
        return {}
    rel = np.array([r["estimate"]["block_sd"]/r["block_sd"]-1 for r in items])
    out = dict(sweeps=len(items),block_sd_median_relative_error=float(np.median(abs(rel))),
               block_sd_bias_fraction=rel.mean(),mask=np.mean([r["masked"] for r in items]))
    for m in ("supplied","used"):
        totals = {k:sum(s[m][k] for s in items) for k in ("actual","detected","matched","missed","extra","sum_abs_ms")}
        totals.update(timing_mae_ms=totals["sum_abs_ms"]/max(1,totals["matched"]),
                      recall=totals["matched"]/max(1,totals["actual"]),
                      precision=totals["matched"]/max(1,totals["detected"]))
        out[m] = totals
    return out


def summarize(cells,k,expected):
    rows = [with_truth(r) for r in cells]
    if not rows:
        return {}
    stats = evaluate(rows,k)
    for name,a in stats.items():
        a["expected"] = expected
        if len(rows)!=expected:
            a["mean_relative_vs_W"]=None
            for key,item in a.items():
                if key.startswith("direct_vs_"):
                    item["mean_delta_over_W"]=None
        a["pair_ids"]=[[r["panel"],r["cell"]] for r in rows if all(
            "prediction" in r["budgets"][str(k)]["arms"][n] for n in (name,"W"))]
        a["complete_panel"] = len(a["pair_ids"])==expected
        if k:
            a["recovery"] = recovery([(r["budgets"][str(k)]["arms"][name],r["truth"]) for r in rows])
    return stats


def paired(left,right,k,name,expected=18):
    def collect(cells):
        out = {}
        for t in cells:
            a = t["budgets"][str(k)]["arms"][name]
            if "prediction" in a:
                out[t["panel"],t["cell"]] = np.mean([s["method_crps"] for s in a["prediction"]["sweeps"]])
        return out
    a,b = collect(left),collect(right)
    changes = [a[x]/b[x]-1 for x in sorted(a.keys()&b.keys()) if b[x]>0]
    return dict(n=len(changes),wins=sum(1 for v in changes if v<0),
                mean_relative=np.mean(changes) if len(changes)==expected else None,
                paired_changes=changes)


def build(data):
    summary = dict(audit=check(data),sources={},conditions={})
    for method in METHODS:
        src = [s for p in data["panels"] for s in p["sources"][method]]
        summary["sources"][method] = recovery([(s["fit"],s["truth"]+(
            [np.log10(s["tau"])] if method=="free" else [])) for s in src])
    for c in CONDITIONS:
        subset = [t for t in data["targets"] if t["condition"]==c]
        groups = {m:[t for t in subset if t["method"]==m and t["corrected"]] for m in METHODS}
        raw = [t for t in subset if not t["corrected"]]
        result = dict(measurement=measurement(groups["free"]),budgets={})
        for k in (0,1,2):
            row = {m:summarize(group,k,18) for m,group in groups.items()}
            row["free_vs_fixed"] = {a:paired(groups["free"],groups["fixed"],k,a) for a in ARMS}
            if k and raw:
                row["uncorrected"] = summarize(raw,k,18)
                row["corrected_vs_uncorrected"] = paired(groups["free"],raw,k,"W")
            result["budgets"][str(k)] = row
        summary["conditions"][c]=result
    summary["failures"] = []
    for t in data["targets"]:
        for k in ("1","2"):
            for name,a in t["budgets"][k]["arms"].items():
                if not a["valid"]:
                    summary["failures"].append(dict(
                        panel=t["panel"],cell=t["cell"],method=t["method"],condition=t["condition"],
                        corrected=t["corrected"],budget=int(k),arm=name,ess=a["ess"],
                        calibration_events=sum(r["used"]["detected"] for r in t["measurement"][:int(k)])))
    return summary


if __name__=="__main__":
    summary = build(read("v14_full"))
    dest = RESULTS/"e0b_v14_summary.json"
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(summary["audit"])
