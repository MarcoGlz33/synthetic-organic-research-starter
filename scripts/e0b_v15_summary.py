"""Verify and summarize the original v1.5 synthetic run without refitting."""
from collections import Counter
import hashlib
from itertools import product
import json
import numpy as np
from e0b_v13_summary import recovery
from e0b_v14_summary import ARMS, RESULTS, ROOT, measurement, paired, previous, read, summarize

PLAN = "0ff39498c0dfb68e21aee7c3749218ac9b56d3f1516940edf689b4bcf0a2353d"
METHODS = ("adaptive","free")
CONDITIONS = ("continuous","mixture","switching","correlated","gradual","quiet","offgrid")
CONTROLS = ("gradual","correlated")


def check(data):
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    assert data["completed"] and data["namespace"]=="v15-confirm-01"
    assert data["final_n"]==16384 and len(data["panels"])==6
    plan = ROOT/"experiments/E0_cell_prior_transfer/e0b_v15_plan.md"
    assert hashlib.sha256(plan.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PLAN
    for name,digest in data["hashes"].items():
        p = next(p for d in ("scripts","src") if (p:=ROOT/d/name).exists())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, name
    old,truth = previous()
    for label in ("v14_full","v15_smoke"):
        prior = read(label)
        for panel in prior["panels"]:
            old.update(panel["inputs"])
            truth.update(tuple(r["truth"][:7]) for r in panel["sources"]["free"])
        truth.update(tuple(t["truth"][:7]) for t in prior["targets"])
    inputs = [h for p in data["panels"] for h in p["inputs"]]
    assert len(inputs)==len(set(inputs))==12 and old.isdisjoint(inputs)
    identities,observations,annotations = {},{},{}
    fits = {m:[] for m in ("sources","free","adaptive","uncorrected")}
    blocked,expected,seen = [],set(),set()
    missing_sources = set()
    for i,p in enumerate(data["panels"]):
        for m in METHODS:
            rows = p["sources"][m]
            assert len(set(r["cell"] for r in rows))==len(rows)
            missing_sources.update((i,j,m) for j in set(range(8))-{r["cell"] for r in rows})
            for r in rows:
                cell = tuple(r["truth"][:7])
                assert identities.setdefault((i,"source",r["cell"]),cell)==cell
                fits["sources"].append(r["fit"])
                assert r["fit"]["valid"]==("prediction" in r)
            failed = len(rows)!=8 or not all(r["fit"]["valid"] for r in rows)
            assert failed==p[m].get("blocked",False)
            if failed:
                blocked.append([i,m])
                continue
            expected.update((i,j,c,m,True) for j,c in product(range(3),CONDITIONS))
            if m=="adaptive":
                expected.update((i,j,c,m,False) for j,c in product(range(3),CONTROLS))
    assert missing_sources=={tuple(e["key"][1:4]) for e in data["errors"] if e["task"]=="source_job"}
    for t in data["targets"]:
        i,j,c,m,correct = key = tuple(t[k] for k in ("panel","cell","condition","method","corrected"))
        assert key in expected and key not in seen
        seen.add(key)
        cell = tuple(t["truth"][:7])
        assert identities.setdefault((i,"target",j),cell)==cell
        group = c if c in ("mixture","switching","offgrid") else "continuous"
        assert (t["tau"] is None)==(group!="continuous")
        assert observations.setdefault((i,j,group),t["observed"])==t["observed"]
        labels = [r["supplied"] for r in t["measurement"]]
        assert annotations.setdefault((i,j,c),labels)==labels
        assert set(t["budgets"])==({"0","1","2"} if correct else {"1","2"})
        for k,b in t["budgets"].items():
            assert set(b["arms"])==(set(ARMS) if correct else {"W"})
            if k!="0":
                diag = b["diagnostics"]
                assert diag["final_n"]==16384
                if m=="adaptive":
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


def panel_changes(stats):
    if not stats.get("complete_panel") or stats.get("mean_relative_vs_W") is None:
        return None
    pairs = list(zip(stats["pair_ids"],stats["paired_vs_W"],strict=True))
    changes = [np.mean([d for (p,j),d in pairs if p==i]) for i in range(6)]
    assert np.isclose(np.mean(changes),stats["mean_relative_vs_W"])
    return changes


def build(data):
    out = dict(audit=check(data),sources={},conditions={},failures=[])
    for m in METHODS:
        src = [r for p in data["panels"] for r in p["sources"][m]]
        out["sources"][m] = recovery([(r["fit"],r["truth"]) for r in src])
        out["sources"][m]["family"] = dict(Counter(r["diagnostics"]["family"] for r in src))
    for c in CONDITIONS:
        # The shared recovery function compares only the eight common coordinates.
        cells = [dict(t,tau=None) for t in data["targets"] if t["condition"]==c]
        groups = {m:[t for t in cells if t["corrected"] and t["method"]==m] for m in METHODS}
        raw = [t for t in cells if not t["corrected"]]
        result = dict(measurement={m:measurement(g) for m,g in groups.items()},budgets={})
        shared = set.intersection(*({(t["panel"],t["cell"]) for t in g} for g in groups.values()))
        result["matched_detection"] = {m:measurement([t for t in g if (t["panel"],t["cell"]) in shared])
                                       for m,g in groups.items()}
        for k in (0,1,2):
            row = {m:summarize(g,k,18) for m,g in groups.items()}
            for m in METHODS:
                if "S" in row[m]:
                    row[m]["S"]["panel_relative_vs_W"] = panel_changes(row[m]["S"])
            row["adaptive_vs_free"] = {a:paired(groups["adaptive"],groups["free"],k,a) for a in ARMS}
            if k:
                row["diagnostics"] = {m:diagnostics(g,k) for m,g in groups.items()}
                if raw:
                    row["uncorrected"] = summarize(raw,k,18)
                    row["corrected_vs_uncorrected"] = paired(groups["adaptive"],raw,k,"W")
            result["budgets"][str(k)] = row
        out["conditions"][c] = result
        for t in cells:
            for k in ("1","2"):
                for arm,a in t["budgets"][k]["arms"].items():
                    if not a["valid"]:
                        out["failures"].append(dict(panel=t["panel"],cell=t["cell"],condition=c,
                            method=t["method"],corrected=t["corrected"],budget=int(k),arm=arm,
                            ess=a["ess"],events=sum(r["used"]["detected"] for r in t["measurement"][:int(k)])))
    return out


if __name__=="__main__":
    summary = build(read("v15_full"))
    dest = RESULTS/"e0b_v15_summary.json"
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(summary["audit"])
