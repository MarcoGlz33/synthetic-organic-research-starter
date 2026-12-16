"""Audit paired factorial results without fitting or opening recordings."""
from pathlib import Path
from itertools import product
import json
import hashlib
import numpy as np

from e0b_v13_summary import evaluate

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("W","S","S-","S+","Sx3")
METHODS = ("fixed","free")
CONDITIONS = list(product((5,8),(.1,.15),(0.,.2)))


def cell_key(t):
    return t["panel"],t["cell"],tuple(t["condition"]),t["method"]


def audit(data):
    assert data["completed"]
    for file,digest in data["hashes"].items():
        path = next(p for d in ("src","scripts") if (p:=ROOT/d/file).exists())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    previous = [json.loads((ROOT/f"results/e0b_v13_{mode}.json").read_text())
                for mode in ("smoke","full")]
    old = [p for run in previous for p in run["panels"].values()]
    used = {h for p in old for h in p["input_sha256"]}
    hashes = [h for p in data["panels"] for h in p["inputs"]]
    assert len(set(hashes)) == 6 and used.isdisjoint(hashes)
    prior_truths = {tuple(t["truth"][:7]) for p in old for t in p["sources"]+p["targets"]}
    cells = {cell_key(t):t for t in data["targets"]}
    assert len(cells) == len(data["targets"])
    fits, identities, expected = [], set(), set()
    blocked = []
    for i,p in enumerate(data["panels"]):
        for m in METHODS:
            src = p["sources"][m]
            assert len(src)==8
            fits.extend(s["fit"] for s in src)
            failed = any(not s["fit"]["valid"] for s in src)
            assert failed == p[m].get("blocked",False)
            if failed:
                blocked.append([p["name"],m])
            else:
                expected.update((i,j,c,m) for j,c in product(range(3),CONDITIONS))
        for f,g in zip(p["sources"]["fixed"],p["sources"]["free"]):
            assert f["truth"]==g["truth"]
            identities.add(tuple(f["truth"][:7]))
    assert set(cells)==expected
    for i,j in product(range(3),range(3)):
        subset = [v for (a,b,c,m),v in cells.items() if (i,j)==(a,b)]
        truths = {tuple(t["truth"][:8]) for t in subset}
        if not subset:
            continue
        assert len(truths)==1
        identities.add(next(iter(truths))[:7])
        for ms in (5,8):
            assert len({tuple(t["observed"]) for t in subset if t["condition"][0]==ms})==1
    assert identities.isdisjoint(prior_truths)
    for (i,j,c,m),t in cells.items():
        assert ("0" in t["budgets"]) == (c[1:] == (.1,0.))
        for k,b in t["budgets"].items():
            assert set(b["arms"])==set(ARMS)
            for a in b["arms"].values():
                if k!="0":
                    fits.append(a)
                    assert a["valid"] == ("prediction" in a)
                if "prediction" in a:
                    assert [s["observed_spikes"] for s in a["prediction"]["sweeps"]]==t["observed"]
    assert all(x["valid"] == (x["ess"]>=200) for x in fits)
    return cells,dict(distinct_identities=len(identities),new_waveforms=len(hashes),blocked=blocked,
                      fits=len(fits),valid=sum(f["valid"] for f in fits),
                      min_ess=min(f["ess"] for f in fits),
                      worst_weight=max(f["max_weight"] for f in fits))


def comparisons(cells):
    output = []
    for c in CONDITIONS:
        for k in ("0","1","2"):
            if k=="0" and c[1:] != (.1,0.):
                continue
            subset = {m:[cells[i,j,c,m] for i,j in product(range(3),range(3)) if (i,j,c,m) in cells]
                      for m in METHODS}
            stats = {m:evaluate(rows,int(k)) if rows else {} for m,rows in subset.items()}
            paired = {}
            for name in ARMS:
                delta = []
                for i,j in product(range(3),range(3)):
                    if not all((i,j,c,m) in cells for m in METHODS):
                        continue
                    fits = [cells[i,j,c,m]["budgets"][k]["arms"][name] for m in METHODS]
                    if not all("prediction" in f for f in fits):
                        continue
                    scores = [np.mean([s["method_crps"] for s in f["prediction"]["sweeps"]]) for f in fits]
                    if scores[0]>0:
                        delta.append(scores[1]/scores[0]-1)
                paired[name] = dict(n=len(delta), wins=sum(1 for d in delta if d<0),
                                    mean_change=np.mean(delta) if len(delta)==9 else None,
                                    cell_changes=delta)
            output.append(dict(condition=c,budget=int(k),methods=stats,free_vs_fixed=paired))
    return output


def contrasts(rows):
    # Average only matched differences on the same cells. Each factor is
    # averaged over four combinations of the remaining two factors.
    out = []
    for m,k,arm in product(METHODS,(1,2),ARMS):
        relevant = {tuple(r["condition"]):r["methods"][m].get(arm,{}) for r in rows if r["budget"]==k}
        if not all(e.get("pairs")==9 for e in relevant.values()):
            continue
        for idx, label in enumerate(("OU time","recording SD","event jitter")):
            pairs = []
            for c in CONDITIONS:
                if c[idx]!=CONDITIONS[0][idx]:
                    continue
                changed = list(c)
                changed[idx]=CONDITIONS[-1][idx]
                pairs.append((relevant[c],relevant[tuple(changed)]))
            contrasts = {"model":m,"budget":k,"arm":arm,"factor":label}
            for field in ("tau_m_ms","r_mohm","sigma_pa","reset_mv","a_pa","tau_a_ms"):
                contrasts[field]=np.mean([b["recovery"][field]["mae"]-a["recovery"][field]["mae"]
                                         for a,b in pairs])
            out.append(contrasts)
    return out


def main():
    data = json.loads((ROOT/"results/e0b_v13_factorial.json").read_text(encoding="utf8"))
    cells, checks = audit(data)
    rows = comparisons(cells)
    output = dict(audit=checks,seconds=data["seconds"],rows=rows,contrasts=contrasts(rows))
    dest = ROOT/"results/e0b_v13_factorial_summary.json"
    dest.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n", encoding="utf8",newline="\n")
    print(checks)


if __name__=="__main__":
    main()
