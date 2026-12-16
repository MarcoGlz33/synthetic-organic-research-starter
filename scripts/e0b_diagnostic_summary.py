"""Summarize generated-only diagnostic outputs. Run after all stages finish."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANELS = ["base", "fast", "slow"]


def read(name):
    return json.loads((ROOT / f"results/e0b_diagnostic_{name}.json").read_text(encoding="utf8"))


def select(rows, **criteria):
    return [r for r in rows if all(r.get(k, 0) == v for k, v in criteria.items())]


def voltage():
    raw = read("voltage") + read("voltage_stress")
    fixed, joint = [], []
    for amp, mask in ((.25, 0), (1., 0), (3., 0), (1., 100), (1., 250)):
        rows = select(raw, amplitude=amp, mask_ms=mask)
        assert len(rows) == 48
        for model in ("ar1", "ou_known", "ou_free"):
            err = np.array([r[model]["peak_ms"] - 40 for r in rows])
            lr = np.array([r[model]["twice_drop"] for r in rows])
            fixed.append(dict(amplitude=amp, mask=mask, model=model, bias=err.mean(), mae=abs(err).mean(),
                              lag1=np.mean([r["lag1"] for r in rows]), n_lr1=int(sum(lr <= 1)),
                              n_lr384=int(sum(lr <= 3.84))))
    raw = read("joint")
    for inc in (40, 80, 20):
        for mask in (100, 250):
            rows = select(raw, inc=inc, mask=mask)
            assert len(rows) == 24
            for model in ("ar", "ou"):
                err = np.array([[r[model][k] for k in ("tau","el","resistance")] for r in rows]) - [40,-75,350]
                joint.append(dict(inc=inc, mask=mask, model=model, bias=err.mean(0).tolist(),
                                  mae=abs(err).mean(0).tolist(), missing=np.mean([r["missing"] for r in rows]),
                                  n_lr384=sum(r[model]["twice_drop"] <= 3.84 for r in rows)))
    paired = read("paired")
    assert len(paired) == 24
    comparisons = {}
    for label, subset, methods in (("all", paired, ("ar", "ou")),
                                   ("converged", [r for r in paired if r["v12"]], ("ar", "ou", "v12"))):
        comparison = dict(n=len(subset), ou_closer=sum(
            abs(r["ou"]["tau"]-r["truth"]["tau_m_ms"]) < abs(r["ar"]["tau"]-r["truth"]["tau_m_ms"])
            for r in subset))
        for m in methods:
            comparison[m] = {t: np.mean([abs(r[m][t if m == "v12" else k]-r["truth"][t]) for r in subset])
                             for t,k in (("tau_m_ms","tau"), ("r_mohm","resistance"), ("e_l_mv","el"))}
        comparisons[label] = comparison
    return dict(conditional=fixed, joint=joint, paired=comparisons)


def comparison(panel, learned):
    raw = read("oracle_"+panel)
    assert len(raw) == 24
    if learned:
        for a,b in zip(raw, read("learned_"+panel), strict=True):
            assert a["truth"] == b["truth"] and a["cell"] == b["cell"]
            for x,y in zip(a["sweeps"], b["sweeps"], strict=True):
                assert x["observed"] == y["observed"]
                x.update(y)
    obs = np.array([np.mean([s["observed"] for s in r["sweeps"]]) for r in raw])
    means = {a: np.array([np.mean([s[a] for s in r["sweeps"]], axis=0) for r in raw])
             for a in raw[0]["sweeps"][0] if a != "observed"}
    w = means["W"][:,0]
    arms, pairs = {}, {}
    for name, values in means.items():
        loss, count = values.T
        arms[name] = dict(crps=loss.mean(), count=count.mean(), mean_relative_to_W=np.mean(loss/w-1),
                          beats_W=int(sum(loss < w)))
    for a,b in (("oracle_minus","oracle"), ("S-","S"), ("S-","W"), ("S+","S")):
        if a not in means:
            continue
        diff = (means[a][:,0] - means[b][:,0])/w
        pairs[a+"_vs_"+b] = dict(wins=int(sum(diff < 0)), count_correlation=np.corrcoef(diff,obs)[0,1],
                                  triples_won=sum(1 for t in combinations(diff,3) if sum(t)<0))
    return dict(observed=obs.mean(), arms=arms, pairs=pairs)


def sources():
    result = {}
    for panel in PANELS:
        x = read("sources_"+panel)
        assert len(x["fits"]) == 8 and "seconds" in x
        bad = [f["cell"] for f in x["fits"] if not f["converged"]]
        assert (not bad) == (x["learned"] is not None)
        valid = [f["recovery"] for f in x["fits"] if f["converged"]]
        result[panel] = dict(failed=bad, seconds=x["seconds"], n_valid=len(valid),
                             median_error_sd=np.median([np.abs(f["error_sd"]) for f in valid], axis=0).tolist(),
                             median_adaptation_correlation=np.median([f["adaptation_correlation"] for f in valid]),
                             center=x["learned"]["mu_natural"] if not bad else None,
                             forecast=comparison(panel, not bad))
    return result


def adaptation():
    raw = read("discrimination")
    rows = [r for r in raw if len(r["scores"]) == 3]
    a = np.array([[r["scores"][k] for k in ("truth","faster","slower")] for r in rows])
    gap = a[:,0] - np.maximum(a[:,1], a[:,2])
    result = dict(n_comparable=len(rows), no_early_events=sum(r["early"] == 0 for r in rows),
                  correct=(gap>1e-7).sum(0).tolist(), ties=(abs(gap)<1e-7).sum(0).tolist())
    data = read("replay_forecast")
    assert len(data) == 72
    for i, name in enumerate(PANELS+["all"]):
        group = select(data, panel=i) if i < 3 else data
        truth = np.array([[r["truth"]["a_pa"], r["truth"]["tau_a_ms"]] for r in group])
        predictions = [s for r in group for s in r["predictions"]]
        ref = np.array([p["fixed"][0] for p in predictions]).reshape(-1,2).mean(1)
        stats = dict(observed=np.mean([p["observed"] for p in predictions]), fixed_crps=ref.mean(),
                     fixed_count=np.mean([p["fixed"][1] for p in predictions]))
        for m in ("5","100"):
            a = np.array([[r[m]["inc"], r[m]["decay"]] for r in group])
            loss, count = np.array([p[m] for p in predictions]).T
            cell_loss = loss.reshape(-1,2).mean(1)
            stats[m] = dict(median_estimate=np.median(a,0).tolist(),
                            median_absolute_relative_error=np.median(abs(a/truth-1),0).tolist(),
                            within_panel_correlation=[np.corrcoef(x,y)[0,1] for x,y in zip(a.T,truth.T)],
                            boundary=int(sum((a[:,1]<10.1)|(a[:,1]>499.9)|(a[:,0]<=0)|(a[:,0]>=300))),
                            crps=loss.mean(), count=count.mean(), wins=int(sum(cell_loss<ref)),
                            mean_relative_to_fixed=np.mean(cell_loss/ref-1))
        result[name] = stats
    result["reset"] = []
    for offset in (0,8):
        rows = select(read("reset"), reset=offset)
        assert len(rows) == 24
        truth = np.array([[r["truth"]["a_pa"],r["truth"]["tau_a_ms"]] for r in rows])
        for m in ("fixed","estimated"):
            a = np.array([[r[m]["inc"],r[m]["decay"],r[m]["offset"]] for r in rows])
            result["reset"].append(dict(offset=offset, model=m, median_estimate=np.median(a[:,2]),
                                        median_absolute_relative_error=np.median(abs(a[:,:2]/truth-1),0).tolist()))
    return result


if __name__ == "__main__":
    output = dict(voltage=voltage(), panels=sources(), adaptation=adaptation())
    path = ROOT/"results/e0b_diagnostic_summary.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
