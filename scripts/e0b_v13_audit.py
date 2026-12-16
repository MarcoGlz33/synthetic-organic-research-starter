"""Read-only checks of the completed full synthetic validation artifact."""
import hashlib
import json
from pathlib import Path

from e0b_v13_summary import ROOT, summarize


def audit(data, smoke):
    assert data["completed"] and smoke["completed"]
    assert data["namespace"] != smoke["namespace"]
    assert data["code_sha256"] == smoke["code_sha256"]
    for name,digest in data["code_sha256"].items():
        file = next(path for folder in ("scripts","src") if (path := ROOT/folder/name).exists())
        assert hashlib.sha256(file.read_bytes().replace(b"\r\n",b"\n")).hexdigest() == digest
    inputs = [h for run in (data,smoke) for p in run["panels"].values() for h in p["input_sha256"]]
    assert len(inputs) == len(set(inputs)) == 12
    identities = set()
    forecasts = 0
    for run in (data,smoke):
        for p in run["panels"].values():
            assert len(p["sources"]) == 8
            for r in p["sources"]:
                assert tuple(r["truth"]) not in identities
                identities.add(tuple(r["truth"]))
                assert bool(r["fit"]["valid"]) == (r["fit"]["ess"] >= 200)
                assert ("prediction" in r) == r["fit"]["valid"]
            if p.get("blocked"):
                assert not p["targets"] and not all(r["fit"]["valid"] for r in p["sources"])
                continue
            assert len(p["targets"]) == (9 if run is data else 3)
            for j in set(t["cell"] for t in p["targets"]):
                rows = [t for t in p["targets"] if t["cell"] == j]
                assert {r["scenario"] for r in rows} == {"matched","reset8","stress"}
                assert len({tuple(r["truth"][:7]) for r in rows}) == 1
                t = tuple(next(r["truth"] for r in rows if r["scenario"]=="matched"))
                assert t not in identities
                identities.add(t)
            for t in p["targets"]:
                counts = set()
                assert set(t["budgets"]) == {"0","1","2"}
                for k,b in t["budgets"].items():
                    arms = {"W","S","S-","S+","Sx3"}
                    if k == "0":
                        arms.update({"oracle","oracle-"})
                    elif t["scenario"] != "reset8":
                        arms.add("W_free_noise")
                    assert set(b["arms"]) == arms
                    for name,r in b["arms"].items():
                        if k != "0":
                            assert r["valid"] == (r["ess"] >= 200.)
                            assert r["valid"] == ("prediction" in r)
                        if "prediction" not in r:
                            continue
                        if run is data:
                            forecasts += 1
                        for kind in ("sweeps","rate_only"):
                            rows = r["prediction"][kind]
                            assert len(rows) == 2
                            counts.add(tuple(v["observed_spikes"] for v in rows))
                            for v in rows:
                                assert v["method_crps"] >= 0 and "B1_population_rate_crps" in v
                                assert ("B2_target_rate_crps" in v) == (k!="0")
                assert len(counts) == 1
    assert summarize(data) == json.loads((ROOT/"results/e0b_v13_full_summary.json").read_text())
    print(len(inputs),"unique inputs across runs,",len(identities),"distinct source and target identities,",
          forecasts,"valid full-run target forecasts, summary reproduced")


if __name__ == "__main__":
    audit(*(json.loads((ROOT/f"results/e0b_v13_{name}.json").read_text()) for name in ("full","smoke")))

