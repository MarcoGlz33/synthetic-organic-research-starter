"""Check the stimulus layout of every eligible E0 cohort sweep. Inputs only.

Uses src/nwb1.read_stimulus, which never opens the recorded voltage. For each
eligible cell and its calibration and prediction sweeps (largest eligible
budget in eligibility_lock_raw.json), checks that the layout matches the
audited one (test pulse, three 3 s noise epochs, 19 s scored interval) and
that repeats of the same noise family carry byte-identical stimulus.
Writes results/e0b_stimulus_check.json.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nwb1 import read_stimulus  # noqa: E402
from src.stimulus import noise_layout  # noqa: E402


def main():
    lock = json.loads((ROOT / "experiments/E0_cell_prior_transfer/eligibility_lock_raw.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "experiments/E0_cell_prior_transfer/split_manifest.json").read_text(encoding="utf-8"))
    rows = {r["specimen_id"]: r for g in split["groups"].values() for r in g}
    report, problems = {}, []
    for sid_s, cell in lock["cells"].items():
        sid = int(sid_s)
        if all(b["status"] != "eligible" for b in cell["budgets"].values()):
            continue
        sweeps = rows[sid]["calibration_sweeps"] + rows[sid]["prediction_sweeps"]
        usable = set()
        for b in cell["budgets"].values():
            if b["status"] == "eligible":
                usable |= set(b["calibration_sweeps"]) | set(b["prediction_sweeps"])
        entry, families = {}, {}
        for n in sorted(set(sweeps) & usable | set(rows[sid]["prediction_sweeps"]) & usable):
            try:
                stim, bias, fs, name = read_stimulus(ROOT / f"data/cohort/{sid}.nwb", n, sid)
            except ValueError as e:
                problems.append(f"{sid} sweep {n}: {e}")
                entry[str(n)] = {"ok": False, "error": str(e)}
                continue
            try:
                L = noise_layout(stim, fs)
                layout = {"ok": True, "scored_start_s": L.scored_start / fs,
                          "epochs_s": [[a / fs, b / fs] for a, b in L.epochs],
                          "epoch_mean_pa": [float(stim[a:b].mean() * 1e12) for a, b in L.epochs]}
            except ValueError as e:
                layout = {"ok": False, "error": str(e)}
                problems.append(f"{sid} sweep {n}: {e}")
            digest = hashlib.sha256(stim.tobytes()).hexdigest()
            families.setdefault(name, set()).add(digest)
            entry[str(n)] = {"stimulus_name": name, "sampling_rate_hz": fs, "bias_pa": bias * 1e12,
                             "stimulus_sha256": digest, **layout}
        identical = {fam: len(h) == 1 for fam, h in families.items()}
        for fam, same in identical.items():
            if not same:
                problems.append(f"{sid}: {fam} repeats differ")
        report[sid_s] = {"group": cell["group"], "sweeps": entry, "family_stimulus_identical": identical}
    out = {"checked": len(report), "problems": problems, "cells": report}
    (ROOT / "results/e0b_stimulus_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells_checked": len(report), "problems": problems,
                      "rates": sorted({s["sampling_rate_hz"] for c in report.values() for s in c["sweeps"].values() if "sampling_rate_hz" in s}),
                      "scored_starts": sorted({s["scored_start_s"] for c in report.values() for s in c["sweeps"].values() if s.get("ok")}),
                      "epoch_means_pa": sorted({tuple(round(x) for x in s.get("epoch_mean_pa", [])) for c in report.values()
                                                for s in c["sweeps"].values() if s.get("ok")})}, indent=1))


if __name__ == "__main__":
    main()
