"""Dry run of the DRAFT v0.1 QC rule (src/qc.py). Changes no split or protocol.

Development cell 469803127: parts A, B and C, on its noise sweeps.
Cohort (split_manifest.json): parts A and B from Allen sweep metadata only.
Response fields are stripped as each record is loaded, so no cohort spike
count or peak deflection is read. Part C needs cohort responses and stays
pending until the rule is frozen.

Writes results/qc_dry_run.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qc import (  # noqa: E402
    STATE_FLAG_THRESHOLDS,
    calibration_consistency,
    state_flags,
    strip_response_fields,
    sweep_qc,
)

BUDGETS = (1, 2)


def load_qc_metadata(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["msg"]
    return {r["sweep_number"]: strip_response_fields(r) for r in rows}


def evaluate(meta, calibration, prediction):
    out = {"sweep_qc": {}, "state_flags": {}}
    for n in list(calibration) + list(prediction):
        r = sweep_qc(meta[n]) if n in meta else None
        out["sweep_qc"][str(n)] = ({"passed": False, "failures": ["no metadata"]} if r is None
                                   else {"passed": r.passed, "failures": r.failures})
    for k in BUDGETS:
        calib = [meta[n] for n in calibration[:k] if n in meta]
        rows = {}
        for n in prediction:
            if n not in meta:
                continue
            r = state_flags(calib, meta[n])
            rows[str(n)] = {"flagged": not r.passed, "flags": r.failures,
                            "pre_vm_shift_mv": r.values.get("pre_vm_mv_shift"),
                            "bias_shift_pa": r.values.get("leak_pa_shift")}
        out["state_flags"][f"{k}_calibration_sweeps"] = {"calibration": list(calibration[:k]), "targets": rows}
    return out


def main():
    report = {"rule_version": "DRAFT v0.1", "status": "dry run; nothing excluded or locked",
              "state_flag_thresholds": STATE_FLAG_THRESHOLDS}

    dev_meta = load_qc_metadata(ROOT / "evidence/allen_sweeps_469803127_v2.json")
    dev = evaluate(dev_meta, [55, 57, 59, 61], [56, 58, 60])
    # Part C on the development cell, which is fully inspected development evidence.
    spikes = json.loads((ROOT / "results/e0a/spikes.json").read_text(encoding="utf-8"))["sweeps"]
    a, b = len(spikes["55"]["threshold_times_s"]), len(spikes["57"]["threshold_times_s"])
    c = calibration_consistency(a, b)
    dev["calibration_consistency_2_sweeps"] = {"sweeps": [55, 57], "flagged": not c.passed, **c.values}
    report["development_cell_469803127"] = dev

    split = json.loads((ROOT / "experiments/E0_cell_prior_transfer/split_manifest.json").read_text(encoding="utf-8"))
    cohort, tally = {}, {"cells": 0, "sweeps_checked": 0, "sweeps_failed": 0, "cells_with_failed_sweep": 0,
                         "target_flags_1_sweep": 0, "target_flags_2_sweeps": 0, "targets": 0}
    for group, rows in split["groups"].items():
        for row in rows:
            sid = row["specimen_id"]
            meta = load_qc_metadata(ROOT / f"evidence/cohort_sweeps_{sid}.json")
            res = evaluate(meta, row["calibration_sweeps"], row["prediction_sweeps"])
            res["group"] = group
            res["calibration_consistency_2_sweeps"] = "pending: needs cohort responses after the rule is frozen"
            cohort[str(sid)] = res
            fails = [n for n, r in res["sweep_qc"].items() if not r["passed"]]
            tally["cells"] += 1
            tally["sweeps_checked"] += len(res["sweep_qc"])
            tally["sweeps_failed"] += len(fails)
            tally["cells_with_failed_sweep"] += bool(fails)
            for k in BUDGETS:
                targets = res["state_flags"][f"{k}_calibration_sweeps"]["targets"]
                flagged = sum(t["flagged"] for t in targets.values())
                tally[f"target_flags_{k}_sweep" + ("s" if k > 1 else "")] += flagged
            tally["targets"] += len(row["prediction_sweeps"])
    report["cohort"] = cohort
    report["cohort_tally"] = tally
    (ROOT / "results/qc_dry_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"development_cell": {
        "sweep_qc_failures": {n: r["failures"] for n, r in dev["sweep_qc"].items() if not r["passed"]},
        "state_flags": {k: {t: v["flags"] for t, v in d["targets"].items() if v["flagged"]}
                        for k, d in dev["state_flags"].items()},
        "calibration_consistency": dev["calibration_consistency_2_sweeps"]},
        "cohort_tally": tally}, indent=2))


if __name__ == "__main__":
    main()
