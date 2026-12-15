"""Apply the frozen QC rule v1.0 at the metadata stage and write the eligibility lock.

Development cell 469803127: parts A, B and C.
Cohort (split_manifest.json): parts A and B from Allen sweep metadata only.
Response fields are stripped as each record is loaded, so no cohort spike
count or peak deflection is read. Three items stay pending until each cohort
NWB file is downloaded: Allen cell-level criteria, the NWB bias-current
fallback for sweeps without ``leak_pa``, and Part C.

Writes:
  experiments/E0_cell_prior_transfer/eligibility_lock.json   per-cell summary
  results/qc_metadata_stage.json                             full detail
Refuses to overwrite an existing lock unless --relock is given.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qc import (  # noqa: E402
    RULE_VERSION,
    STATE_FLAG_THRESHOLDS,
    calibration_consistency,
    state_flags,
    strip_response_fields,
    sweep_qc,
)

BUDGETS = (0, 1, 2)
LOCK = ROOT / "experiments/E0_cell_prior_transfer/eligibility_lock.json"
HASHED_INPUTS = [
    "src/qc.py",
    "experiments/E0_cell_prior_transfer/qc_rule.md",
    "experiments/E0_cell_prior_transfer/split_manifest.json",
    "evidence/ipfx_qc_criteria_v1_1.json",
]


def sha256(path):
    # Hash with LF line endings so the value is the same on every OS.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_qc_metadata(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["msg"]
    return {r["sweep_number"]: strip_response_fields(r) for r in rows}


def sweep_status(meta, n):
    if n not in meta:
        return {"status": "fail", "failures": ["no metadata"]}
    r = sweep_qc(meta[n])
    if r.passed:
        return {"status": "pass", "failures": []}
    if r.failures == ["leak_pa: missing"]:
        return {"status": "pending_nwb_bias", "failures": r.failures}
    return {"status": "fail", "failures": r.failures}


def evaluate(meta, calibration, prediction):
    sweeps = {str(n): sweep_status(meta, n) for n in list(calibration) + list(prediction)}
    ok = lambda n: sweeps[str(n)]["status"] == "pass"  # noqa: E731
    pending = lambda n: sweeps[str(n)]["status"] == "pending_nwb_bias"  # noqa: E731
    usable_pred = [n for n in prediction if ok(n)]
    budgets = {}
    for k in BUDGETS:
        calib = [n for n in calibration if ok(n)][:k]
        if len(calib) >= k and usable_pred:
            status = "eligible"
        elif len([n for n in calibration if ok(n) or pending(n)]) >= k and (
                usable_pred or any(pending(n) for n in prediction)):
            status = "pending_nwb_bias"
        else:
            status = "ineligible"
        flags = {}
        if status == "eligible" and k > 0:
            for n in usable_pred:
                r = state_flags([meta[c] for c in calib], meta[n])
                flags[str(n)] = {"flagged": not r.passed, "flags": r.failures,
                                 "pre_vm_shift_mv": r.values["pre_vm_mv_shift"],
                                 "bias_shift_pa": r.values["leak_pa_shift"]}
        budgets[str(k)] = {"status": status, "calibration_sweeps": calib,
                           "prediction_sweeps": usable_pred, "part_b": flags}
    return {"sweeps": sweeps, "budgets": budgets}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--relock", action="store_true", help="overwrite an existing lock (record why in DECISIONS.md)")
    args = ap.parse_args()
    if LOCK.exists() and not args.relock:
        raise SystemExit(f"{LOCK.relative_to(ROOT)} exists; the rule is frozen. Use --relock only with a recorded decision.")

    detail = {"rule_version": RULE_VERSION, "state_flag_thresholds": STATE_FLAG_THRESHOLDS}

    dev_meta = load_qc_metadata(ROOT / "evidence/allen_sweeps_469803127_v2.json")
    dev = evaluate(dev_meta, [55, 57, 59, 61], [56, 58, 60])
    e0a = json.loads((ROOT / "results/e0a/summary.json").read_text(encoding="utf-8"))
    per_epoch = {n: e0a["repeat_variability"]["per_sweep_state"][str(n)]["spikes_per_epoch"] for n in (55, 57)}
    c = calibration_consistency(per_epoch[55], per_epoch[57])
    dev["part_c_2_sweeps"] = {"sweeps": [55, 57], "flagged": not c.passed, "flags": c.failures, **c.values}
    detail["development_cell_469803127"] = dev

    split = json.loads((ROOT / "experiments/E0_cell_prior_transfer/split_manifest.json").read_text(encoding="utf-8"))
    cohort, summary = {}, {}
    for group, rows in split["groups"].items():
        for row in rows:
            sid = row["specimen_id"]
            res = evaluate(load_qc_metadata(ROOT / f"evidence/cohort_sweeps_{sid}.json"),
                           row["calibration_sweeps"], row["prediction_sweeps"])
            res["group"] = group
            cohort[str(sid)] = res
            summary[str(sid)] = {
                "group": group,
                "donor_id": row["donor_id"],
                "failed_sweeps": {n: s["failures"] for n, s in res["sweeps"].items() if s["status"] == "fail"},
                "pending_sweeps": [n for n, s in res["sweeps"].items() if s["status"] == "pending_nwb_bias"],
                "budgets": {k: {"status": b["status"], "calibration_sweeps": b["calibration_sweeps"],
                                "prediction_sweeps": b["prediction_sweeps"],
                                "part_b_flagged_targets": [t for t, f in b["part_b"].items() if f["flagged"]]}
                            for k, b in res["budgets"].items()},
            }
    detail["cohort"] = cohort
    counts = {k: {s: sum(c["budgets"][k]["status"] == s for c in summary.values())
                  for s in ("eligible", "pending_nwb_bias", "ineligible")} for k in map(str, BUDGETS)}
    by_group = {g: {k: sum(c["group"] == g and c["budgets"][k]["status"] == "eligible" for c in summary.values())
                    for k in map(str, BUDGETS)} for g in split["groups"]}

    lock = {
        "rule_version": RULE_VERSION,
        "stage": "metadata",
        "locked_on": time.strftime("%Y-%m-%d"),
        "status": "Metadata-stage eligibility locked. Cell-level Allen criteria, NWB bias fallback and Part C "
                  "are applied when each cohort NWB file is downloaded, before any response is examined.",
        "inputs_sha256_lf": {p: sha256(ROOT / p) for p in HASHED_INPUTS},
        "budget_status_counts": counts,
        "eligible_by_group": by_group,
        "cells": summary,
    }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results/qc_metadata_stage.json").write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"budget_status_counts": counts, "eligible_by_group": by_group,
                      "dev_part_c": dev["part_c_2_sweeps"]["flags"],
                      "not_eligible": {s: {k: b["status"] for k, b in c["budgets"].items() if b["status"] != "eligible"}
                                       for s, c in summary.items()
                                       if any(b["status"] != "eligible" for b in c["budgets"].values())}}, indent=2))


if __name__ == "__main__":
    main()
