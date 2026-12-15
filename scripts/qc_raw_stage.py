"""Raw-stage QC under frozen rule v1.0, before any cohort response is examined.

For each downloaded cohort file:
  1. verify size and first-acquisition SHA256 (evidence/cohort_raw_downloads.json),
     NWB version and specimen ID;
  2. read acquisition settings only (src/nwb1.read_sweep_settings, never trace data):
     bias current, initial access resistance, seal;
  3. apply the cell-level Allen criteria that are recording settings
     (access 1-20 MOhm, seal >= 1 GOhm). The access/input ratio needs input
     resistance, which is computed from voltage responses, so it is NOT applied
     here; Allen's own ephys_result 'failed' flag is recorded instead;
  4. re-run Part A for sweeps pending the NWB bias fallback, then recompute
     each budget's eligibility.

Writes experiments/E0_cell_prior_transfer/eligibility_lock_raw.json. Refuses to
overwrite it unless --relock is given. The metadata-stage lock is not modified.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nwb1 import read_sweep_settings  # noqa: E402
from src.qc import RULE_VERSION, strip_response_fields, sweep_qc  # noqa: E402

E0 = ROOT / "experiments/E0_cell_prior_transfer"
LOCK = E0 / "eligibility_lock.json"
RAW_LOCK = E0 / "eligibility_lock_raw.json"
ACCESS_MOHM = (1.0, 20.0)
SEAL_GOHM_MIN = 1.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--relock", action="store_true")
    args = ap.parse_args()
    if RAW_LOCK.exists() and not args.relock:
        raise SystemExit(f"{RAW_LOCK.relative_to(ROOT)} exists; use --relock only with a recorded decision.")

    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    downloads = json.loads((ROOT / "evidence/cohort_raw_downloads.json").read_text(encoding="utf-8"))["files"]
    split = json.loads((E0 / "split_manifest.json").read_text(encoding="utf-8"))
    rows = {r["specimen_id"]: r for g in split["groups"].values() for r in g}
    allen_failed = {r["id"]: r["ephys_result"]["failed"] for r in json.loads(
        (ROOT / "evidence/cohort_files.json").read_text(encoding="utf-8"))["msg"]}

    cells = {}
    for sid_s, meta_cell in lock["cells"].items():
        sid = int(sid_s)
        if all(b["status"] == "ineligible" for b in meta_cell["budgets"].values()):
            cells[sid_s] = {"group": meta_cell["group"], "raw_stage": "not downloaded (ineligible at metadata stage)",
                            "budgets": {k: {"status": "ineligible"} for k in meta_cell["budgets"]}}
            continue
        d = downloads[sid_s]
        path = ROOT / d["path"]
        size_ok = path.stat().st_size == d["bytes"]
        hash_ok = size_ok and sha256_file(path) == d["sha256"]
        if not hash_ok:
            raise SystemExit(f"{path} does not match its download record")

        row = rows[sid]
        sweeps = list(row["calibration_sweeps"]) + list(row["prediction_sweeps"])
        settings = {n: read_sweep_settings(path, n, sid) for n in sweeps}
        access = sorted({round(s.initial_access_resistance_mohm, 6) for s in settings.values()})
        seal = sorted({round(s.seal_gohm, 6) for s in settings.values()})
        cell_failures = []
        if not all(ACCESS_MOHM[0] <= a <= ACCESS_MOHM[1] for a in access):
            cell_failures.append(f"access resistance {access} MOhm outside {ACCESS_MOHM}")
        if not all(s >= SEAL_GOHM_MIN for s in seal):
            cell_failures.append(f"seal {seal} GOhm below {SEAL_GOHM_MIN}")

        meta = {r["sweep_number"]: strip_response_fields(r) for r in json.loads(
            (ROOT / f"evidence/cohort_sweeps_{sid}.json").read_text(encoding="utf-8"))["msg"]}
        sweep_status, bias_check = {}, {}
        for n in sweeps:
            prior = "pending" if n_str(n) in meta_cell["pending_sweeps"] else (
                "fail" if n_str(n) in meta_cell["failed_sweeps"] else "pass")
            if prior == "pending":
                nwb_bias = None if settings[n].bias_current_a is None else settings[n].bias_current_a * 1e12
                r = sweep_qc(meta[n], nwb_bias_current_pa=nwb_bias)
                sweep_status[n] = "pass" if r.passed else "fail"
                bias_check[n_str(n)] = {"nwb_bias_pa": nwb_bias, "passed": r.passed,
                                        "failures": r.failures}
            else:
                sweep_status[n] = prior
            leak = meta.get(n, {}).get("leak_pa")
            if leak is not None and settings[n].bias_current_a is not None and abs(leak - settings[n].bias_current_a * 1e12) > 0.05:
                bias_check.setdefault(n_str(n), {})["metadata_vs_nwb_mismatch_pa"] = [leak, settings[n].bias_current_a * 1e12]

        budgets = {}
        usable_pred = [n for n in row["prediction_sweeps"] if sweep_status[n] == "pass"]
        for k in meta_cell["budgets"]:
            calib = [n for n in row["calibration_sweeps"] if sweep_status[n] == "pass"][:int(k)]
            ok = not cell_failures and len(calib) >= int(k) and bool(usable_pred)
            budgets[k] = {"status": "eligible" if ok else "ineligible", "calibration_sweeps": calib,
                          "prediction_sweeps": usable_pred,
                          "changed_from_metadata_stage": ("eligible" if ok else "ineligible") != meta_cell["budgets"][k]["status"]}
        cells[sid_s] = {
            "group": meta_cell["group"],
            "raw_stage": "checked",
            "file_sha256_verified": True,
            "initial_access_resistance_mohm": access,
            "seal_gohm": seal,
            "allen_ephys_result_failed": allen_failed.get(sid),
            "cell_failures": cell_failures,
            "bias_fallback_and_consistency": bias_check,
            "sweep_start_times_s": {n_str(n): settings[n].starting_time_s for n in sweeps},
            "budgets": budgets,
        }

    counts = {k: {s: sum(c["budgets"][k]["status"] == s for c in cells.values()) for s in ("eligible", "ineligible")}
              for k in ("0", "1", "2")}
    by_group = {g: {k: sum(c["group"] == g and c["budgets"][k]["status"] == "eligible" for c in cells.values())
                    for k in ("0", "1", "2")} for g in split["groups"]}
    out = {
        "rule_version": RULE_VERSION,
        "stage": "raw (acquisition settings only; no response examined)",
        "locked_on": time.strftime("%Y-%m-%d"),
        "not_applied": "Allen input/access resistance ratio: needs input resistance from voltage responses. "
                       "Allen's own ephys_result 'failed' flag is recorded per cell instead.",
        "inputs_sha256_lf": {p: sha256_lf(ROOT / p) for p in (
            "src/qc.py", "src/nwb1.py", "scripts/qc_raw_stage.py",
            "experiments/E0_cell_prior_transfer/qc_rule.md",
            "experiments/E0_cell_prior_transfer/eligibility_lock.json",
            "evidence/cohort_raw_downloads.json")},
        "budget_status_counts": counts,
        "eligible_by_group": by_group,
        "cells": cells,
    }
    RAW_LOCK.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"budget_status_counts": counts, "eligible_by_group": by_group,
                      "cells": {s: {"access": c.get("initial_access_resistance_mohm"), "seal": c.get("seal_gohm"),
                                    "allen_failed": c.get("allen_ephys_result_failed"),
                                    "cell_failures": c.get("cell_failures"),
                                    "bias": c.get("bias_fallback_and_consistency"),
                                    "changed": [k for k, b in c["budgets"].items() if b.get("changed_from_metadata_stage")]}
                                for s, c in cells.items()}}, indent=1))


def n_str(n):
    return str(n)


if __name__ == "__main__":
    main()
