"""Summarize the v1.2 synthetic diagnostic without reading recordings."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def summarize(full):
    sources = full["source"]
    result = {"source_failures": [j for j, r in enumerate(sources) if not r["converged"]],
              "targets": {}}
    if result["source_failures"]:
        result["blocked"] = "Incomplete source fits"
        return result
    for kind, rows in full["targets"].items():
        results = {}
        for k in ("0", "1", "2"):
            by_arm = {}
            for name in ("S", "S-", "Sx3"):
                pairs = []
                for row in rows:
                    arms = row["budgets"][k]
                    w = arms["W"]["held_out"]
                    s = arms[name]["held_out"]
                    if w is None or s is None or w["method_crps"] == 0:
                        pairs.append(None)
                        continue
                    paired = []
                    for weak, arm in zip(w["sweeps"], s["sweeps"], strict=True):
                        ref = weak["method_crps"]
                        paired.append(arm["method_crps"] / ref - 1 if ref else None)
                    pairs.append({"relative_crps": s["method_crps"] / w["method_crps"] - 1,
                                  "per_sweep": paired})
                complete = len(pairs) == 3 and all(p is not None for p in pairs)
                by_arm[name] = {
                    "per_cell": pairs,
                    "mean_relative_crps": sum(p["relative_crps"] for p in pairs) / 3 if complete else None,
                    "cells_beating_W": sum(p["relative_crps"] < 0 for p in pairs) if complete else None}
            results[k] = by_arm
        result["targets"][kind] = results
    return result


if __name__ == "__main__":
    full = json.loads((RESULTS / "e0b_synthetic_full_v12.json").read_text(encoding="utf8"))
    summary = summarize(full)
    output = RESULTS / "e0b_synthetic_summary_v12.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n")
    print("Failed sources", summary["source_failures"])
    for kind, budgets in summary["targets"].items():
        for k, arms in budgets.items():
            print(kind, k, {a: r["mean_relative_crps"] for a, r in arms.items()})
