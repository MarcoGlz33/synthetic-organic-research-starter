"""Cross-check src/spikes.detect_spikes against Allen's own spike times. Dev cell only.

The NWB-1 file stores Allen pipeline spike times in analysis/spike_times/Sweep_N
(seconds from sweep start). For every sweep of development cell 469803127 that
has them, this matches our threshold times one-to-one (nearest, within 1 ms) and
reports misses, extras and the timing offset. Stands in for an IPFX comparison
without installing IPFX (its pinned dependencies conflict with this
environment). Writes results/e0a/spike_crosscheck.json.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nwb1 import read_sweep  # noqa: E402
from src.spikes import detect_spikes  # noqa: E402

PATH = ROOT / "data/dev_469803127.nwb"
SPECIMEN = 469803127
TOL_S = 1e-3


def match(ours, theirs, tol=TOL_S):
    """Greedy one-to-one matching of sorted times; returns matched pairs and counts."""
    i = j = 0
    pairs = []
    while i < len(ours) and j < len(theirs):
        d = ours[i] - theirs[j]
        if abs(d) <= tol:
            pairs.append((ours[i], theirs[j]))
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return pairs


def main():
    with h5py.File(PATH, "r") as f:
        allen = {int(k.split("_")[1]): np.asarray(f["analysis/spike_times"][k][()], float)
                 for k in f["analysis/spike_times"]}
    rows, skipped = {}, {}
    all_offsets = []
    for n in sorted(allen):
        try:
            s = read_sweep(PATH, n, SPECIMEN)
        except (ValueError, KeyError) as e:
            skipped[str(n)] = str(e)
            continue
        ours = detect_spikes(s.voltage_v, s.sampling_rate_hz).times_s
        theirs = allen[n]
        pairs = match(list(ours), list(theirs))
        off = np.array([a - b for a, b in pairs]) * 1e6
        all_offsets.extend(off.tolist())
        rows[str(n)] = {"stimulus": s.stimulus_name, "ours": int(ours.size), "allen": int(theirs.size),
                        "matched": len(pairs), "extra_ours": int(ours.size - len(pairs)),
                        "missed_ours": int(theirs.size - len(pairs)),
                        "offset_us_median": float(np.median(off)) if off.size else None,
                        "offset_us_max_abs": float(np.abs(off).max()) if off.size else None}
    tot = {k: sum(r[k] for r in rows.values()) for k in ("ours", "allen", "matched", "extra_ours", "missed_ours")}
    off = np.array(all_offsets)
    by_stim = {}
    for r in rows.values():
        b = by_stim.setdefault(r["stimulus"], {"sweeps": 0, "allen": 0, "matched": 0, "extra_ours": 0, "missed_ours": 0})
        b["sweeps"] += 1
        for k in ("allen", "matched", "extra_ours", "missed_ours"):
            b[k] += r[k]
    out = {"status": "E0a development cell only", "tolerance_s": TOL_S, "totals": tot,
           "offset_us": {"median": float(np.median(off)), "p95_abs": float(np.percentile(np.abs(off), 95)),
                         "max_abs": float(np.abs(off).max())} if off.size else None,
           "by_stimulus": by_stim, "sweeps": rows, "skipped": skipped}
    (ROOT / "results/e0a/spike_crosscheck.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("totals", "offset_us", "by_stimulus")} | {"skipped": len(skipped)}, indent=1))
    bad = {n: r for n, r in rows.items() if r["extra_ours"] or r["missed_ours"]}
    print("sweeps with disagreement:", json.dumps(bad, indent=1))


if __name__ == "__main__":
    main()
