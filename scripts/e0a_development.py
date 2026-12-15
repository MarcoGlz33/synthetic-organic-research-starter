"""E0a development pass on specimen 469803127. No fitting, no transfer claim.

Checks, in order:
  1. Stimulus timing: locate test pulse and noise epochs in every sweep, check
     that repeats share byte-identical current, and compare with Allen metadata.
  2. Spike detection: run src/spikes.py and compare counts with Allen's
     published counts and the 0 V crossing QC count, at three thresholds.
  3. Repeat variability: per-epoch counts in recording order, baseline voltage,
     spike-time reliability between repeats, and leave-one-repeat-out
     predictive CRPS for 20 ms bins (the protocol's primary metric).
  4. Simulator cost and step-size convergence on the real stimulus, using a
     fixed hand-set parameter set that is NOT fitted to this cell.

Also scores the always-silent and constant-rate baselines adopted on
2026-12-15 (DECISIONS.md).

Writes results/e0a/summary.json, results/e0a/spikes.json and figures.
Usage: python scripts/e0a_development.py [--file data/dev_469803127.nwb]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dynamics import AdaptiveLIFParameters, simulate_adaptive_lif  # noqa: E402
from src.nwb1 import read_sweep  # noqa: E402
from src.scoring import (  # noqa: E402
    crps_skill_score, empirical_crps, poisson_crps, segment_constant_rate,
)
from src.spikes import detect_spikes  # noqa: E402

SPECIMEN = 469803127
EXPECTED_SHA256 = "c366e6450723018e09e457f70d85bae10f7751140c91ad29b1d801d9b40e2eb8"
SWEEPS = [55, 56, 57, 58, 59, 60, 61]  # chronological recording order
FAMILIES = {"Noise 1": [55, 57, 59, 61], "Noise 2": [56, 58, 60]}
BIN_S = 0.020
MATCH_TOLERANCE_S = 0.005
ENGINEERING_PARAMETERS = AdaptiveLIFParameters(
    tau_m_s=0.020, resistance_ohm=300e6, rest_v=-0.076, threshold_v=-0.055,
    reset_v=-0.070, refractory_s=0.002, tau_a_s=0.100, adaptation_increment_a=10e-12,
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def current_segments(current_a, fs, min_samples=20, tol_a=1e-13):
    """Contiguous stretches of non-zero injected current, as sample index pairs."""
    nz = np.flatnonzero(np.abs(current_a) > tol_a)
    if nz.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(nz) > 1)
    starts = np.r_[nz[0], nz[breaks + 1]]
    stops = np.r_[nz[breaks], nz[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(starts, stops) if b - a >= min_samples]


def matched_fraction(a_s, b_s, tol_s):
    """Fraction of spikes in ``a_s`` with a spike in ``b_s`` within ``tol_s``."""
    if a_s.size == 0:
        return float("nan")
    if b_s.size == 0:
        return 0.0
    idx = np.clip(np.searchsorted(b_s, a_s), 1, b_s.size - 1) if b_s.size > 1 else np.zeros(a_s.size, int)
    nearest = np.minimum(np.abs(b_s[idx] - a_s), np.abs(b_s[np.maximum(idx - 1, 0)] - a_s))
    return float(np.mean(nearest <= tol_s))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, default=ROOT / "data/dev_469803127.nwb")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e0a")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    digest = sha256_file(args.file)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"Recording hash {digest} does not match the audited file")

    allen = {r["sweep_number"]: r for r in json.loads(
        (ROOT / "evidence/allen_sweeps_469803127_v2.json").read_text(encoding="utf-8"))["msg"]}

    sweeps = {n: read_sweep(args.file, n, SPECIMEN) for n in SWEEPS}
    fs = sweeps[SWEEPS[0]].sampling_rate_hz

    # 1. Stimulus timing -----------------------------------------------------
    timing = {}
    for n, s in sweeps.items():
        segs = current_segments(s.current_a, fs)
        timing[n] = {
            "stimulus_name": s.stimulus_name,
            "samples": int(s.current_a.size),
            "duration_s": s.current_a.size / fs,
            "experiment_epoch_s": [s.experiment_start_index / fs, s.experiment_stop_index_exclusive / fs],
            "segments": [{
                "start_s": a / fs, "stop_s": b / fs, "start_index": a, "stop_index_exclusive": b,
                "mean_pa": float(s.current_a[a:b].mean() * 1e12),
                "sd_pa": float(s.current_a[a:b].std() * 1e12),
            } for a, b in segs],
            "current_sha256": hashlib.sha256(s.current_a.tobytes()).hexdigest(),
            "allen_stimulus_start_s": allen[n]["stimulus_start_time"],
            "allen_stimulus_duration_s": allen[n]["stimulus_duration"],
        }
    noise = [seg for seg in timing[SWEEPS[0]]["segments"] if seg["stop_s"] - seg["start_s"] > 1.0]
    test_pulse = [seg for seg in timing[SWEEPS[0]]["segments"] if seg["stop_s"] - seg["start_s"] < 0.1]
    stim_start_i = noise[0]["start_index"]
    stim_stop_i = stim_start_i + int(round(19.0 * fs))  # Allen's declared 19 s interval
    layouts_match = all(
        [(g["start_index"], g["stop_index_exclusive"]) for g in t["segments"]]
        == [(g["start_index"], g["stop_index_exclusive"]) for g in timing[SWEEPS[0]]["segments"]]
        for t in timing.values())
    family_identical = {
        fam: len({timing[n]["current_sha256"] for n in members}) == 1 for fam, members in FAMILIES.items()}
    allen_consistent = all(
        abs(t["allen_stimulus_start_s"] - stim_start_i / fs) < 1 / fs
        and abs(t["allen_stimulus_duration_s"] - 19.0) < 1e-4 for t in timing.values())

    # 2. Spike detection -----------------------------------------------------
    detection, spikes = {}, {}
    for n, s in sweeps.items():
        v = s.voltage_v
        counts = {}
        for thr in (10.0, 20.0, 40.0):
            counts[f"{thr:g}_v_per_s"] = len(detect_spikes(v, fs, dvdt_threshold_v_per_s=thr))
        sp = detect_spikes(v, fs)
        spikes[n] = sp
        inside = (sp.threshold_index >= stim_start_i) & (sp.threshold_index < stim_stop_i)
        detection[n] = {
            "allen_num_spikes": allen[n]["num_spikes"],
            "zero_volt_upcrossings": int(np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0)).size),
            "detected_by_threshold": counts,
            "detected_inside_stimulus_interval": int(inside.sum()),
            "threshold_mv_mean_sd": [float(sp.threshold_v.mean() * 1e3), float(sp.threshold_v.std() * 1e3)],
            "peak_mv_mean_sd": [float(sp.peak_v.mean() * 1e3), float(sp.peak_v.std() * 1e3)],
            "threshold_to_peak_ms_mean": float(((sp.peak_index - sp.threshold_index) / fs * 1e3).mean()),
        }
    detector_agrees = all(
        d["allen_num_spikes"] == d["detected_by_threshold"]["20_v_per_s"] == d["zero_volt_upcrossings"]
        for d in detection.values())

    # 3. Repeat variability --------------------------------------------------
    rel_times = {n: (spikes[n].threshold_index - stim_start_i) / fs for n in SWEEPS}
    epochs = [(g["start_index"] - stim_start_i) / fs for g in noise]
    epochs = [(e, e + 3.0) for e in epochs]
    state = {}
    quiet = {"pre_stimulus": (0.75, noise[0]["start_s"]),
             "gap_1": (noise[0]["stop_s"], noise[1]["start_s"]),
             "gap_2": (noise[1]["stop_s"], noise[2]["start_s"]),
             "post_stimulus": (noise[2]["stop_s"], timing[SWEEPS[0]]["duration_s"])}
    for order, n in enumerate(SWEEPS):
        v = sweeps[n].voltage_v
        state[n] = {
            "recording_order": order,
            "stimulus_name": sweeps[n].stimulus_name,
            "spikes_per_epoch": [int(np.sum((rel_times[n] >= a) & (rel_times[n] < b))) for a, b in epochs],
            "baseline_mv": {k: float(v[int(a * fs):int(b * fs)].mean() * 1e3) for k, (a, b) in quiet.items()},
            "allen_pre_vm_mv": allen[n]["pre_vm_mv"],
            "allen_leak_pa": allen[n]["leak_pa"],
            "allen_bridge_balance_mohm": allen[n]["bridge_balance_mohm"],
        }
    total = [sum(state[n]["spikes_per_epoch"]) for n in SWEEPS]

    n_bins = int(round(19.0 / BIN_S))
    edges = np.arange(n_bins + 1) * BIN_S
    binned = {n: np.histogram(rel_times[n], bins=edges)[0] for n in SWEEPS}
    # Stimulus segments: noise epochs and the quiet gaps between them, labelled
    # 0..4 from the stimulus layout alone (DECISIONS.md, 2026-12-15).
    boundaries = sorted({0.0, 19.0} | {x for e in epochs for x in e})
    segment_of_bin = np.searchsorted(np.asarray(boundaries[1:-1]) - 1e-9, edges[:-1], side="right")
    variability = {}
    for fam, members in FAMILIES.items():
        pair_reliability = {}
        for a in members:
            for b in members:
                if a != b:
                    pair_reliability[f"{a}->{b}"] = matched_fraction(rel_times[a], rel_times[b], MATCH_TOLERANCE_S)
        loo = {}
        for target in members:
            others = [m for m in members if m != target]
            ens = np.stack([binned[m] for m in others]).astype(float)
            y = binned[target].astype(float)
            loo[str(target)] = {
                "repeats_as_ensemble": float(empirical_crps(ens, y).mean()),
                "poisson_per_bin_mean": float(poisson_crps(ens.mean(0), y).mean()),
                "poisson_segment_rate": float(poisson_crps(segment_constant_rate(ens, segment_of_bin), y).mean()),
                "always_silent": float(poisson_crps(0.0, y).mean()),
                "target_spikes": int(y.sum()),
                "ensemble_mean_spikes": float(ens.sum(1).mean()),
            }
        variability[fam] = {
            "spike_reliability_within_5ms": pair_reliability,
            "mean_reliability": float(np.nanmean(list(pair_reliability.values()))),
            "leave_one_repeat_out_crps_20ms_bins": loo,
        }

    # Baselines as E0b will use them: calibrate on the first k Noise 1 sweeps in
    # recording order, score the withheld Noise 2 sweeps. Target-rate baseline
    # uses exactly the calibration evidence the method gets. The population-rate
    # baseline needs source cells and is not available for one development cell.
    calibration_order = FAMILIES["Noise 1"]
    baseline_demo = {}
    for k in (1, 2):
        calib = calibration_order[:k]
        rate = segment_constant_rate(np.stack([binned[n] for n in calib]), segment_of_bin)
        rows = {}
        for target in FAMILIES["Noise 2"]:
            y = binned[target].astype(float)
            silent = poisson_crps(0.0, y)
            target_rate = poisson_crps(rate, y)
            rows[str(target)] = {
                "always_silent": float(silent.mean()),
                "target_segment_rate": float(target_rate.mean()),
                "skill_target_rate_vs_silent": crps_skill_score(target_rate, silent),
            }
        baseline_demo[f"{k}_calibration_sweeps"] = {"calibration_sweeps": calib, "targets": rows}

    # 4. Simulator cost and convergence -------------------------------------
    stim_current = sweeps[55].current_a[stim_start_i:stim_stop_i]
    cost = []
    for factor in (1, 2, 4, 10, 20, 40):
        ib = stim_current[: stim_current.size // factor * factor].reshape(-1, factor).mean(1)
        t0 = time.perf_counter()
        r = simulate_adaptive_lif(ib, factor / fs, ENGINEERING_PARAMETERS)
        elapsed = time.perf_counter() - t0
        cost.append({"integration_rate_khz": fs / factor / 1e3, "dt_us": factor / fs * 1e6,
                     "steps": int(ib.size), "seconds": elapsed,
                     "us_per_step": elapsed / ib.size * 1e6, "model_spikes": int(r.spike_times_s.size),
                     "spike_times_s": r.spike_times_s.tolist()})
    reference = np.asarray(cost[0]["spike_times_s"])
    for row in cost:
        t = np.asarray(row["spike_times_s"])
        row["max_abs_spike_shift_vs_200khz_ms"] = (
            float(np.max(np.abs(t - reference)) * 1e3) if t.size == reference.size else None)
        del row["spike_times_s"]

    summary = {
        "status": "E0a development-only engineering pass; not a scientific evaluation",
        "created": time.strftime("%Y-%m-%d"),
        "specimen_id": SPECIMEN,
        "recording_sha256": digest,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__},
        "timing": {
            "sampling_rate_hz": fs,
            "test_pulse": test_pulse,
            "noise_epochs": noise,
            "scored_stimulus_interval_s": [stim_start_i / fs, stim_stop_i / fs],
            "segment_layout_identical_across_sweeps": layouts_match,
            "current_byte_identical_within_family": family_identical,
            "consistent_with_allen_metadata": allen_consistent,
            "per_sweep": timing,
        },
        "spike_detection": {
            "rule": "smoothed (25 us) dV/dt upcrossing of 20 V/s, peak > -30 mV within 2 ms, re-arm below threshold voltage",
            "agrees_with_allen_and_zero_volt_counts": detector_agrees,
            "per_sweep": detection,
        },
        "repeat_variability": {
            "per_sweep_state": state,
            "spearman_total_spikes_vs_recording_order": spearman(np.arange(len(SWEEPS)), total),
            "per_family": variability,
            "baselines_as_in_e0b": baseline_demo,
            "notes": [
                "CRPS is in spikes per 20 ms bin, averaged over 950 bins in the 19 s interval; lower is better.",
                "Leave-one-repeat-out ensembles mix earlier and later repeats, so drift inflates their error.",
                "Poisson baselines are scored exactly (src/scoring.poisson_crps); segments are the 3 noise epochs and 2 gaps.",
                "Skill = 1 - mean CRPS / mean reference CRPS; positive beats the reference.",
            ],
        },
        "simulator_cost": {
            "parameters": {k: getattr(ENGINEERING_PARAMETERS, k) for k in (
                "tau_m_s", "resistance_ohm", "rest_v", "threshold_v", "reset_v",
                "refractory_s", "tau_a_s", "adaptation_increment_a")},
            "parameter_note": "Hand-set to produce spikes on this stimulus; NOT fitted to the cell.",
            "input": "sweep 55 current over the 19 s interval, block-averaged to each integration step",
            "rows": cost,
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "spikes.json").write_text(json.dumps({
        "time_origin": "sweep start (sample 0)",
        "sampling_rate_hz": fs,
        "sweeps": {str(n): {"threshold_times_s": spikes[n].times_s.tolist(),
                            "peak_times_s": spikes[n].peak_times_s.tolist(),
                            "threshold_v": spikes[n].threshold_v.tolist(),
                            "peak_v": spikes[n].peak_v.tolist()} for n in SWEEPS},
    }, indent=1) + "\n", encoding="utf-8")

    make_figures(args.out, sweeps, spikes, rel_times, state, epochs, noise, stim_start_i, fs)
    print(json.dumps({
        "timing_ok": layouts_match and all(family_identical.values()) and allen_consistent,
        "detector_agrees": detector_agrees,
        "total_spikes_in_order": total,
        "reliability": {f: round(v["mean_reliability"], 3) for f, v in variability.items()},
        "us_per_step": round(float(np.mean([r["us_per_step"] for r in cost])), 3),
    }, indent=2))


def make_figures(out, sweeps, spikes, rel_times, state, epochs, noise, stim_start_i, fs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Noise 1": "#2a6f97", "Noise 2": "#c8553d"}

    # Overview of one sweep.
    s, sp = sweeps[55], spikes[55]
    t = np.arange(s.current_a.size) / fs
    step = 20
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True, height_ratios=[1, 2])
    a1.plot(t[::step], s.current_a[::step] * 1e12, lw=0.4, color="#333")
    a1.set_ylabel("Current (pA)")
    a2.plot(t[::step], s.voltage_v[::step] * 1e3, lw=0.4, color="#333")
    a2.plot(sp.times_s, sp.threshold_v * 1e3, "o", ms=3, color=colors["Noise 1"], label="detected threshold")
    for ax in (a1, a2):
        for g in noise:
            ax.axvspan(g["start_s"], g["stop_s"], color="#999", alpha=0.12, lw=0)
    a2.set_ylabel("Voltage (mV)")
    a2.set_xlabel("Time from sweep start (s)")
    a2.legend(loc="upper left", frameon=False)
    a1.set_title("Sweep 55 (Noise 1): three 3 s noise epochs at 30, 60 and 90 pA mean")
    fig.tight_layout()
    fig.savefig(out / "sweep55_overview.png", dpi=150)
    plt.close(fig)

    # Raster in recording order.
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for row, n in enumerate(SWEEPS):
        fam = sweeps[n].stimulus_name
        ax.vlines(rel_times[n], row - 0.4, row + 0.4, color=colors[fam], lw=0.9)
    for a, b in epochs:
        ax.axvspan(a, b, color="#999", alpha=0.12, lw=0)
    ax.set_yticks(range(len(SWEEPS)), [f"{n} ({sweeps[n].stimulus_name})" for n in SWEEPS])
    ax.invert_yaxis()
    ax.set_xlim(0, 19)
    ax.set_xlabel("Time from stimulus onset (s)")
    ax.set_title("Detected spikes, sweeps in recording order (top = first)")
    fig.tight_layout()
    fig.savefig(out / "raster.png", dpi=150)
    plt.close(fig)

    # Drift: counts per epoch and baseline voltage across recording order.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    order = np.arange(len(SWEEPS))
    per_epoch = np.array([state[n]["spikes_per_epoch"] for n in SWEEPS])
    for k, (mean_pa, marker) in enumerate(zip((30, 60, 90), ("s", "^", "o"))):
        a1.plot(order, per_epoch[:, k], marker=marker, color="#555", lw=1, label=f"{mean_pa} pA epoch")
    for i, n in enumerate(SWEEPS):
        a1.axvline(i, color=colors[sweeps[n].stimulus_name], alpha=0.15, lw=6)
    a1.set_xticks(order, [str(n) for n in SWEEPS])
    a1.set_xlabel("Sweep (recording order)")
    a1.set_ylabel("Spikes in epoch")
    a1.legend(frameon=False)
    a1.set_title("Spike counts fall across repeats")
    for key, style in (("pre_stimulus", "-"), ("post_stimulus", "--")):
        a2.plot(order, [state[n]["baseline_mv"][key] for n in SWEEPS], style, marker="o", color="#555",
                label=key.replace("_", " "))
    a2b = a2.twinx()
    a2b.plot(order, [state[n]["allen_leak_pa"] for n in SWEEPS], ":", marker="x", color="#c8553d", label="Allen leak")
    a2b.set_ylabel("Allen leak current (pA)", color="#c8553d")
    a2.set_xticks(order, [str(n) for n in SWEEPS])
    a2.set_xlabel("Sweep (recording order)")
    a2.set_ylabel("Mean baseline voltage (mV)")
    a2.legend(frameon=False, loc="lower left")
    a2.set_title("Baseline state")
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=150)
    plt.close(fig)

    # Detector close-up on the first spike of sweep 55.
    k = int(sp.threshold_index[0])
    w = slice(k - int(0.004 * fs), k + int(0.006 * fs))
    tt = (np.arange(w.start, w.stop) - k) / fs * 1e3
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(tt, s.voltage_v[w] * 1e3, color="#333", lw=1)
    ax.plot(0, sp.threshold_v[0] * 1e3, "o", color=colors["Noise 1"], label="threshold (20 V/s)")
    ax.plot((sp.peak_index[0] - k) / fs * 1e3, sp.peak_v[0] * 1e3, "v", color="#c8553d", label="peak")
    ax.axhline(-30, color="#999", ls=":", lw=1, label="minimum peak (-30 mV)")
    ax.set_xlabel("Time from threshold (ms)")
    ax.set_ylabel("Voltage (mV)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Detector on the first spike of sweep 55")
    fig.tight_layout()
    fig.savefig(out / "detector_closeup.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
