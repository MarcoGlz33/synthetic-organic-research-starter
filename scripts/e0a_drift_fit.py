"""E0a drift test on development cell 469803127: does the bias current explain the drift?

Two input conditions, fitted identically:
  A  stimulus only (what the adapter supplied before 2026-12-15)
  B  stimulus + bias current (QC rule v1.0, Part 0)

Stage 1, passive: tau_m, R and E_L shared across all 7 noise sweeps, fitted by
least squares to voltage from 0.75 s to 10.02 s (pre-stimulus, the spike-free
30 pA epoch and the first gap), sampled at 1 kHz. The model starts at its own
steady state, never at the recorded voltage.
Stage 2, spiking: with the passive parameters fixed, a grid over threshold
height, adaptation increment and adaptation time constant, minimising Poisson
deviance of per-epoch spike counts in the 60 and 90 pA epochs of the four
Noise 1 sweeps. The three Noise 2 sweeps are held out.

Deterministic model, no noise process: this is an engineering test of the
input definition, not a predictive model for E0b.
Integration at 10 kHz with block-averaged input (E0a: counts converge).
Writes results/e0a/drift_fit.json and results/e0a/drift_fit.png.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dynamics import AdaptiveLIFParameters, simulate_adaptive_lif  # noqa: E402
from src.nwb1 import read_sweep  # noqa: E402

SPECIMEN = 469803127
SWEEPS = [55, 56, 57, 58, 59, 60, 61]
NOISE1, NOISE2 = [55, 57, 59, 61], [56, 58, 60]
FS = 200_000.0
FACTOR = 20  # 200 kHz -> 10 kHz
DT = FACTOR / FS
EPOCHS_S = [(2.02, 5.02), (10.02, 13.02), (18.02, 21.02)]
PASSIVE_WINDOW_S = (0.75, 10.02)
FIT_EPOCHS = [1, 2]  # the 60 and 90 pA epochs
REFRACTORY_S = 0.002
GRID = {
    "threshold_gap_mv": np.arange(4.0, 30.01, 0.5),
    "increment_pa": [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0],
    "tau_a_s": [0.01, 0.02, 0.05, 0.1, 0.3],
}


def block(x, factor=FACTOR):
    n = x.size // factor * factor
    return x[:n].reshape(-1, factor).mean(1)


def idx(t_s):
    return int(round(t_s / DT))


def load():
    data = {}
    for n in SWEEPS:
        s = read_sweep(ROOT / "data/dev_469803127.nwb", n, SPECIMEN)
        data[n] = {"stim": block(s.current_a), "v": block(s.voltage_v), "bias": s.bias_current_a,
                   "name": s.stimulus_name}
    return data


def input_current(d, condition):
    return d["stim"] + (d["bias"] if condition == "B" else 0.0)


def passive_params(tau_ms, r_mohm, el_mv):
    return AdaptiveLIFParameters(tau_m_s=tau_ms / 1e3, resistance_ohm=r_mohm * 1e6, rest_v=el_mv / 1e3,
                                 threshold_v=1.0, reset_v=el_mv / 1e3 - 0.01, refractory_s=0.0)


def steady_v(p, current_a):
    return p.rest_v + p.resistance_ohm * current_a


def fit_passive(data, condition):
    lo, hi = idx(PASSIVE_WINDOW_S[0]), idx(PASSIVE_WINDOW_S[1])
    step = int(round(1e-3 / DT))

    def residual(x):
        p = passive_params(*x)
        out = []
        for d in data.values():
            i = input_current(d, condition)[lo:hi]
            r = simulate_adaptive_lif(i, DT, p, initial_v=steady_v(p, i[0]))
            out.append((r.voltage_v[1::step] - d["v"][lo + 1:hi + 1:step][: r.voltage_v[1::step].size]) * 1e3)
        return np.concatenate(out)

    fit = least_squares(residual, [20.0, 150.0, -76.0], bounds=([2.0, 10.0, -95.0], [200.0, 2000.0, -50.0]),
                        x_scale=[10.0, 100.0, 1.0])
    res = residual(fit.x)
    per_sweep = np.split(res, len(data))
    return {"tau_m_ms": float(fit.x[0]), "r_mohm": float(fit.x[1]), "e_l_mv": float(fit.x[2]),
            "rmse_mv": float(np.sqrt(np.mean(res ** 2))),
            "rmse_mv_per_sweep": {str(n): float(np.sqrt(np.mean(r ** 2))) for n, r in zip(data, per_sweep)},
            "mean_residual_mv_per_sweep": {str(n): float(r.mean()) for n, r in zip(data, per_sweep)},
            "evaluations": int(fit.nfev)}


def epoch_counts(data, condition, passive, gap_mv, inc_pa, tau_a, sweeps, epochs):
    p = AdaptiveLIFParameters(
        tau_m_s=passive["tau_m_ms"] / 1e3, resistance_ohm=passive["r_mohm"] * 1e6,
        rest_v=passive["e_l_mv"] / 1e3, threshold_v=(passive["e_l_mv"] + gap_mv) / 1e3,
        reset_v=passive["e_l_mv"] / 1e3, refractory_s=REFRACTORY_S,
        tau_a_s=tau_a, adaptation_increment_a=inc_pa * 1e-12)
    out = {}
    for n in sweeps:
        cur = input_current(data[n], condition)
        row = []
        for e in epochs:
            a, b = (idx(t) for t in EPOCHS_S[e])
            i = cur[a:b]
            # Start each epoch at the steady state of its first sample's current
            # minus the stimulus, i.e. the pre-epoch resting state (5 s gaps >> tau_a).
            v0 = p.rest_v + p.resistance_ohm * (cur[a - 1])
            row.append(int(simulate_adaptive_lif(i, DT, p, initial_v=min(v0, p.threshold_v - 1e-4)).spike_times_s.size))
        out[n] = row
    return out


def deviance(pred, obs):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    mu = np.maximum(pred, 0.5)  # a model count of 0 is scored as rate 0.5 to keep the deviance finite
    safe = np.where(obs > 0, obs, 1.0)
    term = np.where(obs > 0, obs * np.log(safe / mu), 0.0) - (obs - mu)
    return float(2 * term.sum())


def main():
    t0 = time.perf_counter()
    data = load()
    e0a = json.loads((ROOT / "results/e0a/summary.json").read_text(encoding="utf-8"))
    observed = {int(n): r["spikes_per_epoch"] for n, r in e0a["repeat_variability"]["per_sweep_state"].items()}

    results = {}
    for condition in ("A", "B"):
        passive = fit_passive(data, condition)
        best = None
        for gap in GRID["threshold_gap_mv"]:
            for inc in GRID["increment_pa"]:
                for tau_a in GRID["tau_a_s"]:
                    pred = epoch_counts(data, condition, passive, gap, inc, tau_a, NOISE1, FIT_EPOCHS)
                    loss = deviance([pred[n] for n in NOISE1], [[observed[n][e] for e in FIT_EPOCHS] for n in NOISE1])
                    if best is None or loss < best[0]:
                        best = (loss, float(gap), float(inc), float(tau_a))
        loss, gap, inc, tau_a = best
        edges = {k: v_ for k, v_ in (("threshold_gap_mv", gap), ("increment_pa", inc), ("tau_a_s", tau_a))
                 if v_ in (min(GRID[k]), max(GRID[k])) and not (k == "increment_pa" and v_ == 0.0)}
        pred_all = epoch_counts(data, condition, passive, gap, inc, tau_a, SWEEPS, [0, 1, 2])
        obs_tot = np.array([sum(observed[n]) for n in SWEEPS], float)
        pred_tot = np.array([sum(pred_all[n]) for n in SWEEPS], float)

        def within_family_r2(members):
            o = np.array([sum(observed[n]) for n in members], float)
            m = np.array([sum(pred_all[n]) for n in members], float)
            ss = np.sum((o - o.mean()) ** 2)
            return float(1 - np.sum((o - m) ** 2) / ss) if ss > 0 else None

        results[condition] = {
            "input": "stimulus only" if condition == "A" else "stimulus + bias current",
            "passive": passive,
            "spiking": {"threshold_gap_mv": gap, "increment_pa": inc, "tau_a_s": tau_a,
                        "reset": "E_L", "refractory_s": REFRACTORY_S,
                        "calibration_deviance_noise1": loss,
                        "at_grid_edge": edges},
            "predicted_spikes_per_epoch": {str(n): pred_all[n] for n in SWEEPS},
            "held_out_noise2_deviance": deviance([pred_all[n][1:] for n in NOISE2], [observed[n][1:] for n in NOISE2]),
            "total_spikes_predicted": pred_tot.tolist(),
            "within_family_r2_total_spikes": {"Noise 1 (fitted)": within_family_r2(NOISE1),
                                              "Noise 2 (held out)": within_family_r2(NOISE2)},
            "spearman_predicted_vs_observed_total": float(np.corrcoef(
                np.argsort(np.argsort(pred_tot)), np.argsort(np.argsort(obs_tot)))[0, 1]),
        }

    b = np.array([data[n]["bias"] * 1e12 for n in SWEEPS])
    v = np.array([e0a["repeat_variability"]["per_sweep_state"][str(n)]["baseline_mv"]["pre_stimulus"] for n in SWEEPS])
    slope = float(np.polyfit(b, v, 1)[0])
    out = {
        "status": "E0a development-only drift test; deterministic model; not an E0b result",
        "created": time.strftime("%Y-%m-%d"),
        "observed_spikes_per_epoch": {str(n): observed[n] for n in SWEEPS},
        "bias_current_pa": {str(n): float(x) for n, x in zip(SWEEPS, b)},
        "baseline_vm_vs_bias": {"slope_mohm": slope * 1e3, "pearson_r": float(np.corrcoef(b, v)[0, 1])},
        "grid": {k: list(map(float, v_)) for k, v_ in GRID.items()},
        "conditions": results,
        "elapsed_s": time.perf_counter() - t0,
    }
    (ROOT / "results/e0a/drift_fit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    figure(out)
    print(json.dumps({c: {"passive": {k: round(v_, 2) for k, v_ in r["passive"].items() if not isinstance(v_, dict)},
                          "spiking": r["spiking"], "pred_total": r["total_spikes_predicted"],
                          "held_out_dev": round(r["held_out_noise2_deviance"], 2),
                          "r2": r["within_family_r2_total_spikes"],
                          "spearman": round(r["spearman_predicted_vs_observed_total"], 2)}
                      for c, r in results.items()}
                     | {"observed_total": [sum(observed[n]) for n in SWEEPS], "elapsed_s": round(out["elapsed_s"])},
                     indent=1))


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.arange(len(SWEEPS))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    obs = [sum(out["observed_spikes_per_epoch"][str(n)]) for n in SWEEPS]
    a1.plot(order, obs, "o-", color="#222", label="observed")
    for c, style, col in (("A", "s--", "#999"), ("B", "^-", "#2a6f97")):
        a1.plot(order, out["conditions"][c]["total_spikes_predicted"], style, color=col,
                label=f"model, {out['conditions'][c]['input']}")
    for i, n in enumerate(SWEEPS):
        if n in NOISE2:
            a1.axvspan(i - 0.4, i + 0.4, color="#c8553d", alpha=0.08, lw=0)
    a1.set_xticks(order, [str(n) for n in SWEEPS])
    a1.set_xlabel("Sweep (recording order); shaded = Noise 2, held out")
    a1.set_ylabel("Spikes in 19 s stimulus")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("Does the bias current explain the drift?")
    b = [out["bias_current_pa"][str(n)] for n in SWEEPS]
    a2.plot(b, obs, "o", color="#222")
    for x, y, n in zip(b, obs, SWEEPS):
        a2.annotate(str(n), (x, y), textcoords="offset points", xytext=(4, 3), fontsize=8)
    a2.set_xlabel("Bias current (pA)")
    a2.set_ylabel("Observed spikes")
    a2.set_title("Observed spikes against bias")
    fig.tight_layout()
    fig.savefig(ROOT / "results/e0a/drift_fit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
