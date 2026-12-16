"""Draw the v1.7 causal-scarcity and uncertainty-calibration results from audited summary data only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
BLUE, TEAL, CORAL, INK, GREY = "#375CA7", "#007866", "#C85A32", "#162B40", "#53667B"


def draw(report):
    plt.rcParams.update({
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": GREY,
        "xtick.color": GREY,
        "ytick.color": GREY,
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 5.9))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.72, bottom=0.23, wspace=0.45)

    n_disc = report["scarcity"]["pilot_summary"]["discordant_targets"]
    n_tot = report["scarcity"]["pilot_summary"]["targets"]
    fig.text(0.045, 0.91, "Causal spike scarcity and measurement-uncertainty calibration (v1.7)", size=19, weight="bold")
    fig.text(
        0.045, 0.845,
        f"Fresh synthetic confirmation (v17-confirm-01)   /   {n_tot} targets in 6 groups   /   {n_disc}/{n_tot} discordant at locked threshold",
        color=GREY, size=11.5,
    )

    for ax, title in [
        (a, "Within-neuron S vs W gain across silent and active regimes (k=1)"),
        (b, "Noise-timescale 90% interval coverage (W, k=2)"),
    ]:
        ax.set_title(title, loc="left", weight="bold", fontsize=12.5, pad=16, color=INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)

    # Panel A: paired within-neuron trajectories across Quarter (silent), Near-silent, Near-active, Full (100%)
    disc_map = {(r["panel"], r["cell"]): r for r in report["scarcity"]["discordant_per_target"]}
    amp_map = {(r["panel"], r["cell"]): r for r in report["scarcity"]["amplitude_silent_per_target"]}
    cont_s = report["conditions"]["continuous"]["budgets"]["1"]["joint"]["S"]
    cont_map = {tuple(pid): g for pid, g in zip(cont_s["pair_ids"], cont_s["paired_raw_gain"])}

    xs = np.array([0, 1, 2, 3], float)
    mat = []
    for key in sorted(disc_map.keys() & amp_map.keys() & cont_map.keys()):
        if "S" not in disc_map[key]["k1"] or "S" not in amp_map[key]["arms"]:
            continue
        row = [
            amp_map[key]["arms"]["S"]["quarter_raw_gain"],
            disc_map[key]["k1"]["S"]["silent_raw_gain"],
            disc_map[key]["k1"]["S"]["active_raw_gain"],
            cont_map[key],
        ]
        mat.append(row)
        a.plot(xs, [v * 1000.0 for v in row], color="#CBD5E1", lw=1.0, alpha=0.85, zorder=2)

    if mat:
        arr = np.array(mat) * 1000.0
        means = arr.mean(0)
        sems = arr.std(0, ddof=1) / np.sqrt(len(arr))
        a.errorbar(xs, means, yerr=1.96 * sems, color=TEAL, lw=2.8, marker="o", ms=8, capsize=4, zorder=4,
                   label=f"Target-weighted mean ± 1.96 SE (n={len(arr)})")
        for idx_x, (x, m, se) in enumerate(zip(xs, means, sems)):
            y_off = m + 1.96 * se + 0.25 if idx_x < 2 else m + 1.96 * se + 0.25
            a.text(x, y_off, f"{m:+.2f}", ha="center", va="bottom", fontsize=9.5, weight="bold", color=INK)

    a.axhline(0.0, color=GREY, lw=1.0)
    a.set_xticks(xs, ["25% input\n(silent)", "Near threshold\n(silent, 0 sp)", "Near threshold\n(active, 1+ sp)", "100% input\n(active)"])
    a.set_ylabel("Raw CRPS reduction, W − S (×10⁻³)")
    a.grid(axis="y", color="#E1E7EB")
    a.margins(x=0.12, y=0.18)
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)

    # Panel B: fast/single noise timescale 90% coverage across all 6 reference stress conditions
    items = [
        ("continuous", "Single OU\n(white meas.)", "time_ms"),
        ("offgrid", "Off-grid mix\n(fast_ms)", "fast_ms"),
        ("random_mix", "Random mix\n(fast_ms)", "fast_ms"),
        ("correlated", "Correlated\n(ρ=0.65)", "time_ms"),
        ("correlated_high", "Strong corr.\n(ρ=0.80)", "time_ms"),
        ("correlated_mix", "Corr. + mix\n(fast_ms, ρ=0.65)", "fast_ms"),
    ]
    y = np.arange(len(items), dtype=float)
    specs = [
        (-0.20, "plugin", "v1.6 plug-in", CORAL, "s"),
        (0.00, "joint", "v1.7 joint (d2 + sd, ρ)", TEAL, "o"),
        (0.20, "oracle", "Oracle measurement", BLUE, "^"),
    ]
    for dy, method, label, col, marker in specs:
        vals = []
        for cond, _, field in items:
            comp = report["conditions"][cond]["budgets"]["2"]["components"][method]
            if field in comp and comp["n_matched_family"] > 0:
                vals.append(comp[field]["inside90"])
            else:
                vals.append(np.nan)
        b.scatter(vals, y + dy, s=68, color=col, marker=marker, label=label, zorder=3)

    b.axvline(0.9 * 18.0, color=GREY, ls="--", lw=1.2, label="Nominal 90% (16.2/18)")
    b.set_yticks(y, [label for _, label, _ in items])
    b.invert_yaxis()
    b.set_xlim(-0.5, 18.8)
    b.set_xticks(np.arange(0, 19, 3))
    b.set_xlabel("Targets covered by nominal 90% interval (of 18)")
    b.grid(axis="x", color="#E1E7EB")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2)

    fig.text(
        0.045, 0.035,
        "Left: grey lines link identical targets across regimes; silence amplifies W bias via one-sided threshold censoring and collapses upon the first spike. Right: matched W fits at k=2.",
        color=GREY, fontsize=9.5,
    )
    fig.savefig(ROOT / "e0b_v17_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((ROOT / "e0b_v17_summary.json").read_text(encoding="utf8")))
