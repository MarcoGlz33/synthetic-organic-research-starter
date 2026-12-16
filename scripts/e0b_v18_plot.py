"""Generate the publication-grade E0b v1.8 summary figure from results/e0b_v18_summary.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/e0b_v18_summary.json"
OUT = ROOT / "results/e0b_v18_validation.png"


def main():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=240)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.17, top=0.84, wspace=0.27)

    # -----------------------------------------------------------------------
    # Panel A: Prior Geometry & Scarcity (Suite 1 — 6 diverse archetypes)
    # -----------------------------------------------------------------------
    ax = axes[0]
    sc = s["scarcity"]
    disc = sc["discordant_k1"]
    q1 = s["conditions"]["quarter"]["1"]
    q0 = s["conditions"]["quarter"]["0"]
    c1 = s["conditions"]["continuous"]["1"]

    cats = ["k=0\n(no cal)", "25% silent\n(k=1)", "Near silent\n(disc. k=1)", "Near active\n(disc. k=1)", "100% full\n(k=1)"]
    s_vs_w = [
        100.0 * q0["vs_W"]["S"]["ratio_gain"],
        100.0 * q1["vs_W"]["S"]["ratio_gain"],
        100.0 * disc["vs_W"]["S"]["silent"]["ratio_gain"],
        100.0 * disc["vs_W"]["S"]["active"]["ratio_gain"],
        100.0 * c1["vs_W"]["S"]["ratio_gain"],
    ]
    s_vs_ww = [
        100.0 * q0["vs_W_weak"]["S"]["ratio_gain"],
        100.0 * q1["vs_W_weak"]["S"]["ratio_gain"],
        100.0 * disc["vs_W_weak"]["S"]["silent"]["ratio_gain"],
        100.0 * disc["vs_W_weak"]["S"]["active"]["ratio_gain"],
        100.0 * c1["vs_W_weak"]["S"]["ratio_gain"],
    ]
    sx_vs_ww = [
        100.0 * q0["vs_W_weak"]["S_cross"]["ratio_gain"],
        100.0 * q1["vs_W_weak"]["S_cross"]["ratio_gain"],
        100.0 * disc["vs_W_weak"]["S_cross"]["silent"]["ratio_gain"],
        100.0 * disc["vs_W_weak"]["S_cross"]["active"]["ratio_gain"],
        100.0 * c1["vs_W_weak"]["S_cross"]["ratio_gain"],
    ]

    x = np.arange(len(cats))
    bw = 0.25
    b1 = ax.bar(x - bw, s_vs_w, bw, color="#1f77b4", label="S vs W (uniform)")
    b2 = ax.bar(x, s_vs_ww, bw, color="#2ca02c", label="S vs W_weak (non-unif)")
    b3 = ax.bar(x + bw, sx_vs_ww, bw, color="#d62728", alpha=0.85, label="S_cross vs W_weak")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("CRPS reduction (%)")
    ax.set_title("A. Prior geometry & spike scarcity (6 archetypes)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ymin = min(min(s_vs_w), min(s_vs_ww), min(sx_vs_ww), -12.0) - 6.0
    ymax = max(max(s_vs_w), max(s_vs_ww), max(sx_vs_ww), 30.0) + 9.0
    ax.set_ylim(ymin, ymax)
    for b_idx, bars in enumerate((b1, b2, b3)):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = (2.6 if (b_idx == 1 and abs(h) < 3.0) else 0.7) if h >= 0 else -0.9
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + off, f"{h:+.1f}",
                    ha="center", va=va, fontsize=6.6)

    # -----------------------------------------------------------------------
    # Panel B: Biophysical Model Mismatch Surrogate Transfer (Suite 2)
    # -----------------------------------------------------------------------
    ax = axes[1]
    bio_rows = [
        ("AdEx+AP\nsparse", "adex_sparse", "1"),
        ("AdEx+AP\nfull 50ms", "adex_full", "1"),
        ("GLIF+th\nsparse", "glif_sparse", "1"),
        ("GLIF+th\nfull 50ms", "glif_full", "1"),
        ("Escape\nsparse", "escape_sparse", "1"),
        ("Escape\nfull", "escape_full", "1"),
    ]
    xb = np.arange(len(bio_rows))
    bw2 = 0.34
    sk_s = [100.0 * s["conditions"][c][bk]["arms"]["S"]["skill_B2"] for _, c, bk in bio_rows]
    sk_ww = [100.0 * s["conditions"][c][bk]["arms"]["W_weak"]["skill_B2"] for _, c, bk in bio_rows]
    svsww = [100.0 * s["conditions"][c][bk]["vs_W_weak"]["S"]["ratio_gain"] for _, c, bk in bio_rows]
    b_ww = ax.bar(xb - bw2 / 2, sk_ww, bw2, color="#7f7f7f", label="W_weak skill vs B2 (%)")
    b_s = ax.bar(xb + bw2 / 2, sk_s, bw2, color="#1f77b4", label="S skill vs B2 (%)")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _, _ in bio_rows], fontsize=8.3)
    ax.set_ylabel("Held-out CRPS skill vs B2 (%)")
    ax.set_title("B. Biophysical mismatch surrogate fits (k = 1)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    top_b = max(max(sk_s), max(sk_ww)) + 9.0
    ax.set_ylim(0.0, top_b)
    for i_b, (hs, hww, diff_pct) in enumerate(zip(sk_s, sk_ww, svsww)):
        top_y = max(hs, hww) + 0.8
        ax.text(xb[i_b], top_y, f"S/Ww\n{diff_pct:+.1f}%", ha="center", va="bottom",
                fontsize=7.3, color="#1a4e7a", fontweight="bold")

    # -----------------------------------------------------------------------
    # Panel C: Non-Stationary Session Drift — D0 vs D1 (Suite 3, k = 2, S)
    # -----------------------------------------------------------------------
    ax = axes[2]
    d_conds = [
        ("Zero drift\n(null)", "continuous", "zero_drift_D1_vs_D0"),
        ("Linear drift\n(0.8–1.8 mV/m)", "drift_linear", "drift_linear_D1_vs_D0"),
        ("Decel. drift\n(E0a-like)", "drift_decel", "drift_decel_D1_vs_D0"),
    ]
    xd = np.arange(len(d_conds))
    w_bar = 0.22
    obs_t3 = [s["conditions"][c]["2"]["arms"]["S"]["obs_sw"][1] for _, c, _ in d_conds]
    d0_t3 = [s["conditions"][c]["2"]["arms"]["S"]["pred_sw"][1] for _, c, _ in d_conds]
    d1_t3 = [s["conditions"][c]["2_D1"]["arms"]["S"]["pred_sw"][1] for _, c, _ in d_conds]
    gain_d1 = [100.0 * s["paired"][pk]["S"]["ratio_gain"] for _, _, pk in d_conds]

    p_obs = ax.bar(xd - w_bar, obs_t3, w_bar, color="#222222", alpha=0.85, label="Observed (t = 3 min)")
    p_d0 = ax.bar(xd, d0_t3, w_bar, color="#ff7f0e", label="D0 pred (no drift)")
    p_d1 = ax.bar(xd + w_bar, d1_t3, w_bar, color="#2ca02c", label="D1 pred (linear drift)")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for lbl, _, _ in d_conds], fontsize=8.5)
    ax.set_ylabel("Mean spikes on held-out sweep t = 3 min")
    ax.set_title("C. Session drift: D0 vs D1 extrapolation (k = 2)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ymax_c = max(max(obs_t3), max(d0_t3), max(d1_t3)) * 1.32
    ax.set_ylim(0.0, ymax_c)
    for i_d, (o3, p0, p1, g) in enumerate(zip(obs_t3, d0_t3, d1_t3, gain_d1)):
        hi_y = max(o3, p0, p1) + 0.8
        ax.text(xd[i_d], hi_y, f"D1 vs D0 CRPS:\n{g:+.1f}%", ha="center", va="bottom",
                fontsize=7.8, color="#196f3d" if g > 1.0 else "#444444", fontweight="bold")
        for x_off, val in ((-w_bar, o3), (0.0, p0), (w_bar, p1)):
            ax.text(xd[i_d] + x_off, val - 1.4, f"{val:.1f}", ha="center", va="top",
                    fontsize=7.0, color="white", fontweight="bold")

    fig.suptitle(
        "E0b v1.8 Locked Synthetic Validation (v18-confirm-01: 6 diverse archetypes, 66 fresh cells, N = 16,384)",
        fontsize=12.0, fontweight="bold", y=0.96,
    )
    fig.savefig(OUT, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
