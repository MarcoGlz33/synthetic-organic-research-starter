"""Audit and summarize the locked E0b v1.8 synthetic confirmation run without refitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts.e0b_v13_summary import recovery
from scripts.e0b_v14_summary import RESULTS, previous, read
from scripts.e0b_v18_validation import (
    ARCHETYPES,
    COND_BY_NAME,
    CONDITION_SPECS,
    CONFIRM,
    DEV,
    DRIFT_CONDITIONS,
    REPEATS,
    SOURCE_MODES,
    covariance,
    parameters,
    pilot,
    stimuli,
)

PLAN = "e63ae68a5a968d1f6e1c499e911c73f085d7707f888382b299c42daf7315de17"
ARMS_V18 = ("W", "W_weak", "S", "S_cross", "S-", "S+", "Sx3")


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _cell_crps(row, bk, arm):
    a = row["budgets"][bk]["arms"].get(arm, {})
    if "prediction" not in a:
        return None
    return float(np.mean([s["method_crps"] for s in a["prediction"]["sweeps"]]))


def _cell_sweep_metrics(row, bk, arm):
    a = row["budgets"][bk]["arms"].get(arm, {})
    if "prediction" not in a:
        return None
    sw = a["prediction"]["sweeps"]
    ro = a["prediction"]["rate_only"]
    return dict(
        crps=float(np.mean([s["method_crps"] for s in sw])),
        crps_sw=[float(s["method_crps"]) for s in sw],
        pred=float(np.mean([s["predicted_spikes"] for s in sw])),
        pred_sw=[float(s["predicted_spikes"]) for s in sw],
        obs=float(np.mean([s["observed_spikes"] for s in sw])),
        obs_sw=[float(s["observed_spikes"]) for s in sw],
        b0=float(np.mean([s["B0_always_silent_crps"] for s in sw])),
        b1=float(np.mean([s["B1_population_rate_crps"] for s in sw])),
        b2=float(np.mean([s["B2_target_rate_crps"] for s in sw])) if bk != "0" else None,
        rate_only=float(np.mean([s["method_crps"] for s in ro])),
        gap_bias=(float(a["mean_z"][3] - row["truth"][3]) if bk != "0" and a.get("valid") else None),
        a_bias=(float(a["mean_z"][5] - row["truth"][5]) if bk != "0" and a.get("valid") else None),
        a_rel_abs=(float(abs(a["mean_z"][5] - row["truth"][5]) / max(row["truth"][5], 1e-6))
                   if bk != "0" and a.get("valid") else None),
    )


def _paired_stats(pairs, panels):
    """Given paired (ref_val, arm_val) and panel indices, compute full paired summary."""
    arr = np.asarray(pairs, float)
    if len(arr) == 0:
        return dict(n=0)
    ref_v, arm_v = arr[:, 0], arr[:, 1]
    diff = ref_v - arm_v  # positive = arm beats ref (lower CRPS)
    pan = np.asarray(panels, int)
    uniq_p = sorted(set(pan.tolist()))
    g_means = [float(np.mean(diff[pan == g])) for g in uniq_p]
    g_pos = sum(m > 0.0 for m in g_means)
    logo = [float(np.mean(diff[pan != g])) for g in uniq_p] if len(uniq_p) > 1 else [float(np.mean(diff))]
    nz = diff[np.abs(diff) > 1e-15]
    p_wilc = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else None
    p_sign = float(stats.binomtest(int(np.sum(nz > 0)), len(nz), 0.5).pvalue) if len(nz) >= 1 else None
    mean_ref = float(np.mean(ref_v))
    mean_arm = float(np.mean(arm_v))
    return dict(
        n=int(len(arr)),
        ref_crps=mean_ref,
        arm_crps=mean_arm,
        raw_gain=float(np.mean(diff)),
        ratio_gain=float((mean_ref - mean_arm) / mean_ref) if mean_ref > 0 else None,
        median_gain=float(np.median(diff)),
        wins=int(np.sum(diff > 0.0)),
        groups_pos=int(g_pos),
        groups_total=int(len(uniq_p)),
        logo_range=[float(min(logo)), float(max(logo))],
        wilcoxon_p=p_wilc,
        sign_p=p_sign,
    )


def check(data, *, smoke=False):
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    expected_ns = DEV if smoke else CONFIRM
    expected_n = 4096 if smoke else 16384
    expected_groups = [0, 4] if smoke else list(range(6))
    assert data["completed"] and data["namespace"] == expected_ns
    assert data["final_n"] == expected_n and data["groups"] == expected_groups

    if not smoke:
        plan = ROOT / "experiments/E0_cell_prior_transfer/e0b_v18_plan.md"
        assert hashlib.sha256(plan.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN
        for name, digest in data["hashes"].items():
            p = next(p for d in ("scripts", "src") if (p := ROOT / d / name).exists())
            assert hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, name

        old_inputs, old_truth = previous()
        for label in ("v14_full", "v15_smoke", "v15_full", "v16_smoke", "v16_full", "v17_smoke", "v17_full", "v18_smoke"):
            if not (RESULTS / f"e0b_{label}.json").exists():
                continue
            prior = read(label)
            panels_it = prior["panels"].values() if isinstance(prior["panels"], dict) else prior["panels"]
            for panel in panels_it:
                old_inputs.update(panel["inputs"])
                for src_list in panel["sources"].values():
                    old_truth.update(tuple(r["truth"][:7]) for r in src_list)
            old_truth.update(tuple(t["truth"][:7]) for t in prior["targets"])
        for i in range(6):
            old_inputs.update(hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(DEV, i))
            for role, count in (("source", 8), ("target", 3)):
                old_truth.update(tuple(parameters((DEV, i, role, j))[0][:7]) for j in range(count))

    inputs = [h for i in expected_groups for h in data["panels"][str(i)]["inputs"]]
    assert len(inputs) == len(set(inputs)) == 2 * len(expected_groups)
    if not smoke:
        assert old_inputs.isdisjoint(inputs)

    identities = {}
    blocked = []
    source_fits = {m: [] for m in SOURCE_MODES}
    expected_targets = set()
    seen_targets = set()
    failed_fits = []

    for i in expected_groups:
        p = data["panels"][str(i)]
        assert p["inputs"] == [hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(expected_ns, i)]
        for m in SOURCE_MODES:
            rows = p["sources"][m]
            assert len({r["cell"] for r in rows}) == len(rows)
            for r in rows:
                cell = tuple(r["truth"][:7])
                assert identities.setdefault((i, "source", r["cell"]), cell) == cell
                assert parameters((expected_ns, i, "source", r["cell"]))[0].tolist() == r["truth"]
                assert r["diagnostics"]["final_n"] == expected_n
                assert r["fit"]["valid"] == ("prediction" in r)
                source_fits[m].append(r["fit"])
                if not r["fit"]["valid"]:
                    failed_fits.append(dict(kind="source", panel=i, cell=r["cell"], mode=m, ess=r["fit"]["ess"]))
            if len(rows) != 8 or not all(r["fit"]["valid"] for r in rows):
                blocked.append([i, m])
            else:
                assert m in p["learned"]
        for j in range(3):
            for bk in ("lif", "adex_ap", "glif_thresh", "escape_soft"):
                assert bk in p["pilots"][str(j)]
                if not smoke:
                    lvl, ths = pilot((expected_ns, i, "target", j), bk)
                    assert abs(p["pilots"][str(j)][bk]["level"] - lvl) < 1e-12
                    assert p["pilots"][str(j)][bk]["thresholds"] == ths
        for cond_spec in CONDITION_SPECS:
            cond_name, src_mode = cond_spec[0], cond_spec[1]
            if [i, src_mode] not in blocked:
                for j in range(3):
                    expected_targets.add((i, j, cond_name))

    target_fits = {"D0": [], "D1": []}
    outcome_groups = {}
    second_sweep_lif = {}
    near_first_hash = {}
    opt_failures = 0

    for t in data["targets"]:
        i, j, c = key = (t["panel"], t["cell"], t["condition"])
        assert key in expected_targets and key not in seen_targets
        seen_targets.add(key)
        cell = tuple(t["truth"][:7])
        assert identities.setdefault((i, "target", j), cell) == cell
        assert parameters((expected_ns, i, "target", j))[0].tolist() == t["truth"]

        # Matched outcome hash verification across paired conditions
        _, src_mode, bio_kind, _, drift_kind, cov_kind, _ = COND_BY_NAME[c]
        if drift_kind in ("none", "zero"):
            grp = (bio_kind, cov_kind)
            obs_pair = (t["outcome_hash"], t["observed"])
            assert outcome_groups.setdefault((i, j, grp), obs_pair) == obs_pair
        if c in (*REPEATS, "quarter", "continuous", "continuous_fixed"):
            assert second_sweep_lif.setdefault((i, j), t["measurement"][1]["input_hash"]) == t["measurement"][1]["input_hash"]
        if c in REPEATS:
            lvl = data["panels"][str(i)]["pilots"][str(j)]["lif"]["level"]
            assert abs(t["level"] - lvl) < 1e-12
            assert near_first_hash.setdefault((i, j), t["measurement"][0]["input_hash"]) == t["measurement"][0]["input_hash"]

        expected_bk = {"0", "1", "2", "2_D1"} if c in DRIFT_CONDITIONS else {"0", "1", "2"}
        assert set(t["budgets"]) == expected_bk
        for bk, bv in t["budgets"].items():
            if bk != "0":
                diag = bv["diagnostics"]
                assert diag["final_n"] == expected_n
                if not diag["optimizer_success"]:
                    opt_failures += 1
            for arm_name, av in bv["arms"].items():
                if bk != "0":
                    bucket = "D1" if bk == "2_D1" else "D0"
                    target_fits[bucket].append(av)
                    assert av["valid"] == (av["ess"] >= 200.0) == ("prediction" in av)
                    if not av["valid"]:
                        failed_fits.append(dict(kind="target", panel=i, cell=j, condition=c, budget=bk, arm=arm_name, ess=av["ess"]))
                else:
                    assert "prediction" in av

    missing = sorted(expected_targets - seen_targets)
    assert len(identities) == len(set(identities.values())) == 11 * len(expected_groups)
    if not smoke:
        assert old_truth.isdisjoint(identities.values())

    def summarize_fit_list(rows):
        return dict(
            total=len(rows),
            passed=sum(r["valid"] for r in rows),
            min_ess=min((r["ess"] for r in rows), default=None),
            max_weight=max((r["max_weight"] for r in rows), default=None),
        )

    fit_stats = {f"src_{m}": summarize_fit_list(rows) for m, rows in source_fits.items()}
    fit_stats["sources_all"] = summarize_fit_list([r for rows in source_fits.values() for r in rows])
    fit_stats["targets_D0"] = summarize_fit_list(target_fits["D0"])
    fit_stats["targets_D1"] = summarize_fit_list(target_fits["D1"])

    return dict(
        namespace=expected_ns,
        final_n=expected_n,
        identities=len(identities),
        fresh_inputs=len(inputs),
        blocked=blocked,
        errors=data["errors"],
        missing_targets=missing,
        optimizer_failures=opt_failures,
        failed_fits=failed_fits,
        fits=fit_stats,
        seconds=data["seconds"],
    )


def summarize_condition(rows, bk):
    """Aggregate all 7 arms vs BOTH W and W_weak, plus baselines & parameter biases."""
    out = dict(n_targets=len(rows), arms={}, vs_W={}, vs_W_weak={})
    # Calibration spike counts
    if bk != "0":
        k_int = 2 if bk == "2_D1" else int(bk)
        out["cal_spikes_per_target"] = [
            int(sum(r["measurement"][m]["used"]["detected"] for m in range(k_int))) for r in rows
        ]
        out["n_silent"] = sum(c == 0 for c in out["cal_spikes_per_target"])
        out["families"] = dict(Counter(r["budgets"][bk]["diagnostics"]["family"] for r in rows))
        th_vals = [
            r["budgets"][bk]["diagnostics"]["thresh_sd"]["W"][0]
            for r in rows
            if "W" in r["budgets"][bk]["diagnostics"].get("thresh_sd", {})
        ]
        if th_vals:
            out["thresh_sd_W_mean"] = float(np.mean(th_vals))
            out["thresh_sd_W_median"] = float(np.median(th_vals))
        b_vals = [
            r["budgets"][bk]["diagnostics"]["beta"]["W"]
            for r in rows
            if "W" in r["budgets"][bk]["diagnostics"].get("beta", {})
        ]
        if b_vals:
            trues = [r["drift_truth"]["true_beta"] for r in rows if "W" in r["budgets"][bk]["diagnostics"].get("beta", {})]
            errs = [b[0] - tb for b, tb in zip(b_vals, trues)]
            cov = sum(b[1] <= tb <= b[2] for b, tb in zip(b_vals, trues))
            out["beta_W"] = dict(
                n=len(b_vals),
                mean_est=float(np.mean([b[0] for b in b_vals])),
                mean_true=float(np.mean(trues)),
                bias=float(np.mean(errs)),
                mae=float(np.mean(np.abs(errs))),
                inside90=int(cov),
            )

    for arm in ARMS_V18:
        metrics = [m for r in rows if (m := _cell_sweep_metrics(r, bk, arm)) is not None]
        if not metrics:
            continue
        c_arm = float(np.mean([m["crps"] for m in metrics]))
        b0 = float(np.mean([m["b0"] for m in metrics]))
        b1 = float(np.mean([m["b1"] for m in metrics]))
        b2 = float(np.mean([m["b2"] for m in metrics])) if bk != "0" else None
        ro = float(np.mean([m["rate_only"] for m in metrics]))
        gb = [m["gap_bias"] for m in metrics if m["gap_bias"] is not None]
        ab = [m["a_bias"] for m in metrics if m["a_bias"] is not None]
        out["arms"][arm] = dict(
            valid=len(metrics),
            crps=c_arm,
            crps_sw=[float(np.mean([m["crps_sw"][s] for m in metrics])) for s in range(2)],
            pred=float(np.mean([m["pred"] for m in metrics])),
            pred_sw=[float(np.mean([m["pred_sw"][s] for m in metrics])) for s in range(2)],
            obs=float(np.mean([m["obs"] for m in metrics])),
            obs_sw=[float(np.mean([m["obs_sw"][s] for m in metrics])) for s in range(2)],
            skill_B0=float(1.0 - c_arm / b0) if b0 > 0 else None,
            skill_B1=float(1.0 - c_arm / b1) if b1 > 0 else None,
            skill_B2=(float(1.0 - c_arm / b2) if (b2 is not None and b2 > 0) else None),
            skill_rate_only=float(1.0 - c_arm / ro) if ro > 0 else None,
            gap_bias=float(np.mean(gb)) if gb else None,
            a_bias=float(np.mean(ab)) if ab else None,
        )

    for ref_arm, out_key in (("W", "vs_W"), ("W_weak", "vs_W_weak")):
        for arm in ARMS_V18:
            if arm == ref_arm:
                continue
            pairs, pans = [], []
            for r in rows:
                cr = _cell_crps(r, bk, ref_arm)
                ca = _cell_crps(r, bk, arm)
                if cr is not None and ca is not None:
                    pairs.append((cr, ca))
                    pans.append(r["panel"])
            out[out_key][arm] = _paired_stats(pairs, pans)
    return out


def summarize_suite1_scarcity(by_cond):
    """Pillar 1: quarter per-archetype, near0..2 pooled, within-neuron discordant silent vs active,
    and amplitude contrast holding silence fixed (quarter vs near_silent), under BOTH W and W_weak.
    """
    out = {}
    # 1. Per-archetype quarter k=1 breakdown
    q_rows = by_cond.get("quarter", [])
    by_arch = {}
    for r in q_rows:
        by_arch.setdefault(r["archetype"], []).append(r)
    out["quarter_by_archetype_k1"] = {arch: summarize_condition(rs, "1") for arch, rs in sorted(by_arch.items())}

    # 2. Near repeats (near0..2): within-target equal weighting
    near_rows = [r for c in REPEATS for r in by_cond.get(c, [])]
    by_cell = {}
    for r in near_rows:
        by_cell.setdefault((r["panel"], r["cell"]), []).append(r)

    n_sil_rep = sum(r["measurement"][0]["used"]["detected"] == 0 for r in near_rows)
    n_act_rep = len(near_rows) - n_sil_rep
    discordant_keys = sorted(
        k for k, rs in by_cell.items()
        if any(r["measurement"][0]["used"]["detected"] == 0 for r in rs)
        and any(r["measurement"][0]["used"]["detected"] > 0 for r in rs)
    )
    out["near_counts"] = dict(
        total_repeats=len(near_rows),
        silent_repeats=int(n_sil_rep),
        active_repeats=int(n_act_rep),
        n_targets=len(by_cell),
        n_discordant=len(discordant_keys),
        discordant_groups=len({k[0] for k in discordant_keys}),
    )

    # Pooled equal-target-weight near k=1 & k=2
    pooled = {}
    for bk in ("1", "2"):
        p_out = {}
        for ref_arm in ("W", "W_weak"):
            p_out[f"vs_{ref_arm}"] = {}
            for arm in ARMS_V18:
                if arm == ref_arm:
                    continue
                pairs, pans = [], []
                for (pi, cj), rs in sorted(by_cell.items()):
                    cr = [v for r in rs if (v := _cell_crps(r, bk, ref_arm)) is not None]
                    ca = [v for r in rs if (v := _cell_crps(r, bk, arm)) is not None]
                    if len(cr) == len(rs) and len(ca) == len(rs):
                        pairs.append((float(np.mean(cr)), float(np.mean(ca))))
                        pans.append(pi)
                p_out[f"vs_{ref_arm}"][arm] = _paired_stats(pairs, pans)
        pooled[bk] = p_out
    out["near_pooled"] = pooled

    # Within-neuron discordant contrast (silent vs active at IDENTICAL fixed input, k=1)
    disc = {}
    for ref_arm in ("W", "W_weak"):
        disc[f"vs_{ref_arm}"] = {}
        for arm in ARMS_V18:
            if arm == ref_arm:
                continue
            sil_pairs, act_pairs, deltas, pans = [], [], [], []
            sil_gb, act_gb, sil_pred, act_pred = [], [], [], []
            for (pi, cj) in discordant_keys:
                rs = by_cell[(pi, cj)]
                s_rs = [r for r in rs if r["measurement"][0]["used"]["detected"] == 0]
                a_rs = [r for r in rs if r["measurement"][0]["used"]["detected"] > 0]
                s_ref = [_cell_sweep_metrics(r, "1", ref_arm) for r in s_rs]
                s_arm = [_cell_sweep_metrics(r, "1", arm) for r in s_rs]
                a_ref = [_cell_sweep_metrics(r, "1", ref_arm) for r in a_rs]
                a_arm = [_cell_sweep_metrics(r, "1", arm) for r in a_rs]
                if any(x is None for x in (*s_ref, *s_arm, *a_ref, *a_arm)):
                    continue
                sr_c = float(np.mean([x["crps"] for x in s_ref]))
                sa_c = float(np.mean([x["crps"] for x in s_arm]))
                ar_c = float(np.mean([x["crps"] for x in a_ref]))
                aa_c = float(np.mean([x["crps"] for x in a_arm]))
                sil_pairs.append((sr_c, sa_c))
                act_pairs.append((ar_c, aa_c))
                deltas.append((sr_c - sa_c) - (ar_c - aa_c))
                pans.append(pi)
                sil_gb.append(float(np.mean([x["gap_bias"] for x in s_arm])))
                act_gb.append(float(np.mean([x["gap_bias"] for x in a_arm])))
                sil_pred.append(float(np.mean([x["pred"] for x in s_arm])))
                act_pred.append(float(np.mean([x["pred"] for x in a_arm])))
            disc[f"vs_{ref_arm}"][arm] = dict(
                silent=_paired_stats(sil_pairs, pans),
                active=_paired_stats(act_pairs, pans),
                shift=_paired_stats([(0.0, -d) for d in deltas], pans),
                arm_gap_bias_sil=float(np.mean(sil_gb)) if sil_gb else None,
                arm_gap_bias_act=float(np.mean(act_gb)) if act_gb else None,
                arm_pred_sil=float(np.mean(sil_pred)) if sil_pred else None,
                arm_pred_act=float(np.mean(act_pred)) if act_pred else None,
            )
    # Also record ref W and W_weak silent/active gap bias & pred on discordant set
    for ref_arm in ("W", "W_weak"):
        sgb, agb, spred, apred = [], [], [], []
        for (pi, cj) in discordant_keys:
            rs = by_cell[(pi, cj)]
            s_rs = [r for r in rs if r["measurement"][0]["used"]["detected"] == 0]
            a_rs = [r for r in rs if r["measurement"][0]["used"]["detected"] > 0]
            sm = [_cell_sweep_metrics(r, "1", ref_arm) for r in s_rs]
            am = [_cell_sweep_metrics(r, "1", ref_arm) for r in a_rs]
            sgb.append(float(np.mean([x["gap_bias"] for x in sm])))
            agb.append(float(np.mean([x["gap_bias"] for x in am])))
            spred.append(float(np.mean([x["pred"] for x in sm])))
            apred.append(float(np.mean([x["pred"] for x in am])))
        disc[f"{ref_arm}_diag"] = dict(
            gap_bias_sil=float(np.mean(sgb)), gap_bias_act=float(np.mean(agb)),
            pred_sil=float(np.mean(spred)), pred_act=float(np.mean(apred)),
        )
    out["discordant_k1"] = disc

    # Amplitude contrast holding silence FIXED (cells silent in both quarter and >=1 near repeat)
    q_by_cell = {(r["panel"], r["cell"]): r for r in q_rows}
    both_sil = sorted(
        k for k, rs in by_cell.items()
        if k in q_by_cell and q_by_cell[k]["measurement"][0]["used"]["detected"] == 0
        and any(r["measurement"][0]["used"]["detected"] == 0 for r in rs)
    )
    amp_out = dict(n=len(both_sil))
    for ref_arm in ("W", "W_weak"):
        amp_out[f"vs_{ref_arm}"] = {}
        for arm in ARMS_V18:
            if arm == ref_arm:
                continue
            q_pairs, n_pairs, deltas, pans = [], [], [], []
            for k in both_sil:
                qr = q_by_cell[k]
                n_rs = [r for r in by_cell[k] if r["measurement"][0]["used"]["detected"] == 0]
                q_ref, q_arm = _cell_crps(qr, "1", ref_arm), _cell_crps(qr, "1", arm)
                nr_list = [_cell_crps(r, "1", ref_arm) for r in n_rs]
                na_list = [_cell_crps(r, "1", arm) for r in n_rs]
                if None in (q_ref, q_arm, *nr_list, *na_list):
                    continue
                nr_c, na_c = float(np.mean(nr_list)), float(np.mean(na_list))
                q_pairs.append((q_ref, q_arm))
                n_pairs.append((nr_c, na_c))
                deltas.append((nr_c - na_c) - (q_ref - q_arm))
                pans.append(k[0])
            amp_out[f"vs_{ref_arm}"][arm] = dict(
                quarter=_paired_stats(q_pairs, pans),
                near_silent=_paired_stats(n_pairs, pans),
                delta_near_minus_quarter=_paired_stats([(0.0, -d) for d in deltas], pans),
            )
    out["silence_amplitude_contrast"] = amp_out
    return out


def summarize_paired_conditions(by_cond, cond_a, cond_b, bk_a, bk_b):
    """Exact paired contrast between two conditions/budgets (positive = B beats A)."""
    map_a = {(r["panel"], r["cell"]): r for r in by_cond.get(cond_a, [])}
    map_b = {(r["panel"], r["cell"]): r for r in by_cond.get(cond_b, [])}
    keys = sorted(set(map_a) & set(map_b))
    out = {}
    for arm in ARMS_V18:
        pairs, pans = [], []
        sw0_p, sw1_p = [], []
        for k in keys:
            ma = _cell_sweep_metrics(map_a[k], bk_a, arm)
            mb = _cell_sweep_metrics(map_b[k], bk_b, arm)
            if ma is not None and mb is not None:
                pairs.append((ma["crps"], mb["crps"]))
                sw0_p.append((ma["crps_sw"][0], mb["crps_sw"][0]))
                sw1_p.append((ma["crps_sw"][1], mb["crps_sw"][1]))
                pans.append(k[0])
        res = _paired_stats(pairs, pans)
        res["sweep0_t1"] = _paired_stats(sw0_p, pans)
        res["sweep1_t3"] = _paired_stats(sw1_p, pans)
        out[arm] = res
    return out


def summarize_correlated_mix_calibration(rows):
    """Suite 4: v1.7 measurement-noise & mixture-timescale coverage parity check."""
    out = {}
    for bk in ("1", "2"):
        valid = [r for r in rows if r["budgets"][bk]["arms"]["W"]["valid"]]
        phys = recovery([(r["budgets"][bk]["arms"]["W"], r["truth"]) for r in valid])
        fam_counts = Counter(r["budgets"][bk]["diagnostics"]["family"] for r in valid)
        mix_rows = [r for r in valid if r["budgets"][bk]["diagnostics"]["family"] == "mixture"]
        n_stats = {}
        for idx, nm in enumerate(("fast_ms", "slow_ms", "fast_share")):
            errs, cov = [], 0
            for r in mix_rows:
                arm = r["budgets"][bk]["arms"]["W"]
                truth = r["noise_truth"][idx]
                errs.append(arm["noise_mean"][idx] - truth)
                lo, hi = arm["noise90"][idx]
                cov += int(lo <= truth <= hi)
            n_stats[nm] = dict(
                n=len(mix_rows),
                bias=float(np.mean(errs)) if errs else None,
                mae=float(np.mean(np.abs(errs))) if errs else None,
                inside90=int(cov),
            )
        # block_sd and rho coverage
        bsd_err, bsd_cov, rho_err, rho_cov = [], 0, [], 0
        for r in valid:
            diag = r["budgets"][bk]["diagnostics"]
            t_bsd = float(np.mean([m["block_sd"] for m in r["measurement"][:int(bk)]]))
            t_rho = float(np.mean([m["rho"] for m in r["measurement"][:int(bk)]]))
            if "W" in diag.get("block_sd", {}):
                m_b, lo, hi = diag["block_sd"]["W"]
                bsd_err.append(m_b / t_bsd - 1.0)
                bsd_cov += int(lo <= t_bsd <= hi)
            if "W" in diag.get("rho", {}):
                m_r, lo, hi = diag["rho"]["W"]
                rho_err.append(m_r - t_rho)
                rho_cov += int(lo <= t_rho <= hi)
        out[bk] = dict(
            valid=len(valid),
            families=dict(fam_counts),
            tau_m_ms=phys["tau_m_ms"],
            sigma_pa=phys["sigma_pa"],
            noise=n_stats,
            block_sd=dict(n=len(bsd_err), rel_bias=float(np.mean(bsd_err)), inside90=int(bsd_cov)),
            rho=dict(n=len(rho_err), bias=float(np.mean(rho_err)), inside90=int(rho_cov)),
        )
    return out


def summarize_detector_audit(by_cond):
    out = {}
    for cond, rows in sorted(by_cond.items()):
        items = [m for r in rows for m in r["measurement"]]
        rel_sd = np.array([m["estimate"]["block_sd"] / m["block_sd"] - 1.0 for m in items])
        used_tot = {k: sum(m["used"][k] for m in items) for k in ("actual", "detected", "matched", "missed", "extra", "sum_abs_ms")}
        out[cond] = dict(
            sweeps=len(items),
            mask_frac=float(np.mean([m["masked"] for m in items])),
            block_sd_rel_bias=float(rel_sd.mean()),
            block_sd_rel_mae=float(np.abs(rel_sd).mean()),
            recall=used_tot["matched"] / max(1, used_tot["actual"]),
            precision=used_tot["matched"] / max(1, used_tot["detected"]),
            timing_mae_ms=used_tot["sum_abs_ms"] / max(1, used_tot["matched"]),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    label = "v18_smoke" if args.smoke else "v18_full"
    data = read(label)
    audit = check(data, smoke=args.smoke)

    by_cond = {}
    for t in data["targets"]:
        by_cond.setdefault(t["condition"], []).append(t)

    conditions = {}
    for cond_spec in CONDITION_SPECS:
        cname = cond_spec[0]
        if cname not in by_cond:
            continue
        rows = by_cond[cname]
        bks = ("0", "1", "2", "2_D1") if cname in DRIFT_CONDITIONS else ("0", "1", "2")
        conditions[cname] = {bk: summarize_condition(rows, bk) for bk in bks}

    paired = {
        # Suite 2 mask contrasts (50ms vs 5ms)
        "adex_m50_vs_m5_k1": summarize_paired_conditions(by_cond, "adex_full_m5", "adex_full", "1", "1"),
        "adex_m50_vs_m5_k2": summarize_paired_conditions(by_cond, "adex_full_m5", "adex_full", "2", "2"),
        "glif_m50_vs_m5_k1": summarize_paired_conditions(by_cond, "glif_full_m5", "glif_full", "1", "1"),
        "glif_m50_vs_m5_k2": summarize_paired_conditions(by_cond, "glif_full_m5", "glif_full", "2", "2"),
        # Suite 2 adaptive thresh_sd vs fixed 0.25 mV contrasts
        "continuous_adapt_vs_fixed_k1": summarize_paired_conditions(by_cond, "continuous_fixed", "continuous", "1", "1"),
        "continuous_adapt_vs_fixed_k2": summarize_paired_conditions(by_cond, "continuous_fixed", "continuous", "2", "2"),
        "escape_sparse_adapt_vs_fixed_k1": summarize_paired_conditions(by_cond, "escape_sparse_fixed", "escape_sparse", "1", "1"),
        "escape_full_adapt_vs_fixed_k1": summarize_paired_conditions(by_cond, "escape_full_fixed", "escape_full", "1", "1"),
        "escape_full_adapt_vs_fixed_k2": summarize_paired_conditions(by_cond, "escape_full_fixed", "escape_full", "2", "2"),
        # Suite 3 D1 vs D0 contrasts at k=2
        "zero_drift_D1_vs_D0": summarize_paired_conditions(by_cond, "continuous", "continuous", "2", "2_D1"),
        "drift_linear_D1_vs_D0": summarize_paired_conditions(by_cond, "drift_linear", "drift_linear", "2", "2_D1"),
        "drift_decel_D1_vs_D0": summarize_paired_conditions(by_cond, "drift_decel", "drift_decel", "2", "2_D1"),
    }

    summary = dict(
        audit=audit,
        detector_audit=summarize_detector_audit(by_cond),
        scarcity=summarize_suite1_scarcity(by_cond),
        conditions=conditions,
        paired=paired,
        correlated_mix_calibration=(
            summarize_correlated_mix_calibration(by_cond["correlated_mix"])
            if "correlated_mix" in by_cond else {}
        ),
    )
    out_path = RESULTS / ("e0b_v18_smoke_summary.json" if args.smoke else "e0b_v18_summary.json")
    out_path.write_text(json.dumps(_clean_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(_clean_json(audit), indent=2))


if __name__ == "__main__":
    main()
