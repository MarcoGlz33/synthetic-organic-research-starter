"""Verify and summarize the locked v1.7 synthetic confirmation run without refitting."""
from collections import Counter
import hashlib
from itertools import product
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
from scripts.e0b_v14_summary import ARMS, RESULTS, previous, read
from scripts.e0b_v16_scores import compare, summarize
from scripts.e0b_v17_validation import (
    CONDITIONS,
    CONFIRM,
    DEV,
    METHODS,
    REFERENCE,
    REPEATS,
    covariance,
    parameters,
    pilot,
    stimuli,
)

PLAN = "c6c067e2f0c775ad7f58db79b06f595e0ee10d21df58e2a0ed8a0f297984798f"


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


def check(data):
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    assert data["completed"] and data["namespace"] == CONFIRM
    assert data["final_n"] == 16384 and len(data["panels"]) == 6
    plan = ROOT / "experiments/E0_cell_prior_transfer/e0b_v17_plan.md"
    assert hashlib.sha256(plan.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN
    for name, digest in data["hashes"].items():
        p = next(p for d in ("scripts", "src") if (p := ROOT / d / name).exists())
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name

    old_inputs, old_truth = previous()
    for label in ("v14_full", "v15_smoke", "v15_full", "v16_smoke", "v16_full", "v17_smoke"):
        if not (RESULTS / f"e0b_{label}.json").exists():
            continue
        prior = read(label)
        for panel in prior["panels"]:
            old_inputs.update(panel["inputs"])
            old_truth.update(tuple(r["truth"][:7]) for src in panel["sources"].values() for r in src)
        old_truth.update(tuple(t["truth"][:7]) for t in prior["targets"])
    for i in range(6):
        old_inputs.update(hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(DEV, i))
        for role, count in (("source", 8), ("target", 3)):
            old_truth.update(tuple(parameters((DEV, i, role, j))[0][:7]) for j in range(count))

    inputs = [h for p in data["panels"] for h in p["inputs"]]
    assert len(inputs) == len(set(inputs)) == 12 and old_inputs.isdisjoint(inputs)

    identities, observations, annotations, second_sweep, near_first_hash = {}, {}, {}, {}, {}
    fits = {m: [] for m in ("sources_joint", "joint", "plugin", "oracle")}
    blocked, expected, seen, missing_sources = [], set(), set(), set()

    for i, p in enumerate(data["panels"]):
        assert p["inputs"] == [hashlib.sha256(t[0].tobytes()).hexdigest() for t in stimuli(CONFIRM, i)]
        for m in METHODS:
            rows = p["sources"][m]
            assert len({r["cell"] for r in rows}) == len(rows)
            missing_sources.update((i, j, m) for j in set(range(8)) - {r["cell"] for r in rows})
            for r in rows:
                cell = tuple(r["truth"][:7])
                assert identities.setdefault((i, "source", r["cell"]), cell) == cell
                fits["sources_" + m].append(r["fit"])
                assert parameters((CONFIRM, i, "source", r["cell"]))[0].tolist() == r["truth"]
                assert r["diagnostics"]["final_n"] == 16384
                assert r["fit"]["valid"] == ("prediction" in r)
            failed = len(rows) != 8 or not all(r["fit"]["valid"] for r in rows)
            assert failed == p[m].get("blocked", False)
            if failed:
                blocked.append([i, m])
                continue
            assert "pilot" in p and set(p["pilot"]) == {"0", "1", "2"}
            for j in range(3):
                lvl, ths = pilot((CONFIRM, i, "target", j))
                assert p["pilot"][str(j)]["level"] == lvl
                assert p["pilot"][str(j)]["thresholds"] == ths
                for c in CONDITIONS:
                    ms = ("joint", "plugin", "oracle") if c in REFERENCE else METHODS
                    for tm in ms:
                        expected.add((i, j, c, tm))

    assert missing_sources == {tuple(e["key"][1:4]) for e in data["errors"] if e["task"] == "source_job"}

    for t in data["targets"]:
        i, j, c, m = key = (t["panel"], t["cell"], t["condition"], t["method"])
        assert key in expected and key not in seen
        seen.add(key)
        assert t["corrected"] is True
        cell = tuple(t["truth"][:7])
        assert identities.setdefault((i, "target", j), cell) == cell
        identity = (CONFIRM, i, "target", j)
        assert parameters(identity)[0].tolist() == t["truth"]
        assert list(covariance(identity, c)) == t["noise_truth"]

        group = (
            "continuous" if c in (*REPEATS, "quarter", "continuous", "correlated", "correlated_high", "gradual")
            else ("random_mix" if c in ("random_mix", "correlated_mix") else c)
        )
        observed = (t["outcome_hash"], t["observed"])
        assert observations.setdefault((i, j, group), observed) == observed

        if c in (*REPEATS, "quarter", "continuous") and m == "joint":
            # Identical full-strength second calibration sweep across scarcity levels and repeats.
            assert second_sweep.setdefault((i, j), t["measurement"][1]["input_hash"]) == t["measurement"][1]["input_hash"]
            assert t["measurement"][1]["used"] == t["measurement"][1]["used"]

        if c in REPEATS:
            lvl = data["panels"][i]["pilot"][str(j)]["level"]
            assert abs(t["level"] - lvl) < 1e-12
            assert near_first_hash.setdefault((i, j), t["measurement"][0]["input_hash"]) == t["measurement"][0]["input_hash"]

        current = stimuli(CONFIRM, i)[0][0]
        for rep_idx, r in enumerate(t["measurement"]):
            scale = t["level"] if rep_idx == 0 else 1.0
            x = scale * current - 5e-12
            assert r["bins"] == 950
            assert r["input_hash"] == hashlib.sha256(x.tobytes()).hexdigest()

        supplied = [r["supplied"] for r in t["measurement"]]
        assert annotations.setdefault((i, j, c), supplied) == supplied
        assert set(t["budgets"]) == {"0", "1", "2"}

        for k, b in t["budgets"].items():
            assert set(b["arms"]) == set(ARMS)
            if k != "0":
                diag = b["diagnostics"]
                assert diag["final_n"] == 16384
                assert diag["period"] in ((400, 500, 600) if diag["family"] == "switching" else (0,))
                scores = diag["profile"]
                best = max(scores, key=scores.get)
                assert diag["family"] == ("single" if scores[best] - scores["single"] < 8.0 else best)
                assert diag["silent"] == all(r["used"]["detected"] == 0 for r in t["measurement"][:int(k)])
            for a in b["arms"].values():
                if k != "0":
                    fits[m].append(a)
                    assert a["valid"] == ("prediction" in a)
                    if a["valid"]:
                        assert len(a["mean_z"]) == 8
                else:
                    assert "prediction" in a
                if "prediction" in a:
                    for field in ("sweeps", "rate_only"):
                        rows = a["prediction"][field]
                        assert [r["observed_spikes"] for r in rows] == t["observed"]
                        for r in rows:
                            assert r["method_crps"] >= 0 and "B1_population_rate_crps" in r
                            assert "B0_always_silent_crps" in r
                            assert ("B2_target_rate_crps" in r) == (k != "0")

    missing = sorted(expected - seen)
    assert missing == sorted(tuple(e["key"][1:5]) for e in data["errors"] if e["task"] == "target_job")
    assert len(identities) == len(set(identities.values())) and old_truth.isdisjoint(identities.values())

    fit_stats = {}
    for m, rows in fits.items():
        assert all(r["valid"] == (r["ess"] >= 200.0) for r in rows)
        fit_stats[m] = dict(
            total=len(rows),
            passed=sum(r["valid"] for r in rows),
            min_ess=min((r["ess"] for r in rows), default=None),
            max_weight=max((r["max_weight"] for r in rows), default=None),
        )
    return dict(
        fits=fit_stats,
        identities=len(identities),
        fresh_inputs=len(inputs),
        blocked=blocked,
        errors=data["errors"],
        missing_jobs=missing,
        seconds=data["seconds"],
    )


def measurement_audit(cells):
    items = [r for cell in cells for r in cell["measurement"]]
    if not items:
        return {}
    out = dict(sweeps=len(items), mask=float(np.mean([r["masked"] for r in items])))
    for label, field in (("used_estimator", "estimate"), ("d1_reference", "estimate_d1")):
        rel_sd = np.array([r[field]["block_sd"] / r["block_sd"] - 1.0 for r in items])
        err_rho = np.array([r[field]["rho"] - r["rho"] for r in items])
        out[label] = dict(
            block_sd_bias=float(rel_sd.mean()),
            block_sd_mae=float(np.abs(rel_sd).mean()),
            block_sd_median_abs=float(np.median(np.abs(rel_sd))),
            block_sd_max_abs=float(np.max(np.abs(rel_sd))),
            rho_bias=float(err_rho.mean()),
            rho_mae=float(np.abs(err_rho).mean()),
            rho_max_abs=float(np.max(np.abs(err_rho))),
        )
    for m in ("supplied", "used"):
        totals = {k: sum(s[m][k] for s in items) for k in ("actual", "detected", "matched", "missed", "extra", "sum_abs_ms")}
        totals.update(
            timing_mae_ms=totals["sum_abs_ms"] / max(1, totals["matched"]),
            recall=totals["matched"] / max(1, totals["actual"]),
            precision=totals["matched"] / max(1, totals["detected"]),
        )
        out[m] = totals
    return out


def diagnostics_summary(group, k):
    entries = [t["budgets"][str(k)] for t in group]
    silent = [b for t, b in zip(group, entries) if not any(r["used"]["detected"] for r in t["measurement"][:k])]
    return dict(
        family=dict(Counter(b["diagnostics"]["family"] for b in entries)),
        period=dict(Counter(b["diagnostics"]["period"] for b in entries)),
        optimizer_failures=sum(not b["diagnostics"]["optimizer_success"] for b in entries),
        silent=len(silent),
        silent_W_valid=sum(b["arms"]["W"]["valid"] for b in silent),
        silent_valid=sum(a["valid"] for b in silent for a in b["arms"].values()),
        silent_total=sum(len(b["arms"]) for b in silent),
    )


def noise_and_nuisance_recovery(group, k, condition):
    """Component and recording-nuisance coverage for W (conditional on family for noise coords)."""
    switch = condition in ("variable_switch", "offgrid_switch")
    mix = condition in ("random_mix", "offgrid", "correlated_mix")
    target = "switching" if switch else ("mixture" if mix else "single")
    fields = ["fast_ms", "slow_ms"] if (switch or mix) else ["time_ms"]
    if mix:
        fields.append("fast_share")

    errors, biases, covered, widths = [], [], [], []
    period_correct = 0
    bsd_err, bsd_bias, bsd_cov, bsd_w = [], [], [], []
    rho_err, rho_bias, rho_cov, rho_w = [], [], [], []

    for t in group:
        b = t["budgets"][str(k)]
        fit = b["arms"]["W"]
        diag = b["diagnostics"]
        if not fit["valid"]:
            continue
        # Recording nuisance diagnostics (available for joint method across all families).
        if "block_sd" in diag and "W" in diag["block_sd"]:
            mean_sd, lo_sd, hi_sd = diag["block_sd"]["W"]
            true_sd = float(np.mean([m["block_sd"] for m in t["measurement"][:k]]))
            bsd_err.append(abs(mean_sd - true_sd) / true_sd)
            bsd_bias.append((mean_sd - true_sd) / true_sd)
            bsd_cov.append(lo_sd <= true_sd <= hi_sd)
            bsd_w.append((hi_sd - lo_sd) / true_sd)
        if "rho" in diag and "W" in diag["rho"]:
            mean_r, lo_r, hi_r = diag["rho"]["W"]
            true_r = float(np.mean([m["rho"] for m in t["measurement"][:k]]))
            rho_err.append(abs(mean_r - true_r))
            rho_bias.append(mean_r - true_r)
            rho_cov.append(lo_r <= true_r <= hi_r)
            rho_w.append(hi_r - lo_r)

        if diag["family"] != target:
            continue
        if switch:
            period_correct += int(diag["period"] == t["noise_truth"][2])
        truth = np.array(t["noise_truth"][:len(fields)], float)
        mean = np.array(fit["noise_mean"], float)
        interval = np.array(fit["noise90"], float)
        assert len(mean) == len(fields)
        errors.append(np.abs(mean - truth))
        biases.append(mean - truth)
        covered.append((interval[:, 0] <= truth) & (truth <= interval[:, 1]))
        widths.append(interval[:, 1] - interval[:, 0])

    result = dict(
        target_family=target,
        n_matched_family=len(errors),
        period_correct=period_correct if switch else None,
    )
    if errors:
        e_arr, b_arr, c_arr, w_arr = np.array(errors), np.array(biases), np.array(covered), np.array(widths)
        for idx, name in enumerate(fields):
            result[name] = dict(
                bias=float(b_arr[:, idx].mean()),
                mae=float(e_arr[:, idx].mean()),
                inside90=int(c_arr[:, idx].sum()),
                median_width90=float(np.median(w_arr[:, idx])),
            )
    if bsd_err:
        result["block_sd"] = dict(
            n=len(bsd_err),
            rel_bias=float(np.mean(bsd_bias)),
            rel_mae=float(np.mean(bsd_err)),
            inside90=int(sum(bsd_cov)),
            median_rel_width90=float(np.median(bsd_w)),
        )
    if rho_err:
        result["rho"] = dict(
            n=len(rho_err),
            bias=float(np.mean(rho_bias)),
            mae=float(np.mean(rho_err)),
            inside90=int(sum(rho_cov)),
            median_width90=float(np.median(rho_w)),
        )
    return result


def _cell_arm_metrics(cell, k, arm):
    k_int = int(k)
    a = cell["budgets"][str(k_int)]["arms"][arm]
    if not a.get("valid", k_int == 0) or "prediction" not in a:
        return None
    sweeps = a["prediction"]["sweeps"]
    crps = float(np.mean([s["method_crps"] for s in sweeps]))
    pred = float(np.mean([s["predicted_spikes"] for s in sweeps]))
    obs = float(np.mean([s["observed_spikes"] for s in sweeps]))
    out = dict(crps=crps, pred=pred, obs=obs)
    if k_int > 0:
        mu = a["mean_z"]
        truth = cell["truth"]
        out.update(
            gap_err=float(mu[3] - truth[3]),
            a_err=float(mu[5] - truth[5]),
            tau_a_rel_err=float(abs(10 ** mu[4] - 10 ** truth[4]) / (10 ** truth[4])),
            a_rel_err=float(abs(mu[5] - truth[5]) / max(truth[5], 1e-6)),
            tau_m_err=float(10 ** mu[0] - 10 ** truth[0]),
            r_err=float(10 ** mu[1] - 10 ** truth[1]),
        )
    return out


def _paired_stats(diffs, panels):
    arr = np.asarray(diffs, float)
    n = len(arr)
    if n == 0:
        return dict(n=0)
    wins = int(np.sum(arr > 0.0))
    sign_p = float(stats.binomtest(wins, n, 0.5).pvalue)
    wilcox_p = float(stats.wilcoxon(arr).pvalue) if n >= 5 and np.any(arr != 0.0) else None
    groups = {}
    for p, d in zip(panels, arr):
        groups.setdefault(str(p), []).append(float(d))
    g_means = {g: float(np.mean(vs)) for g, vs in sorted(groups.items())}
    g_ids = sorted(groups)
    logo = (
        [float(np.mean([d for p, d in zip(panels, arr) if str(p) != g])) for g in g_ids]
        if len(g_ids) > 1 else [float(arr.mean())]
    )
    return dict(
        n=n,
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        sd=float(arr.std(ddof=1)) if n > 1 else 0.0,
        wins=wins,
        sign_p=sign_p,
        wilcoxon_p=wilcox_p,
        group_means=g_means,
        groups_positive=sum(v > 0.0 for v in g_means.values()),
        leave_one_group_out_range=[float(min(logo)), float(max(logo))],
    )


def scarcity_analysis(data):
    """Repeated-measures causal analysis of spike availability, amplitude/censoring, and excitability."""
    joint_targets = [t for t in data["targets"] if t["method"] == "joint"]
    by_id = {}
    for t in joint_targets:
        if t["condition"] in (*REPEATS, "quarter", "continuous"):
            by_id.setdefault((t["panel"], t["cell"]), {})[t["condition"]] = t

    pilot_rows = []
    discordant_rows = []
    amplitude_silent_rows = []
    target_weighted_near = {k: {arm: [] for arm in ARMS} for k in ("1", "2")}
    spike_strata = {label: {} for label in ("0", "1", "2", "3+")}

    for (panel, cell), cmap in sorted(by_id.items()):
        pinfo = data["panels"][panel]["pilot"][str(cell)]
        near_cells = [cmap[c] for c in REPEATS if c in cmap]
        dets = [c["measurement"][0]["used"]["detected"] for c in near_cells]
        acts = [c["measurement"][0]["used"]["actual"] for c in near_cells]
        n_sil = sum(d == 0 for d in dets)
        n_act = sum(d > 0 for d in dets)
        disc = (n_sil > 0) and (n_act > 0)
        pilot_rows.append(dict(
            panel=panel,
            cell=cell,
            family=data["panels"][panel]["name"],
            level=pinfo["level"],
            threshold_min=min(pinfo["thresholds"]),
            threshold_max=max(pinfo["thresholds"]),
            detected_counts=dets,
            actual_counts=acts,
            n_silent=n_sil,
            n_active=n_act,
            discordant=disc,
            truth_gap=float(near_cells[0]["truth"][3]),
            truth_a=float(near_cells[0]["truth"][5]),
            truth_r=float(10 ** near_cells[0]["truth"][1]),
            truth_tau_m=float(10 ** near_cells[0]["truth"][0]),
            truth_sigma=float(near_cells[0]["truth"][6]),
            observed_heldout=float(np.mean(near_cells[0]["observed"])),
        ))

        # Target-weighted averages across all 5 near-threshold repeats (k=1 and k=2).
        for k_str in ("1", "2"):
            for arm in ARMS:
                w_ms = [_cell_arm_metrics(c, k_str, "W") for c in near_cells]
                a_ms = [_cell_arm_metrics(c, k_str, arm) for c in near_cells]
                if all(w_ms) and all(a_ms):
                    target_weighted_near[k_str][arm].append(dict(
                        panel=panel,
                        cell=cell,
                        w_crps=float(np.mean([m["crps"] for m in w_ms])),
                        a_crps=float(np.mean([m["crps"] for m in a_ms])),
                        raw_gain=float(np.mean([w["crps"] - a["crps"] for w, a in zip(w_ms, a_ms)])),
                    ))

        # Within-fixed-amplitude spike count strata (grouped by target first so each target has equal weight).
        for c in near_cells:
            d = c["measurement"][0]["used"]["detected"]
            label = "0" if d == 0 else ("1" if d == 1 else ("2" if d == 2 else "3+"))
            mw, ms = _cell_arm_metrics(c, "1", "W"), _cell_arm_metrics(c, "1", "S")
            if mw and ms:
                spike_strata[label].setdefault((panel, cell), []).append(
                    (mw["crps"], ms["crps"], mw["crps"] - ms["crps"], mw["gap_err"], mw["a_err"], mw["pred"], ms["pred"])
                )

        # Within-neuron silent vs active contrast at IDENTICAL fixed near-threshold amplitude.
        sil_cells = [c for c in near_cells if c["measurement"][0]["used"]["detected"] == 0]
        act_cells = [c for c in near_cells if c["measurement"][0]["used"]["detected"] > 0]
        if sil_cells and act_cells:
            entry = dict(panel=panel, cell=cell, level=pinfo["level"], n_silent=len(sil_cells), n_active=len(act_cells),
                         k1={}, k2={})
            for k_str, bucket in (("1", "k1"), ("2", "k2")):
                for arm in ARMS:
                    sw = [_cell_arm_metrics(c, k_str, "W") for c in sil_cells]
                    sa = [_cell_arm_metrics(c, k_str, arm) for c in sil_cells]
                    aw = [_cell_arm_metrics(c, k_str, "W") for c in act_cells]
                    aa = [_cell_arm_metrics(c, k_str, arm) for c in act_cells]
                    if all(sw) and all(sa) and all(aw) and all(aa):
                        sg = float(np.mean([w["crps"] - a["crps"] for w, a in zip(sw, sa)]))
                        ag = float(np.mean([w["crps"] - a["crps"] for w, a in zip(aw, aa)]))
                        entry[bucket][arm] = dict(
                            silent_w_crps=float(np.mean([w["crps"] for w in sw])),
                            silent_arm_crps=float(np.mean([a["crps"] for a in sa])),
                            silent_raw_gain=sg,
                            active_w_crps=float(np.mean([w["crps"] for w in aw])),
                            active_arm_crps=float(np.mean([a["crps"] for a in aa])),
                            active_raw_gain=ag,
                            delta_silent_minus_active=sg - ag,
                            silent_pred=float(np.mean([a["pred"] for a in sa])),
                            active_pred=float(np.mean([a["pred"] for a in aa])),
                            silent_gap_err=float(np.mean([a["gap_err"] for a in sa])),
                            active_gap_err=float(np.mean([a["gap_err"] for a in aa])),
                            silent_a_err=float(np.mean([a["a_err"] for a in sa])),
                            active_a_err=float(np.mean([a["a_err"] for a in aa])),
                            silent_a_rel_err=float(np.mean([a["a_rel_err"] for a in sa])),
                            active_a_rel_err=float(np.mean([a["a_rel_err"] for a in aa])),
                        )
            entry["silent_peak_above_el"] = float(np.mean([c["measurement"][0]["peak_mv"] - c["truth"][2] for c in sil_cells]))
            discordant_rows.append(entry)

        # Within-neuron stimulus amplitude / one-sided censoring contrast holding silence fixed (quarter silent vs near silent).
        q_cell = cmap.get("quarter")
        if q_cell is not None and q_cell["measurement"][0]["used"]["detected"] == 0 and sil_cells:
            q_entry = dict(
                panel=panel,
                cell=cell,
                level=pinfo["level"],
                quarter_peak_above_el=float(q_cell["measurement"][0]["peak_mv"] - q_cell["truth"][2]),
                near_silent_peak_above_el=float(np.mean([c["measurement"][0]["peak_mv"] - c["truth"][2] for c in sil_cells])),
                arms={},
            )
            for arm in ARMS:
                qw, qa = _cell_arm_metrics(q_cell, "1", "W"), _cell_arm_metrics(q_cell, "1", arm)
                sw = [_cell_arm_metrics(c, "1", "W") for c in sil_cells]
                sa = [_cell_arm_metrics(c, "1", arm) for c in sil_cells]
                if qw and qa and all(sw) and all(sa):
                    qg = float(qw["crps"] - qa["crps"])
                    nsg = float(np.mean([w["crps"] - a["crps"] for w, a in zip(sw, sa)]))
                    q_entry["arms"][arm] = dict(
                        quarter_w_crps=qw["crps"],
                        quarter_arm_crps=qa["crps"],
                        quarter_raw_gain=qg,
                        near_silent_w_crps=float(np.mean([w["crps"] for w in sw])),
                        near_silent_arm_crps=float(np.mean([a["crps"] for a in sa])),
                        near_silent_raw_gain=nsg,
                        delta_near_minus_quarter=nsg - qg,
                        quarter_pred=qa["pred"],
                        near_silent_pred=float(np.mean([a["pred"] for a in sa])),
                        quarter_gap_err=qa["gap_err"],
                        near_silent_gap_err=float(np.mean([a["gap_err"] for a in sa])),
                        quarter_a_err=qa["a_err"],
                        near_silent_a_err=float(np.mean([a["a_err"] for a in sa])),
                    )
            amplitude_silent_rows.append(q_entry)

    # Aggregate discordant within-neuron statistics.
    disc_summary = {"k1": {}, "k2": {}}
    for k_key in ("k1", "k2"):
        for arm in ARMS:
            sub = [r for r in discordant_rows if arm in r[k_key]]
            if not sub:
                continue
            panels = [r["panel"] for r in sub]
            sil_g = [r[k_key][arm]["silent_raw_gain"] for r in sub]
            act_g = [r[k_key][arm]["active_raw_gain"] for r in sub]
            del_g = [r[k_key][arm]["delta_silent_minus_active"] for r in sub]
            sil_w = float(np.mean([r[k_key][arm]["silent_w_crps"] for r in sub]))
            act_w = float(np.mean([r[k_key][arm]["active_w_crps"] for r in sub]))
            disc_summary[k_key][arm] = dict(
                targets=len(sub),
                silent_w_crps=sil_w,
                silent_arm_crps=float(np.mean([r[k_key][arm]["silent_arm_crps"] for r in sub])),
                silent_raw_gain=float(np.mean(sil_g)),
                silent_ratio_gain=float(np.mean(sil_g) / sil_w) if sil_w > 0 else None,
                silent_wins=sum(x > 0 for x in sil_g),
                active_w_crps=act_w,
                active_arm_crps=float(np.mean([r[k_key][arm]["active_arm_crps"] for r in sub])),
                active_raw_gain=float(np.mean(act_g)),
                active_ratio_gain=float(np.mean(act_g) / act_w) if act_w > 0 else None,
                active_wins=sum(x > 0 for x in act_g),
                delta_silent_minus_active=_paired_stats(del_g, panels),
                silent_pred_spikes=float(np.mean([r[k_key][arm]["silent_pred"] for r in sub])),
                active_pred_spikes=float(np.mean([r[k_key][arm]["active_pred"] for r in sub])),
                silent_gap_bias=float(np.mean([r[k_key][arm]["silent_gap_err"] for r in sub])),
                active_gap_bias=float(np.mean([r[k_key][arm]["active_gap_err"] for r in sub])),
                silent_a_bias=float(np.mean([r[k_key][arm]["silent_a_err"] for r in sub])),
                active_a_bias=float(np.mean([r[k_key][arm]["active_a_err"] for r in sub])),
                silent_a_rel_mae=float(np.mean([r[k_key][arm]["silent_a_rel_err"] for r in sub])),
                active_a_rel_mae=float(np.mean([r[k_key][arm]["active_a_rel_err"] for r in sub])),
            )

    # Aggregate amplitude-holding-silence-fixed contrast.
    amp_summary = {}
    for arm in ARMS:
        sub = [r for r in amplitude_silent_rows if arm in r["arms"]]
        if not sub:
            continue
        panels = [r["panel"] for r in sub]
        qg = [r["arms"][arm]["quarter_raw_gain"] for r in sub]
        nsg = [r["arms"][arm]["near_silent_raw_gain"] for r in sub]
        dg = [r["arms"][arm]["delta_near_minus_quarter"] for r in sub]
        qw = float(np.mean([r["arms"][arm]["quarter_w_crps"] for r in sub]))
        nsw = float(np.mean([r["arms"][arm]["near_silent_w_crps"] for r in sub]))
        amp_summary[arm] = dict(
            targets=len(sub),
            quarter_peak_above_el=float(np.mean([r["quarter_peak_above_el"] for r in sub])),
            near_silent_peak_above_el=float(np.mean([r["near_silent_peak_above_el"] for r in sub])),
            quarter_w_crps=qw,
            quarter_raw_gain=float(np.mean(qg)),
            quarter_ratio_gain=float(np.mean(qg) / qw) if qw > 0 else None,
            near_silent_w_crps=nsw,
            near_silent_raw_gain=float(np.mean(nsg)),
            near_silent_ratio_gain=float(np.mean(nsg) / nsw) if nsw > 0 else None,
            delta_near_minus_quarter=_paired_stats(dg, panels),
            quarter_pred=float(np.mean([r["arms"][arm]["quarter_pred"] for r in sub])),
            near_silent_pred=float(np.mean([r["arms"][arm]["near_silent_pred"] for r in sub])),
            quarter_gap_bias=float(np.mean([r["arms"][arm]["quarter_gap_err"] for r in sub])),
            near_silent_gap_bias=float(np.mean([r["arms"][arm]["near_silent_gap_err"] for r in sub])),
            quarter_a_bias=float(np.mean([r["arms"][arm]["quarter_a_err"] for r in sub])),
            near_silent_a_bias=float(np.mean([r["arms"][arm]["near_silent_a_err"] for r in sub])),
        )

    # Aggregate equal-target-weight pooled near repeats.
    near_pooled = {}
    for k_str in ("1", "2"):
        near_pooled[k_str] = {}
        for arm in ARMS:
            rows = target_weighted_near[k_str][arm]
            if not rows:
                continue
            w_mean = float(np.mean([r["w_crps"] for r in rows]))
            g_arr = [r["raw_gain"] for r in rows]
            near_pooled[k_str][arm] = dict(
                targets=len(rows),
                w_crps=w_mean,
                arm_crps=float(np.mean([r["a_crps"] for r in rows])),
                ratio_gain=float(np.mean(g_arr) / w_mean) if w_mean > 0 else None,
                raw_gain=_paired_stats(g_arr, [r["panel"] for r in rows]),
            )

    # Aggregate fixed-amplitude spike-count strata (both repeat-level and equal-target-weight!).
    strata_summary = {}
    for label, by_t in spike_strata.items():
        if not by_t:
            strata_summary[label] = dict(repeats=0, distinct_targets=0)
            continue
        all_obs = [v for vs in by_t.values() for v in vs]
        t_w = [float(np.mean([v[0] for v in vs])) for vs in by_t.values()]
        t_s = [float(np.mean([v[1] for v in vs])) for vs in by_t.values()]
        t_g = [float(np.mean([v[2] for v in vs])) for vs in by_t.values()]
        t_gap = [float(np.mean([v[3] for v in vs])) for vs in by_t.values()]
        t_a = [float(np.mean([v[4] for v in vs])) for vs in by_t.values()]
        t_pw = [float(np.mean([v[5] for v in vs])) for vs in by_t.values()]
        t_ps = [float(np.mean([v[6] for v in vs])) for vs in by_t.values()]
        strata_summary[label] = dict(
            repeats=len(all_obs),
            distinct_targets=len(by_t),
            target_weighted_w_crps=float(np.mean(t_w)),
            target_weighted_s_crps=float(np.mean(t_s)),
            target_weighted_raw_gain=float(np.mean(t_g)),
            target_weighted_ratio_gain=float(np.mean(t_g) / np.mean(t_w)) if np.mean(t_w) > 0 else None,
            target_wins=sum(x > 0 for x in t_g),
            repeat_wins=sum(v[2] > 0 for v in all_obs),
            w_gap_bias=float(np.mean(t_gap)),
            w_a_bias=float(np.mean(t_a)),
            w_pred_spikes=float(np.mean(t_pw)),
            s_pred_spikes=float(np.mean(t_ps)),
        )

    # Excitability & covariate correlations across targets.
    cov_corr = {}
    disc_map = {(r["panel"], r["cell"]): r for r in discordant_rows}
    q_map = {(r["panel"], r["cell"]): r for r in amplitude_silent_rows}
    covariates = ("level", "truth_gap", "truth_a", "truth_r", "truth_tau_m", "truth_sigma", "observed_heldout")
    for outcome_name, getter in (
        ("near_silent_S_gain", lambda p: disc_map[(p["panel"], p["cell"])]["k1"]["S"]["silent_raw_gain"] if (p["panel"], p["cell"]) in disc_map else None),
        ("near_active_S_gain", lambda p: disc_map[(p["panel"], p["cell"])]["k1"]["S"]["active_raw_gain"] if (p["panel"], p["cell"]) in disc_map else None),
        ("delta_silent_minus_active", lambda p: disc_map[(p["panel"], p["cell"])]["k1"]["S"]["delta_silent_minus_active"] if (p["panel"], p["cell"]) in disc_map else None),
        ("quarter_S_gain", lambda p: q_map[(p["panel"], p["cell"])]["arms"]["S"]["quarter_raw_gain"] if (p["panel"], p["cell"]) in q_map else None),
    ):
        cov_corr[outcome_name] = {}
        for cname in covariates:
            pairs = [(p[cname], getter(p)) for p in pilot_rows if getter(p) is not None]
            if len(pairs) >= 4:
                xs, ys = zip(*pairs)
                pr, pp = stats.pearsonr(xs, ys)
                sr, sp = stats.spearmanr(xs, ys)
                cov_corr[outcome_name][cname] = dict(n=len(pairs), pearson_r=float(pr), pearson_p=float(pp),
                                                     spearman_r=float(sr), spearman_p=float(sp))

    return dict(
        pilot_summary=dict(
            targets=len(pilot_rows),
            discordant_targets=sum(r["discordant"] for r in pilot_rows),
            discordant_groups=len({r["panel"] for r in pilot_rows if r["discordant"]}),
            total_repeats=sum(r["n_silent"] + r["n_active"] for r in pilot_rows),
            silent_repeats=sum(r["n_silent"] for r in pilot_rows),
            active_repeats=sum(r["n_active"] for r in pilot_rows),
            level_min=float(min(r["level"] for r in pilot_rows)),
            level_median=float(np.median([r["level"] for r in pilot_rows])),
            level_max=float(max(r["level"] for r in pilot_rows)),
            per_target=pilot_rows,
        ),
        near_pooled_target_weighted=near_pooled,
        within_neuron_discordant=disc_summary,
        within_neuron_amplitude_silent=amp_summary,
        fixed_amplitude_spike_strata=strata_summary,
        covariate_correlations=cov_corr,
        discordant_per_target=discordant_rows,
        amplitude_silent_per_target=amplitude_silent_rows,
    )


def build(data):
    result = dict(audit=check(data), sources={}, conditions={}, failures=[], optimizer_warnings=[])
    for m in METHODS:
        src = [r for p in data["panels"] for r in p["sources"][m]]
        result["sources"][m] = recovery([(r["fit"], r["truth"]) for r in src])
        result["sources"][m]["family"] = dict(Counter(r["diagnostics"]["family"] for r in src))
        for i, p in enumerate(data["panels"]):
            for r in p["sources"][m]:
                if not r["diagnostics"]["optimizer_success"]:
                    result["optimizer_warnings"].append([m, i, "source", r["cell"]])
                if not r["fit"]["valid"]:
                    result["failures"].append(dict(method=m, panel=i, cell=r["cell"], role="source", ess=r["fit"]["ess"]))

    for c in CONDITIONS:
        cells = [t for t in data["targets"] if t["condition"] == c]
        ms = ("joint", "plugin", "oracle") if c in REFERENCE else METHODS
        groups = {m: [t for t in cells if t["method"] == m] for m in ms}
        j_rows = groups["joint"]
        item = dict(
            measurement={m: measurement_audit(rows) for m, rows in groups.items()},
            true_first=[r["measurement"][0]["used"]["actual"] for r in j_rows],
            detected_first=[r["measurement"][0]["used"]["detected"] for r in j_rows],
            budgets={},
        )
        for k in (0, 1, 2):
            row = {m: summarize(rows, k) for m, rows in groups.items()}
            s = row["joint"]["S"]
            if s["complete"]:
                leave = [
                    float(np.mean([d for (g, _), d in zip(s["pair_ids"], s["paired_raw_gain"]) if g != i]))
                    for i in range(6)
                ]
                s["leave_group_out_raw_range"] = [min(leave), max(leave)]
            if c in REFERENCE:
                row["joint_vs_plugin"] = {a: compare(groups["joint"], groups["plugin"], k, a) for a in ARMS}
                row["joint_vs_oracle"] = {a: compare(groups["joint"], groups["oracle"], k, a) for a in ARMS}
                row["plugin_vs_oracle"] = {a: compare(groups["plugin"], groups["oracle"], k, a) for a in ARMS}
            if k:
                row["diagnostics"] = {m: diagnostics_summary(rows, k) for m, rows in groups.items()}
                row["components"] = {m: noise_and_nuisance_recovery(rows, k, c) for m, rows in groups.items()}
            item["budgets"][str(k)] = row
        result["conditions"][c] = item

        for t in cells:
            for k in ("1", "2"):
                b = t["budgets"][k]
                if not b["diagnostics"]["optimizer_success"]:
                    result["optimizer_warnings"].append([t["method"], t["panel"], "target", t["cell"], c, int(k)])
                for name, fit in b["arms"].items():
                    if not fit["valid"]:
                        result["failures"].append(dict(
                            panel=t["panel"],
                            cell=t["cell"],
                            condition=c,
                            method=t["method"],
                            budget=int(k),
                            arm=name,
                            ess=fit["ess"],
                            events=sum(m["used"]["detected"] for m in t["measurement"][:int(k)]),
                        ))

    result["scarcity"] = scarcity_analysis(data)
    return _clean_json(result)


if __name__ == "__main__":
    report = build(read("v17_full"))
    dest = RESULTS / "e0b_v17_summary.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    print(report["audit"])
