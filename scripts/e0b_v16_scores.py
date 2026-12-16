"""Paired CRPS reductions for the generated v1.6 study. Positive favors the candidate."""
from math import isfinite
from statistics import fmean, median

if __package__:
    from .e0b_v13_summary import recovery
else:
    from e0b_v13_summary import recovery


ARMS = ("W", "S", "S-", "S+", "Sx3")
BASELINES = {"B0": "B0_always_silent_crps", "B1": "B1_population_rate_crps",
             "B2": "B2_target_rate_crps", "rate_only": "method_crps"}


def _arm(cell, k, name):
    return cell["budgets"].get(str(k), {}).get("arms", {}).get(name, {})


def _predictions(cells, k, name):
    """Require a valid fit and both held-out sweeps for each scored cell."""
    out = {}
    seen = set()
    for cell in cells:
        key = (cell["panel"], cell["cell"])
        if key in seen:
            raise ValueError(f"Repeated target identity {key}")
        seen.add(key)
        fit = _arm(cell, k, name)
        pred = fit.get("prediction")
        if not fit.get("valid", k == 0) or not pred or len(pred["sweeps"]) != 2:
            continue
        sweeps = pred["sweeps"]
        if all(isfinite(r["method_crps"]) and r["method_crps"] >= 0 for r in sweeps):
            out[key] = pred
    return out


def _reduction(scores, refs, complete):
    """Always retain raw differences, including rows with a zero reference."""
    raw = [y-x for x, y in zip(scores, refs, strict=True)]
    relative = [d/y if y > 0 else None for d, y in zip(raw, refs)]
    defined = complete and None not in relative
    return dict(wins=sum(d > 0 for d in raw), mean_crps=fmean(scores) if complete else None,
                reference_crps=fmean(refs) if complete else None,
                mean_raw_gain=fmean(raw) if complete else None,
                ratio_gain=fmean(raw)/fmean(refs) if complete and fmean(refs) > 0 else None,
                mean_relative_gain=fmean(relative) if defined else None,
                median_relative_gain=median(relative) if defined else None,
                paired_raw_gain=raw, paired_relative_gain=relative)


def _paired(left, right, expected):
    keys = sorted(left.keys() & right.keys())
    complete = len(keys) == len(left) == len(right) == expected and expected > 0
    for key in keys:
        for a, b in zip(left[key]["sweeps"], right[key]["sweeps"]):
            if a["observed_spikes"] != b["observed_spikes"]:
                raise ValueError(f"Different held-out responses at {key}")

    def scores(pool):
        return [fmean(r["method_crps"] for r in pool[key]["sweeps"]) for key in keys]

    def spikes(field):
        return fmean(r[field] for key in keys for r in left[key]["sweeps"]) if complete else None

    stats = _reduction(scores(left), scores(right), complete)
    groups = {}
    for (panel, _), d in zip(keys, stats["paired_raw_gain"]):
        groups.setdefault(str(panel), []).append(d)
    stats.update(pairs=len(keys), expected=expected, complete=complete,
                 pair_ids=[list(key) for key in keys],
                 group_raw_gain={g: fmean(ds) for g, ds in groups.items()} if complete else None,
                 predicted=spikes("predicted_spikes"), observed=spikes("observed_spikes"))
    return stats


def _baseline(predictions, name, expected):
    """Average the two sweeps within target. Keep legacy skill by sweep separately."""
    field = BASELINES[name]
    scores, refs, skill = [], [], []
    for pred in predictions.values():
        rows = pred["sweeps"]
        other = pred.get("rate_only", []) if name == "rate_only" else rows
        if len(other) != 2 or not all(r.get(field) is not None and isfinite(r[field])
                                      and r[field] >= 0 for r in other):
            continue
        scores.append(fmean(r["method_crps"] for r in rows))
        refs.append(fmean(r[field] for r in other))
        skill.extend(1-a["method_crps"]/b[field] if b[field] else None for a, b in zip(rows, other))
    complete = len(scores) == len(predictions) == expected and expected > 0
    gain = _reduction(scores, refs, complete)
    return dict(pairs=len(scores), wins=gain["wins"], reference_crps=gain["reference_crps"],
                mean_raw_gain=gain["mean_raw_gain"], ratio_gain=gain["ratio_gain"],
                mean_sweep_skill=fmean(skill) if complete and None not in skill else None,
                undefined_sweeps=skill.count(None))


def summarize(cells, k, expected=18):
    """Summarize a single condition and method. The reference arm is always W."""
    cells = list(cells)
    weak = _predictions(cells, k, "W")
    result = {}
    for name in ARMS:
        pred = _predictions(cells, k, name)
        row = _paired(pred, weak, expected)
        row["baselines"] = {b: _baseline(pred, b, expected) for b in BASELINES if k or b != "B2"}
        if k:
            fits = [(_arm(c, k, name), c["truth"]) for c in cells]
            row["recovery"] = recovery([(a, t) for a, t in fits if "valid" in a])
        result[name] = row
    return result


def compare(left, right, k, arm="W", expected=18):
    """Compare two methods on matching identities. Gain is right CRPS minus left CRPS."""
    return _paired(_predictions(left, k, arm), _predictions(right, k, arm), expected)
