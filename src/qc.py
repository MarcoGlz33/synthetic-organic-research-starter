"""Sweep quality control and state-stability flags for E0. DRAFT rule v0.1.

The rule is specified in ``experiments/E0_cell_prior_transfer/qc_rule.md``.
It has three parts:

A. Acquisition QC per sweep. This is the only part that can exclude a sweep.
   Thresholds are Allen "Ephys QC Criteria v1.1" (IPFX defaults); see
   ``evidence/ipfx_qc_criteria_v1_1.json``.
B. State flags between a target's calibration and prediction sweeps, from
   pre-stimulus metadata only. They flag; they do not exclude.
C. Consistency of the calibration sweeps' own responses, for budgets with two
   calibration sweeps. It uses calibration evidence only, and it flags.

Response fields (spike counts, peak deflection) are removed by
:func:`strip_response_fields` before any check sees the metadata, so cohort
outcomes cannot influence eligibility. The flag thresholds in
``STATE_FLAG_THRESHOLDS`` are provisional placeholders for the project owner
to confirm. They were chosen from the development cell only.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import binomtest

__all__ = [
    "RESPONSE_FIELDS",
    "SWEEP_QC_CRITERIA",
    "STATE_FLAG_THRESHOLDS",
    "QCResult",
    "strip_response_fields",
    "sweep_qc",
    "state_flags",
    "calibration_consistency",
]

RESPONSE_FIELDS = frozenset({"num_spikes", "peak_deflection"})

# Allen Ephys QC Criteria v1.1 (IPFX ipfx/defaults/qc_criteria.json): the
# sweep-level subset available in Allen sweep metadata.
SWEEP_QC_CRITERIA = {
    "pre_noise_rms_mv": (None, 0.07),
    "post_noise_rms_mv": (None, 0.07),
    "slow_noise_rms_mv": (None, 0.5),
    "vm_delta_mv": (None, 1.0),
    "leak_pa": (-100.0, 100.0),
}

# Provisional (DRAFT v0.1). Development cell 469803127 spans 1.7 mV in
# pre-stimulus Vm and 8.8 pA in bias current across its noise sweeps, while
# its spike counts fell four-fold; these values would not flag it.
STATE_FLAG_THRESHOLDS = {
    "pre_vm_shift_mv": 2.0,
    "bias_shift_pa": 10.0,
    "calibration_consistency_alpha": 0.01,
}


@dataclass
class QCResult:
    passed: bool
    failures: List[str] = field(default_factory=list)
    values: Dict[str, Optional[float]] = field(default_factory=dict)


def strip_response_fields(meta: Mapping) -> dict:
    """Copy of a sweep-metadata record without any response field."""
    return {k: v for k, v in meta.items() if k not in RESPONSE_FIELDS}


def _number(meta, key):
    value = meta.get(key)
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def sweep_qc(meta: Mapping) -> QCResult:
    """Part A: pass/fail on the Allen sweep criteria. Missing values fail."""
    if RESPONSE_FIELDS & set(meta):
        raise ValueError("strip response fields before QC (use strip_response_fields)")
    failures, values = [], {}
    for key, (lo, hi) in SWEEP_QC_CRITERIA.items():
        x = _number(meta, key)
        values[key] = x
        if x is None:
            failures.append(f"{key}: missing")
        elif key == "vm_delta_mv" and abs(x) > hi:
            failures.append(f"{key}: |{x:.3g}| > {hi}")
        elif lo is not None and x < lo:
            failures.append(f"{key}: {x:.3g} < {lo}")
        elif hi is not None and x > hi:
            failures.append(f"{key}: {x:.3g} > {hi}")
    return QCResult(not failures, failures, values)


def state_flags(calibration: Sequence[Mapping], target: Mapping,
                thresholds: Mapping = STATE_FLAG_THRESHOLDS) -> QCResult:
    """Part B: flag a target sweep whose pre-stimulus state differs from calibration.

    Compares pre-stimulus Vm and bias current (Allen ``leak_pa``) with the mean
    over the calibration sweeps. ``passed`` is False when any flag is raised;
    a flag never excludes data by itself.
    """
    if not calibration:
        return QCResult(True, [], {"note": None})
    for m in list(calibration) + [target]:
        if RESPONSE_FIELDS & set(m):
            raise ValueError("strip response fields before state checks")
    flags, values = [], {}
    for key, limit_key, unit in (("pre_vm_mv", "pre_vm_shift_mv", "mV"), ("leak_pa", "bias_shift_pa", "pA")):
        ref = [_number(m, key) for m in calibration]
        x = _number(target, key)
        if x is None or any(r is None for r in ref):
            flags.append(f"{key}: missing")
            values[f"{key}_shift"] = None
            continue
        shift = x - float(np.mean(ref))
        values[f"{key}_shift"] = shift
        if abs(shift) > thresholds[limit_key]:
            flags.append(f"{key} shift {shift:+.2f} {unit} exceeds {thresholds[limit_key]} {unit}")
    return QCResult(not flags, flags, values)


def calibration_consistency(count_a: int, count_b: int,
                            alpha: float = STATE_FLAG_THRESHOLDS["calibration_consistency_alpha"]) -> QCResult:
    """Part C: are two calibration sweeps' spike counts compatible with one rate?

    Under a common Poisson rate, ``count_a`` given the total is Binomial(total,
    0.5). An exact two-sided test below ``alpha`` raises a flag. Use only the
    calibration sweeps' own counts, never a held-out sweep.
    """
    a, b = int(count_a), int(count_b)
    if a < 0 or b < 0:
        raise ValueError("counts must be non-negative")
    total = a + b
    if total == 0:
        return QCResult(True, [], {"p_value": 1.0, "count_a": 0, "count_b": 0})
    p = float(binomtest(a, total, 0.5).pvalue)
    flags = [] if p >= alpha else [f"calibration counts {a} vs {b} differ (p={p:.2g} < {alpha})"]
    return QCResult(not flags, flags, {"p_value": p, "count_a": a, "count_b": b})
