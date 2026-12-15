"""Sweep quality control and state flags for E0. FROZEN rule v1.0 (2026-12-15).

Specified in ``experiments/E0_cell_prior_transfer/qc_rule.md``. Do not change
thresholds or logic here without a new rule version recorded in DECISIONS.md.

0. Model input is stimulus + amplifier bias current (``src/nwb1.Sweep.total_current_a``).
A. Acquisition QC per sweep, Allen "Ephys QC Criteria v1.1" (IPFX defaults;
   ``evidence/ipfx_qc_criteria_v1_1.json``). The only part that excludes data.
   A missing bias value may be replaced by the NWB ``bias_current``.
B. State flag: pre-stimulus Vm shift between a target and its calibration
   sweeps. Bias shifts are reported but not flagged, because bias is a model
   input. Flags never exclude.
C. Calibration consistency, per noise epoch, exact binomial tests with a
   Bonferroni correction over the tests performed. Calibration responses only.

Response fields are removed by :func:`strip_response_fields` before any check
sees metadata, and the checks refuse records that still carry them.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import binomtest

__all__ = [
    "RULE_VERSION",
    "RESPONSE_FIELDS",
    "SWEEP_QC_CRITERIA",
    "STATE_FLAG_THRESHOLDS",
    "QCResult",
    "strip_response_fields",
    "sweep_qc",
    "state_flags",
    "calibration_consistency",
]

RULE_VERSION = "1.0"

RESPONSE_FIELDS = frozenset({"num_spikes", "peak_deflection"})

# Allen Ephys QC Criteria v1.1 (IPFX ipfx/defaults/qc_criteria.json): the
# sweep-level subset available in Allen sweep metadata. Bounds are inclusive.
SWEEP_QC_CRITERIA = {
    "pre_noise_rms_mv": (None, 0.07),
    "post_noise_rms_mv": (None, 0.07),
    "slow_noise_rms_mv": (None, 0.5),
    "vm_delta_mv": (None, 1.0),
    "leak_pa": (-100.0, 100.0),
}

# Chosen from development cell 469803127 only (it spans 1.7 mV across its
# noise sweeps), before the cohort metadata dry run.
STATE_FLAG_THRESHOLDS = {
    "pre_vm_shift_mv": 2.0,
    "calibration_consistency_alpha": 0.01,
}


@dataclass
class QCResult:
    passed: bool
    failures: List[str] = field(default_factory=list)
    values: Dict[str, object] = field(default_factory=dict)


def strip_response_fields(meta: Mapping) -> dict:
    """Copy of a sweep-metadata record without any response field."""
    return {k: v for k, v in meta.items() if k not in RESPONSE_FIELDS}


def _refuse_responses(*records):
    for m in records:
        if RESPONSE_FIELDS & set(m):
            raise ValueError("strip response fields before QC (use strip_response_fields)")


def _number(meta, key):
    value = meta.get(key)
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def sweep_qc(meta: Mapping, nwb_bias_current_pa: Optional[float] = None) -> QCResult:
    """Part A: pass/fail on the Allen sweep criteria.

    A missing value fails, except that a missing ``leak_pa`` is replaced by
    ``nwb_bias_current_pa`` (the NWB ``bias_current``, in pA) when given.
    ``values["leak_pa_source"]`` records which was used.
    """
    _refuse_responses(meta)
    failures, values = [], {}
    for key, (lo, hi) in SWEEP_QC_CRITERIA.items():
        x = _number(meta, key)
        if key == "leak_pa":
            values["leak_pa_source"] = "metadata"
            if x is None and nwb_bias_current_pa is not None:
                x = float(nwb_bias_current_pa)
                values["leak_pa_source"] = "nwb_bias_current"
            elif x is None:
                values["leak_pa_source"] = None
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
    """Part B: flag a target whose pre-stimulus Vm differs from its calibration sweeps.

    The bias-current shift is reported in ``values`` but never flags.
    ``passed`` is False when a flag is raised; a flag never excludes data.
    """
    if not calibration:
        return QCResult(True, [], {})
    _refuse_responses(*calibration, target)
    flags, values = [], {}
    for key in ("pre_vm_mv", "leak_pa"):
        ref = [_number(m, key) for m in calibration]
        x = _number(target, key)
        shift = None if x is None or any(r is None for r in ref) else x - float(np.mean(ref))
        values[f"{key}_shift"] = shift
    shift = values["pre_vm_mv_shift"]
    if shift is None:
        flags.append("pre_vm_mv: missing")
    elif abs(shift) > thresholds["pre_vm_shift_mv"]:
        flags.append(f"pre_vm_mv shift {shift:+.2f} mV exceeds {thresholds['pre_vm_shift_mv']} mV")
    return QCResult(not flags, flags, values)


def calibration_consistency(epoch_counts_a: Sequence[int], epoch_counts_b: Sequence[int],
                            alpha: float = STATE_FLAG_THRESHOLDS["calibration_consistency_alpha"]) -> QCResult:
    """Part C: are two calibration sweeps compatible with one rate in every epoch?

    For each noise epoch with at least one spike in total, an exact two-sided
    binomial test of ``a`` out of ``a + b`` against 0.5 (equal Poisson rates).
    An epoch with no spikes in either sweep is not a test. The flag is raised
    when any p-value is below ``alpha / m``, with ``m`` the number of tests
    performed (Bonferroni). Use calibration sweeps' own counts only.
    """
    a = [int(x) for x in epoch_counts_a]
    b = [int(x) for x in epoch_counts_b]
    if len(a) != len(b) or not a:
        raise ValueError("need matching, non-empty per-epoch counts")
    if min(a + b) < 0:
        raise ValueError("counts must be non-negative")
    tests = [(i, x, y, float(binomtest(x, x + y, 0.5).pvalue)) for i, (x, y) in enumerate(zip(a, b)) if x + y > 0]
    m = len(tests)
    threshold = alpha / m if m else alpha
    flags = [f"epoch {i}: {x} vs {y} spikes (p={p:.2g} < {threshold:.3g})" for i, x, y, p in tests if p < threshold]
    return QCResult(not flags, flags, {
        "tests": [{"epoch": i, "count_a": x, "count_b": y, "p_value": p} for i, x, y, p in tests],
        "tests_performed": m,
        "bonferroni_threshold": threshold,
    })
