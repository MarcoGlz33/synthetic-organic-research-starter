"""E0b evaluation harness: data loading, sweep selection and baseline scoring.

Built 2026-12-15 and tested only on synthetic data and development cell
469803127. Nothing here has been run on cohort responses.

Safety latch: :func:`load_cell` refuses any specimen listed in the eligibility
lock unless ``allow_cohort_responses=True``. Pass that only once the E0b
protocol, including the noise process, is frozen and recorded in DECISIONS.md.

Conventions follow the frozen decisions:
  * model input is stimulus + bias current (QC rule v1.0, Part 0);
  * calibration sweeps are the first k passing Noise 1 sweeps in recording
    order, prediction sweeps the passing Noise 2 sweeps (eligibility_lock_raw.json);
  * primary score is 20 ms spike-count CRPS over the 19 s interval, reported
    with skill against B0 (always silent), B1 (population segment rate) and
    B2 (target segment rate from the calibration sweeps only).
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from src.nwb1 import read_stimulus, read_sweep
from src.scoring import crps_skill_score, empirical_crps, poisson_crps, segment_constant_rate
from src.spikes import detect_spikes
from src.stimulus import NoiseLayout, noise_layout

__all__ = ["CohortAccessError", "SweepData", "load_cell", "select_sweeps", "binned_counts",
           "score_target", "LEAD_S"]

ROOT = Path(__file__).resolve().parents[1]
RAW_LOCK = ROOT / "experiments/E0_cell_prior_transfer/eligibility_lock_raw.json"
LEAD_S = 1.0  # simulated time before the scored interval, from the model's own steady state
BIN_S = 0.020


class CohortAccessError(PermissionError):
    pass


@dataclass
class SweepData:
    sweep_number: int
    stimulus_name: str
    bias_current_a: float
    layout: NoiseLayout
    total_current_a: np.ndarray  # from scored_start - LEAD_S to scored_stop, at model_rate_hz
    model_rate_hz: float
    counts: Optional[np.ndarray]  # 20 ms spike counts over the scored interval; None if not loaded

    @property
    def lead_steps(self) -> int:
        return int(round(LEAD_S * self.model_rate_hz))


def _cohort_specimens():
    lock = json.loads(RAW_LOCK.read_text(encoding="utf-8"))
    return {int(s) for s in lock["cells"]}


def binned_counts(voltage_v, layout: NoiseLayout, bin_s: float = BIN_S) -> np.ndarray:
    """Spike counts per bin over the scored interval, from threshold-crossing times."""
    spikes = detect_spikes(voltage_v, layout.sampling_rate_hz)
    edges, _ = layout.bins(bin_s)
    return np.histogram(spikes.threshold_index, bins=edges)[0]


def load_cell(path, specimen_id: int, sweeps: Sequence[int], model_rate_hz: float = 10_000.0,
              load_responses: bool = True, allow_cohort_responses: bool = False) -> Dict[int, SweepData]:
    """Load sweeps with stimulus + bias input and, optionally, binned responses."""
    if load_responses and not allow_cohort_responses and int(specimen_id) in _cohort_specimens():
        raise CohortAccessError(
            f"specimen {specimen_id} is an E0 cohort cell; its responses stay closed until the E0b "
            "protocol is frozen (pass allow_cohort_responses=True only then)")
    out = {}
    for n in sweeps:
        if load_responses:
            s = read_sweep(path, n, specimen_id)
            stim, bias, fs, name, voltage = s.current_a, s.bias_current_a, s.sampling_rate_hz, s.stimulus_name, s.voltage_v
        else:
            # Never opens the recorded voltage.
            stim, bias, fs, name = read_stimulus(path, n, specimen_id)
            voltage = None
        factor = int(round(fs / model_rate_hz))
        if abs(fs / factor - model_rate_hz) > 1e-6:
            raise ValueError(f"model rate {model_rate_hz} does not divide {fs}")
        layout = noise_layout(stim, fs)
        lo = layout.scored_start - int(round(LEAD_S * fs))
        if lo < 0:
            raise ValueError("not enough pre-stimulus time for the simulation lead")
        seg = (stim + bias)[lo:layout.scored_stop]
        seg = seg[: seg.size // factor * factor].reshape(-1, factor).mean(1)
        counts = binned_counts(voltage, layout) if load_responses else None
        out[n] = SweepData(n, name, bias, layout, seg, model_rate_hz, counts)
    return out


def select_sweeps(specimen_id: int, budget: int, lock_path: Path = RAW_LOCK):
    """Calibration and prediction sweeps for an eligible cell and budget; raises otherwise."""
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    cell = lock["cells"].get(str(specimen_id))
    if cell is None:
        raise KeyError(f"specimen {specimen_id} is not in the eligibility lock")
    b = cell["budgets"].get(str(budget))
    if b is None or b["status"] != "eligible":
        raise ValueError(f"specimen {specimen_id} is not eligible for budget {budget}")
    return list(b["calibration_sweeps"]), list(b["prediction_sweeps"])


def score_target(forecast, observed, segment, calibration_counts=None, population_rate=None) -> dict:
    """Score one held-out sweep.

    ``forecast`` is either an ensemble of simulated counts, shape (m, n_bins),
    or a per-bin Poisson rate, shape (n_bins,). ``calibration_counts`` (k, n_bins)
    gives B2; ``population_rate`` (n_bins,) gives B1. Returns mean CRPS for the
    method and each baseline that is available, plus skill against each.
    """
    y = np.asarray(observed, dtype=np.float64)
    f = np.asarray(forecast, dtype=np.float64)
    if f.ndim == 2:
        method = empirical_crps(f, y)
    elif f.ndim == 1:
        method = poisson_crps(f, y)
    else:
        raise ValueError("forecast must be an ensemble (m, n_bins) or a rate (n_bins,)")
    refs = {"B0_always_silent": poisson_crps(0.0, y)}
    if population_rate is not None:
        refs["B1_population_rate"] = poisson_crps(np.asarray(population_rate, float), y)
    if calibration_counts is not None and len(calibration_counts):
        refs["B2_target_rate"] = poisson_crps(segment_constant_rate(calibration_counts, segment), y)
    out = {"method_crps": float(method.mean()), "observed_spikes": int(y.sum())}
    for name, r in refs.items():
        out[f"{name}_crps"] = float(r.mean())
        out[f"skill_vs_{name}"] = crps_skill_score(method, r)
    return out
