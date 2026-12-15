"""Action-potential detection for whole-cell current-clamp voltage traces.

Detection rule (SI units throughout)
------------------------------------
1. Estimate dV/dt with a centred difference spanning ``smoothing_s`` seconds.
   At 200 kHz the one-sample difference has ~10 V/s noise in this recording;
   a 25 us span lowers that to ~2 V/s, so the 20 V/s criterion sits about ten
   noise standard deviations above baseline.
2. A candidate is an upward crossing of ``dvdt_threshold_v_per_s``. 20 V/s
   (= 20 mV/ms) is the conventional threshold criterion also used in Allen
   Cell Types feature extraction.
3. A candidate is a spike only if the voltage peak within ``max_rise_s`` after
   the crossing exceeds ``min_peak_v``.
4. After a spike, detection re-arms only once the voltage has fallen below
   that spike's threshold voltage, so one spike yields one event however
   ragged its upstroke derivative.

Spike times are reported at the threshold crossing, which is the closest
observed analogue of the threshold event in the LIF models of
``src/dynamics.py``. Peak times and voltages are reported too.

This is a deliberately small, transparent detector. It has been checked
against the Allen-published spike counts for the development sweeps, not
against a full feature extractor such as IPFX.
"""
from dataclasses import dataclass

import numpy as np

__all__ = ["SpikeTrain", "smoothed_dvdt", "detect_spikes"]


@dataclass(frozen=True)
class SpikeTrain:
    """Detected spikes. Indices refer to the input voltage array."""

    threshold_index: np.ndarray
    peak_index: np.ndarray
    threshold_v: np.ndarray
    peak_v: np.ndarray
    sampling_rate_hz: float

    @property
    def times_s(self) -> np.ndarray:
        """Threshold-crossing times in seconds from the first sample."""
        return self.threshold_index / self.sampling_rate_hz

    @property
    def peak_times_s(self) -> np.ndarray:
        return self.peak_index / self.sampling_rate_hz

    def __len__(self) -> int:
        return int(self.threshold_index.size)


def smoothed_dvdt(voltage_v, sampling_rate_hz: float, smoothing_s: float = 25e-6) -> np.ndarray:
    """Centred-difference dV/dt in V/s, same length as ``voltage_v``.

    The difference spans ``2 * half`` samples, with ``half`` chosen so the span
    is as close as possible to ``smoothing_s`` (at least 2 samples). Edges use
    the nearest available interior value.
    """
    v = np.asarray(voltage_v, dtype=np.float64)
    if v.ndim != 1 or v.size < 3:
        raise ValueError("voltage_v must be a 1-D trace with at least 3 samples")
    if not sampling_rate_hz > 0:
        raise ValueError(f"sampling_rate_hz must be positive, got {sampling_rate_hz!r}")
    if not smoothing_s > 0:
        raise ValueError(f"smoothing_s must be positive, got {smoothing_s!r}")
    half = max(1, int(round(smoothing_s * sampling_rate_hz / 2)))
    half = min(half, (v.size - 1) // 2)
    out = np.empty_like(v)
    out[half:-half] = (v[2 * half:] - v[:-2 * half]) * sampling_rate_hz / (2 * half)
    out[:half] = out[half]
    out[-half:] = out[-half - 1]
    return out


def detect_spikes(
    voltage_v,
    sampling_rate_hz: float,
    dvdt_threshold_v_per_s: float = 20.0,
    min_peak_v: float = -0.030,
    max_rise_s: float = 2e-3,
    smoothing_s: float = 25e-6,
) -> SpikeTrain:
    """Detect action potentials; see the module docstring for the rule."""
    v = np.asarray(voltage_v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("voltage_v contains non-finite samples")
    if not dvdt_threshold_v_per_s > 0:
        raise ValueError("dvdt_threshold_v_per_s must be positive")
    if not max_rise_s > 0:
        raise ValueError("max_rise_s must be positive")
    dvdt = smoothed_dvdt(v, sampling_rate_hz, smoothing_s)
    above = dvdt >= dvdt_threshold_v_per_s
    candidates = np.flatnonzero(~above[:-1] & above[1:]) + 1
    window = max(1, int(round(max_rise_s * sampling_rate_hz)))

    thresholds, peaks = [], []
    rearm_index = 0
    for c in candidates:
        if c < rearm_index:
            continue
        stop = min(v.size, c + window + 1)
        p = c + int(np.argmax(v[c:stop]))
        if v[p] < min_peak_v:
            continue
        thresholds.append(c)
        peaks.append(p)
        below = np.flatnonzero(v[p:] < v[c])
        rearm_index = p + int(below[0]) if below.size else v.size

    t = np.asarray(thresholds, dtype=np.int64)
    p = np.asarray(peaks, dtype=np.int64)
    return SpikeTrain(t, p, v[t], v[p], float(sampling_rate_hz))
