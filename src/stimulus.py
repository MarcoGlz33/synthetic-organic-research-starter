"""Stimulus layout for Allen Noise 1 / Noise 2 sweeps.

Derived from the injected current alone, never from the response. On the
development cell (E0a) each noise sweep is: a 10 ms test pulse, then three 3 s
noise epochs separated by 5 s gaps, scored over the 19 s from the first noise
epoch's onset (Allen's declared stimulus interval).
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

__all__ = ["current_segments", "NoiseLayout", "noise_layout"]

SCORED_DURATION_S = 19.0


def current_segments(current_a, min_samples: int = 20, tol_a: float = 1e-13) -> List[Tuple[int, int]]:
    """Contiguous stretches of non-zero stimulus current as (start, stop) indices."""
    c = np.asarray(current_a)
    nz = np.flatnonzero(np.abs(c) > tol_a)
    if nz.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(nz) > 1)
    starts = np.r_[nz[0], nz[breaks + 1]]
    stops = np.r_[nz[breaks], nz[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(starts, stops) if b - a >= min_samples]


@dataclass(frozen=True)
class NoiseLayout:
    sampling_rate_hz: float
    test_pulse: Tuple[int, int]
    epochs: Tuple[Tuple[int, int], ...]
    scored_start: int
    scored_stop: int

    def bins(self, bin_s: float = 0.020):
        """Bin edges (sample indices) and a stimulus-segment label per bin.

        Segments: 0, 2, 4 are the noise epochs and 1, 3 the gaps between them.
        """
        n_bins = int(round(SCORED_DURATION_S / bin_s))
        width = int(round(bin_s * self.sampling_rate_hz))
        edges = self.scored_start + np.arange(n_bins + 1) * width
        bounds = sorted({e for ep in self.epochs for e in ep})
        segment = np.searchsorted(np.asarray(bounds[1:-1]), edges[:-1], side="right")
        return edges, segment


def noise_layout(stimulus_a, sampling_rate_hz: float) -> NoiseLayout:
    """Locate test pulse and noise epochs; raise if the layout is not the audited one."""
    fs = sampling_rate_hz
    segs = current_segments(stimulus_a, min_samples=max(2, int(round(1e-3 * fs))))
    pulses = [s for s in segs if (s[1] - s[0]) / fs < 0.1]
    epochs = [s for s in segs if (s[1] - s[0]) / fs > 1.0]
    if len(pulses) != 1 or len(epochs) != 3:
        raise ValueError(f"unexpected stimulus layout: {len(pulses)} pulses, {len(epochs)} long segments")
    for a, b in epochs:
        if abs((b - a) / fs - 3.0) > 2 / fs:
            raise ValueError(f"noise epoch of {(b - a) / fs:.4f} s, expected 3 s")
    start = epochs[0][0]
    stop = start + int(round(SCORED_DURATION_S * fs))
    if epochs[-1][1] > stop or stop > len(stimulus_a):
        raise ValueError("noise epochs do not fit the 19 s scored interval")
    return NoiseLayout(fs, pulses[0], tuple(epochs), start, stop)
