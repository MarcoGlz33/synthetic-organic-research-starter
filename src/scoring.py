"""Proper scoring rules for probabilistic predictions.

Reconstructed on 2026-12-15. The original ``src/scoring.py`` from the E0a pass
was lost before the project moved from macOS to Windows. This version is
rebuilt from the public contract ``src/dynamics.py`` re-exports and from the
expectations in ``tests/test_integrity.py``. It is not a byte-for-byte
recovery of the original.

Conventions
-----------
Ensemble members (samples from a predictive distribution) lie along the
**first** axis of ``samples``, so ``samples[k]`` is the k-th simulated
realization. ``observed`` is broadcast against ``samples[0]``. For example,
``samples`` of shape ``(m, n)`` scores ``n`` observations with ``m`` members
each. The test ``empirical_crps([[2., 4.]], [1., 7.]) == [1., 3.]`` fixes this
convention: one member, two observations.

Baselines (DECISIONS.md, 2026-12-15)
------------------------------------
Spike-count CRPS stays the primary metric, but sparse firing makes raw values
hard to read, so every method is also reported relative to reference
forecasts. :func:`poisson_crps` scores those references exactly: a constant
rate per stimulus segment, or rate zero for the "always silent" forecast.
:func:`crps_skill_score` turns a pair of scores into a skill score.
"""
from typing import Union

import numpy as np
from scipy.stats import poisson

__all__ = ["empirical_crps", "poisson_crps", "crps_skill_score", "segment_constant_rate"]


def empirical_crps(samples, observed) -> Union[np.floating, np.ndarray]:
    """Continuous ranked probability score of an empirical ensemble.

    Uses the energy form for the empirical distribution of ``m`` samples

        CRPS = mean_i |x_i - y| - 0.5 * mean_{i,j} |x_i - x_j|

    The pairwise term uses the sorted-sample identity

        mean_{i,j} |x_i - x_j| = (2 / m^2) * sum_k (2k - m + 1) x_(k)

    with 0-based ranks ``k``. That needs O(m log m) time and no m-by-m array.
    Lower is better. The score has the units of the observation and is zero
    only when every sample equals the observation.

    Parameters
    ----------
    samples:
        Array of shape ``(m, ...)`` with ``m >= 1`` finite ensemble members.
    observed:
        Array broadcastable to ``samples.shape[1:]``, finite.

    Returns
    -------
    A NumPy scalar for a single ensemble and observation, otherwise an array
    with the broadcast shape of ``samples.shape[1:]`` and ``observed``.
    """
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(observed, dtype=np.float64)
    if x.ndim == 0:
        raise ValueError("samples must have an ensemble axis (the first axis)")
    m = x.shape[0]
    if m == 0:
        raise ValueError("samples must contain at least one ensemble member")
    if not np.isfinite(x).all():
        raise ValueError("samples contain non-finite values")
    if not np.isfinite(y).all():
        raise ValueError("observed contains non-finite values")

    accuracy = np.abs(x - y).mean(axis=0)

    ranks = np.arange(m, dtype=np.float64).reshape((m,) + (1,) * (x.ndim - 1))
    weights = 2.0 * ranks - m + 1.0
    spread = (2.0 / m**2) * (np.sort(x, axis=0) * weights).sum(axis=0)

    return accuracy - 0.5 * spread


def poisson_crps(rate, observed) -> Union[np.floating, np.ndarray]:
    """Exact CRPS of a Poisson forecast for non-negative integer counts.

    For an integer-valued forecast with CDF ``F`` the CRPS is

        CRPS = sum_{k >= 0} (F(k) - 1[k >= y])^2

    The sum is truncated once ``F`` is within 1e-15 of one for every rate, so
    the truncation error is negligible. ``rate = 0`` is the point mass at zero,
    whose CRPS equals the observed count: the "always silent" baseline.

    Parameters
    ----------
    rate:
        Expected count per bin, finite and non-negative.
    observed:
        Observed counts, non-negative integers. Broadcast against ``rate``.
    """
    lam = np.asarray(rate, dtype=np.float64)
    y = np.asarray(observed, dtype=np.float64)
    if not np.isfinite(lam).all() or (lam < 0).any():
        raise ValueError("rate must be finite and non-negative")
    if not np.isfinite(y).all() or (y < 0).any() or (y != np.round(y)).any():
        raise ValueError("observed must contain non-negative integer counts")
    lam, y = np.broadcast_arrays(lam, y)
    if lam.size == 0:
        return np.zeros(lam.shape)
    k_max = int(max(y.max(), poisson.ppf(1 - 1e-15, max(lam.max(), 1e-12)))) + 1
    k = np.arange(k_max + 1, dtype=np.float64).reshape((-1,) + (1,) * lam.ndim)
    cdf = poisson.cdf(k, lam)
    step = (k >= y).astype(np.float64)
    return ((cdf - step) ** 2).sum(axis=0)


def crps_skill_score(method_crps, reference_crps) -> float:
    """Skill relative to a reference forecast: ``1 - mean(method) / mean(reference)``.

    Positive values mean the method beats the reference, zero means a tie and
    negative values mean it is worse. Both arguments are per-bin scores over
    the same bins. Returns NaN when the reference mean is zero, which happens
    only if the reference was perfect, for example "always silent" on a
    target with no spikes.
    """
    m = np.asarray(method_crps, dtype=np.float64)
    r = np.asarray(reference_crps, dtype=np.float64)
    if m.shape != r.shape:
        raise ValueError(f"score shapes differ: {m.shape} vs {r.shape}")
    if m.size == 0:
        raise ValueError("no scores to compare")
    ref = r.mean()
    return float("nan") if ref == 0 else float(1.0 - m.mean() / ref)


def segment_constant_rate(counts, segment_of_bin) -> np.ndarray:
    """Per-bin rate equal to the mean count in each bin's stimulus segment.

    ``counts`` has shape ``(n_sweeps, n_bins)`` or ``(n_bins,)``: the evidence
    the baseline is allowed to use (source cells, or the target's own
    calibration sweeps, never its held-out sweep). ``segment_of_bin`` gives
    each bin's segment label, fixed by the stimulus layout before outcomes are
    seen. Returns one rate per bin.
    """
    c = np.atleast_2d(np.asarray(counts, dtype=np.float64))
    seg = np.asarray(segment_of_bin)
    if c.shape[1] != seg.size:
        raise ValueError("segment_of_bin must label every bin")
    mean_per_bin = c.mean(axis=0)
    rate = np.empty(seg.size)
    for label in np.unique(seg):
        sel = seg == label
        rate[sel] = mean_per_bin[sel].mean()
    return rate
