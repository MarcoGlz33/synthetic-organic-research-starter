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
"""
from typing import Union

import numpy as np

__all__ = ["empirical_crps"]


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
