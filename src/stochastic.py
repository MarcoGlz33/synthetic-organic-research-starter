"""Stochastic adaptive LIF candidates for the E0 noise process. DRAFT (2026-12-15).

The protocol requires the noise process and its units to be fixed before any
cohort fitting. Two standard candidates are implemented here for comparison on
the development cell. Neither is adopted yet: see
``experiments/E0_cell_prior_transfer/noise_process_draft.md``.

Candidate 1, input-current noise (Ornstein-Uhlenbeck):
    I_eff(t) = I(t) + eta(t),  tau_n * d(eta) = -eta dt + sigma * sqrt(2 tau_n) dW
    sigma: stationary SD of eta in amperes; tau_n: correlation time in seconds.
    Spikes on a hard threshold, as in ``src/dynamics.py``.

Candidate 2, escape noise (soft threshold):
    hazard(V) = rate0 * exp((V - threshold_v) / delta_v)
    P(spike in a step) = 1 - exp(-hazard(V) * dt)
    rate0: hazard at threshold in Hz; delta_v: softness in volts.

Both use the integration, reset, refractory and adaptation conventions of
``src.dynamics.simulate_adaptive_lif``; with sigma = 0 (candidate 1) the result
is identical to it. Randomness comes only from the ``rng`` argument.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.dynamics import AdaptiveLIFParameters, SimulationResult, _validated_current

__all__ = ["CurrentNoise", "EscapeNoise", "simulate_stochastic_lif"]


@dataclass(frozen=True)
class CurrentNoise:
    sigma_a: float
    tau_n_s: float = 0.005

    def validate(self):
        if not (np.isfinite(self.sigma_a) and self.sigma_a >= 0):
            raise ValueError(f"sigma_a must be finite and non-negative, got {self.sigma_a!r}")
        if not (np.isfinite(self.tau_n_s) and self.tau_n_s > 0):
            raise ValueError(f"tau_n_s must be positive, got {self.tau_n_s!r}")


@dataclass(frozen=True)
class EscapeNoise:
    delta_v: float
    rate0_hz: float = 1000.0

    def validate(self):
        if not (np.isfinite(self.delta_v) and self.delta_v > 0):
            raise ValueError(f"delta_v must be positive, got {self.delta_v!r}")
        if not (np.isfinite(self.rate0_hz) and self.rate0_hz > 0):
            raise ValueError(f"rate0_hz must be positive, got {self.rate0_hz!r}")


def simulate_stochastic_lif(
    current_a: Sequence[float],
    dt_s: float,
    parameters: AdaptiveLIFParameters,
    noise,
    rng: np.random.Generator,
    initial_v: Optional[float] = None,
) -> SimulationResult:
    """One stochastic realisation of the adaptive LIF under ``noise``."""
    if not isinstance(noise, (CurrentNoise, EscapeNoise)):
        raise TypeError("noise must be CurrentNoise or EscapeNoise")
    parameters.validate()
    noise.validate()
    current = _validated_current(current_a, dt_s)
    n = current.size
    v = np.empty(n + 1)
    a = np.empty(n + 1)
    v[0] = parameters.rest_v if initial_v is None else float(initial_v)
    a[0] = 0.0
    if not np.isfinite(v[0]):
        raise ValueError(f"initial_v must be finite, got {initial_v!r}")

    m_decay = np.exp(-dt_s / parameters.tau_m_s)
    a_decay = np.exp(-dt_s / parameters.tau_a_s)
    p = parameters
    if isinstance(noise, CurrentNoise):
        rho = np.exp(-dt_s / noise.tau_n_s)
        eta = noise.sigma_a * np.sqrt(1 - rho * rho) * rng.standard_normal(n)
        # Stationary start, then the exact OU update.
        eta[0] = noise.sigma_a * rng.standard_normal()
        for k in range(1, n):
            eta[k] += rho * eta[k - 1]
        drive = current + eta
        uniform = None
    elif isinstance(noise, EscapeNoise):
        drive = current
        uniform = rng.random(n)
    else:
        raise TypeError("noise must be CurrentNoise or EscapeNoise")

    spikes = []
    refractory_until = -np.inf
    for k in range(n):
        decayed = a[k] * a_decay
        if k * dt_s < refractory_until:
            v[k + 1] = p.reset_v
            a[k + 1] = decayed
            continue
        eq = p.rest_v + p.resistance_ohm * (drive[k] - a[k])
        v[k + 1] = eq + (v[k] - eq) * m_decay
        a[k + 1] = decayed
        if uniform is None:
            fired = v[k + 1] >= p.threshold_v
        else:
            hazard = noise.rate0_hz * np.exp(min((v[k + 1] - p.threshold_v) / noise.delta_v, 50.0))
            fired = uniform[k] < -np.expm1(-hazard * dt_s)
        if fired:
            t = (k + 1) * dt_s
            spikes.append(t)
            v[k + 1] = p.reset_v
            a[k + 1] = decayed + p.adaptation_increment_a
            refractory_until = t + p.refractory_s
    return SimulationResult(v, np.asarray(spikes, dtype=np.float64), a)
