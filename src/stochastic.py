"""Stochastic adaptive LIF for the E0 noise process.

Adopted 2026-12-15 (``experiments/E0_cell_prior_transfer/noise_process.md``,
v1.0): candidate 1 (CurrentNoise) is the E0b primary noise process, with
tau_n fixed at 5 ms and sigma in pA fitted per cell; candidate 2 (EscapeNoise)
is a pre-registered sensitivity analysis only.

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
    engine: str = "compiled",
) -> SimulationResult:
    """One stochastic realisation of the adaptive LIF under ``noise``.

    engine="compiled" runs the OU recursion and time-stepping loop with numba (fitting
    spec v1.1, A4); engine="python" is the reference implementation. Random numbers are
    drawn by ``rng`` in the same order either way; for CurrentNoise the two engines are
    tested to agree bit for bit.
    """
    if engine not in ("compiled", "python"):
        raise ValueError(f"engine must be 'compiled' or 'python', got {engine!r}")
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
        uniform = None
        escape = (0.0, 1.0)
    elif isinstance(noise, EscapeNoise):
        eta = None
        uniform = rng.random(n)
        escape = (noise.rate0_hz, noise.delta_v)
    else:
        raise TypeError("noise must be CurrentNoise or EscapeNoise")

    if engine == "compiled":
        kernel = _compiled()
        if eta is not None:
            kernel[0](eta, rho)
            drive = current + eta
            dummy = np.empty(0)
        else:
            drive = current
            dummy = uniform
        spikes = kernel[1](drive, v, a, dt_s, p.rest_v, p.resistance_ohm, p.threshold_v, p.reset_v,
                           p.refractory_s, p.adaptation_increment_a, m_decay, a_decay,
                           uniform is not None, dummy, escape[0], escape[1])
        return SimulationResult(v, spikes, a)

    if eta is not None:
        for k in range(1, n):
            eta[k] += rho * eta[k - 1]
        drive = current + eta
    else:
        drive = current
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


_KERNELS = None


def _compiled():
    """numba kernels, compiled on first use (cached on disk next to this module)."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import math
    from numba import njit

    @njit(cache=True)
    def ou(eta, rho):
        for k in range(1, eta.size):
            eta[k] += rho * eta[k - 1]

    @njit(cache=True)
    def loop(drive, v, a, dt_s, rest_v, r_ohm, thr, reset_v, refr, inc, m_decay, a_decay,
             is_escape, uniform, rate0, delta_v):
        n = drive.size
        out = np.empty(n)
        count = 0
        refractory_until = -np.inf
        for k in range(n):
            decayed = a[k] * a_decay
            if k * dt_s < refractory_until:
                v[k + 1] = reset_v
                a[k + 1] = decayed
                continue
            eq = rest_v + r_ohm * (drive[k] - a[k])
            v[k + 1] = eq + (v[k] - eq) * m_decay
            a[k + 1] = decayed
            if is_escape:
                hazard = rate0 * math.exp(min((v[k + 1] - thr) / delta_v, 50.0))
                fired = uniform[k] < -math.expm1(-hazard * dt_s)
            else:
                fired = v[k + 1] >= thr
            if fired:
                t = (k + 1) * dt_s
                out[count] = t
                count += 1
                v[k + 1] = reset_v
                a[k + 1] = decayed + inc
                refractory_until = t + refr
        return out[:count].copy()

    _KERNELS = (ou, loop)
    return _KERNELS
