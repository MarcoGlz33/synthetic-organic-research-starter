"""Deterministic single-compartment forward models for the E0 experiments.

These are deliberately small engineering baselines. They are **not** a
reproduction of the AllenSDK GLIF family: none of Allen's five GLIF levels,
their spike-cut conventions, their threshold-adaptation parameterization or
their optimizer are implemented here.

Unit conventions used throughout this package (SI, no prefixes):

    time            seconds (s)
    voltage         volts (V)
    current         amperes (A)
    resistance      ohms (Ohm)
    capacitance     farads (F)

Integration method
------------------
Both models use exponential Euler on a fixed step ``dt_s``, treating the
injected current and the adaptation current as constant within a step. For the
purely passive case this is the exact solution of the linear ODE at the step
endpoints, which is why :func:`simulate_lif` reproduces the analytic charging
curve to machine precision.

Timing conventions
------------------
``voltage_v`` has ``len(current_a) + 1`` entries: ``voltage_v[0]`` is the
initial condition at t = 0 and ``voltage_v[k]`` is the membrane voltage at
t = k * dt_s. A spike is recorded at the time of the step **endpoint** at which
the threshold comparison succeeds, i.e. at ``(step_index + 1) * dt_s``.
"""
from dataclasses import dataclass, replace
from typing import List, NamedTuple, Optional, Sequence, Union

import numpy as np

from src.scoring import empirical_crps  # noqa: F401  (kept as a public path)

__all__ = [
    "LIFParameters",
    "AdaptiveLIFParameters",
    "SimulationResult",
    "simulate_lif",
    "simulate_adaptive_lif",
    "empirical_crps",
]


@dataclass(frozen=True)
class LIFParameters:
    """Leaky integrate-and-fire parameters in SI units.

    The membrane equation integrated is

        tau_m * dV/dt = rest_v - V + resistance_ohm * I

    with a hard threshold at ``threshold_v``, an instantaneous reset to
    ``reset_v`` and an absolute refractory period of ``refractory_s`` during
    which the voltage is clamped to ``reset_v``.
    """

    tau_m_s: float = 0.02
    resistance_ohm: float = 100e6
    rest_v: float = -0.065
    threshold_v: float = -0.050
    reset_v: float = -0.065
    refractory_s: float = 0.002

    @property
    def capacitance_f(self) -> float:
        """Membrane capacitance implied by tau_m / R, in farads."""
        return self.tau_m_s / self.resistance_ohm

    def validate(self) -> None:
        """Raise :class:`ValueError` with a specific message if unphysical."""
        if not self.tau_m_s > 0:
            raise ValueError(
                f"tau_m_s must be a positive time constant in seconds, got {self.tau_m_s!r}"
            )
        if not self.resistance_ohm > 0:
            raise ValueError(
                f"resistance_ohm must be positive, got {self.resistance_ohm!r}"
            )
        if not self.threshold_v > self.reset_v:
            raise ValueError(
                "threshold_v must exceed reset_v or the model spikes forever; got "
                f"threshold_v={self.threshold_v!r} V, reset_v={self.reset_v!r} V"
            )
        if self.refractory_s < 0:
            raise ValueError(
                f"refractory_s must be non-negative, got {self.refractory_s!r}"
            )
        for name in ("tau_m_s", "resistance_ohm", "rest_v", "threshold_v", "reset_v", "refractory_s"):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class AdaptiveLIFParameters(LIFParameters):
    """LIF plus a decaying spike-triggered outward adaptation current.

    The system integrated is the protocol's compact adaptive candidate

        tau_m * dV/dt = rest_v - V + resistance_ohm * (I - a)
        tau_a * da/dt = -a

    On a threshold crossing the voltage resets to ``reset_v`` and the
    adaptation state is incremented by ``adaptation_increment_a`` amperes.
    Because ``a`` enters with a negative sign, a positive increment is
    inhibitory (it reduces the driving current), which is the intended
    spike-frequency-adaptation direction.

    Setting ``adaptation_increment_a = 0`` with a zero initial adaptation state
    reduces this model exactly to :class:`LIFParameters`; this equivalence is
    asserted in ``tests/test_forward_models.py``.
    """

    tau_a_s: float = 0.1
    adaptation_increment_a: float = 0.0

    def validate(self) -> None:
        super().validate()
        if not self.tau_a_s > 0:
            raise ValueError(
                f"tau_a_s must be a positive time constant in seconds, got {self.tau_a_s!r}"
            )
        if self.adaptation_increment_a < 0:
            raise ValueError(
                "adaptation_increment_a must be non-negative so that adaptation is "
                f"outward, got {self.adaptation_increment_a!r} A"
            )
        if not np.isfinite(self.tau_a_s) or not np.isfinite(self.adaptation_increment_a):
            raise ValueError("Adaptation parameters must be finite")

    def without_adaptation(self) -> "AdaptiveLIFParameters":
        """Return the same parameters with the adaptation increment removed."""
        return replace(self, adaptation_increment_a=0.0)


class SimulationResult(NamedTuple):
    """Output of a forward simulation.

    Attributes
    ----------
    voltage_v:
        Membrane voltage in volts, length ``n_steps + 1`` (see module docstring).
    spike_times_s:
        Threshold-crossing times in seconds, strictly increasing.
    adaptation_a:
        Adaptation current in amperes, same length as ``voltage_v``. Identically
        zero for the basic model.
    """

    voltage_v: np.ndarray
    spike_times_s: np.ndarray
    adaptation_a: np.ndarray


def _validated_current(current_a: Sequence[float], dt_s: float) -> np.ndarray:
    """Coerce an injected-current trace to a finite 1-D float array in amperes."""
    current = np.asarray(current_a, dtype=np.float64)
    if current.ndim != 1:
        raise ValueError(
            f"current_a must be a 1-D trace in amperes, got shape {current.shape}"
        )
    if current.size == 0:
        raise ValueError("current_a must contain at least one sample")
    if not np.isfinite(current).all():
        raise ValueError(
            "current_a contains non-finite samples; define a missing-data policy "
            "before simulating"
        )
    if not dt_s > 0:
        raise ValueError(f"dt_s must be a positive step in seconds, got {dt_s!r}")
    return current


def simulate_adaptive_lif(
    current_a: Sequence[float],
    dt_s: float,
    parameters: AdaptiveLIFParameters = AdaptiveLIFParameters(),
    initial_v: Optional[float] = None,
    initial_adaptation_a: float = 0.0,
) -> SimulationResult:
    """Integrate the adaptive LIF model on a fixed step.

    Parameters
    ----------
    current_a:
        Injected current per step, in amperes.
    dt_s:
        Integration step in seconds. This is an integration choice and need not
        equal the acquisition sampling interval.
    parameters:
        Model parameters; validated before integration.
    initial_v:
        Initial membrane voltage in volts. Defaults to ``parameters.rest_v``.
        Supplying a recorded prestimulus voltage here consumes target evidence
        and must be declared by the caller.
    initial_adaptation_a:
        Initial adaptation current in amperes, default 0.

    Notes
    -----
    The adaptation state keeps decaying during the refractory clamp, so a
    refractory period does not freeze adaptation recovery.
    """
    parameters.validate()
    current = _validated_current(current_a, dt_s)
    if not np.isfinite(initial_adaptation_a):
        raise ValueError(
            f"initial_adaptation_a must be finite, got {initial_adaptation_a!r}"
        )

    n_steps = current.size
    voltage = np.empty(n_steps + 1, dtype=np.float64)
    adaptation = np.empty(n_steps + 1, dtype=np.float64)
    voltage[0] = parameters.rest_v if initial_v is None else float(initial_v)
    adaptation[0] = float(initial_adaptation_a)
    if not np.isfinite(voltage[0]):
        raise ValueError(f"initial_v must be finite, got {initial_v!r}")

    membrane_decay = np.exp(-dt_s / parameters.tau_m_s)
    adaptation_decay = np.exp(-dt_s / parameters.tau_a_s)
    rest_v = parameters.rest_v
    resistance_ohm = parameters.resistance_ohm
    threshold_v = parameters.threshold_v
    reset_v = parameters.reset_v
    refractory_s = parameters.refractory_s
    increment_a = parameters.adaptation_increment_a

    spike_times: List[float] = []
    refractory_until_s = -np.inf

    for step in range(n_steps):
        decayed_adaptation = adaptation[step] * adaptation_decay
        if step * dt_s < refractory_until_s:
            voltage[step + 1] = reset_v
            adaptation[step + 1] = decayed_adaptation
            continue
        equilibrium_v = rest_v + resistance_ohm * (current[step] - adaptation[step])
        voltage[step + 1] = equilibrium_v + (voltage[step] - equilibrium_v) * membrane_decay
        adaptation[step + 1] = decayed_adaptation
        if voltage[step + 1] >= threshold_v:
            spike_time_s = (step + 1) * dt_s
            spike_times.append(spike_time_s)
            voltage[step + 1] = reset_v
            adaptation[step + 1] = decayed_adaptation + increment_a
            refractory_until_s = spike_time_s + refractory_s

    return SimulationResult(voltage, np.asarray(spike_times, dtype=np.float64), adaptation)


def simulate_lif(
    current_a: Sequence[float],
    dt_s: float,
    p: Union[LIFParameters, AdaptiveLIFParameters] = LIFParameters(),
    initial_v: Optional[float] = None,
):
    """Integrate the basic LIF model.

    Returns ``(voltage_v, spike_times_s)``. This is the original Phase-0 public
    signature and is retained for the existing integrity tests; it delegates to
    :func:`simulate_adaptive_lif` with the adaptation state pinned to zero,
    which is numerically identical to a dedicated passive implementation.
    """
    if isinstance(p, AdaptiveLIFParameters):
        parameters = p.without_adaptation()
    else:
        parameters = AdaptiveLIFParameters(
            tau_m_s=p.tau_m_s,
            resistance_ohm=p.resistance_ohm,
            rest_v=p.rest_v,
            threshold_v=p.threshold_v,
            reset_v=p.reset_v,
            refractory_s=p.refractory_s,
            adaptation_increment_a=0.0,
        )
    result = simulate_adaptive_lif(
        current_a, dt_s, parameters, initial_v=initial_v, initial_adaptation_a=0.0
    )
    return result.voltage_v, result.spike_times_s
