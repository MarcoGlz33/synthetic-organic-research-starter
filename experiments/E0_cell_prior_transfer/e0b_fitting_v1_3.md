# E0b v1.3 B • synthetic validation candidate

The owner authorized synthetic development and a full fresh run on 15 December
2026. This is a separate experimental specification. No biological recordings
or cohort metadata enter the runner. The existing frozen specifications remain
unchanged. Passing a numerical check does not authorize a cohort run.

## Data and separation

Use the generated currents and parameter distributions defined by template
and population in scripts/e0b_synthetic_investigation.py. All new random
keys are derived by CRC32 through seed() in scripts/e0b_v13_validation.py.
Development uses v13-dev. Reserve v13-confirm-01 for the first full run.
No devices, downloads or NWB files are required.

For each of the base, fast and slow populations use 8 independent sources
and 3 independent target identities. Give each group a separate pair of
calibration and prediction currents with fluctuation multipliers 1, 1.25 and
0.8 respectively. Each current is repeated twice. Calibration uses the
first zero, one or two sweeps. Score two new-waveform sweeps. The same target
identity and underlying random draws recur across conditions to permit paired
comparisons. The 27 condition-by-target rows are only nine independent cells.

- Matched uses 5 ms OU, 0.1 mV recording SD and a per-cell reset offset
  drawn from a zero-centered 1 mV Gaussian clipped to ±3 mV.
- Reset shift sets target reset to +8 mV subject to the threshold bound.
- Stress changes target OU time to 8 ms, raises recording SD to 0.15 mV and
  adds 0.2 ms SD jitter to calibration event times. Recording SD is given
  to the filter. True events are used for scoring only. The stressors are
  bundled, so causal attribution requires further controls.

## Inference

The first seven coordinates retain v1.1 support. Add a reset offset uniform
from −10 mV to min(10 mV, threshold gap), strictly below threshold. Reset is
estimated separately per cell without population borrowing. Use every 1 kHz
block mean over a 10 kHz simulated sweep, excluding 1 ms before to 5 ms after
detected spikes. Observed events drive reset, refractoriness and adaptation.
The Gaussian state tracks voltage relative to rest and OU drive in voltage
units. Propagate the full process covariance, including dependence between a
block mean and the end state. At events, apply a 0.25 mV SD Gaussian constraint
to the predicted pre-reset voltage relative to the threshold gap. During
refractory steps voltage is clamped while the noise process keeps evolving.

This is an approximate conditional criterion. It does not integrate over uncertain
event times, non-crossing survival or detection probability. Do not treat the
resulting intervals as calibrated by construction. Do not multiply in the old
simulated spike-count likelihood, which would reuse the calibration events.
Predictions still use the original stochastic LIF, with simulated crossings,
the fitted reset, 1 s lead-in and fresh noise. No observed voltage or event
times initialize the held-out prediction.

Primary OU time remains 5 ms. A separate synthetic-only W sensitivity in
matched and stress conditions estimates log10 OU time under a uniform prior
in log space between 2 and 12 ms for positive budgets. Its posterior draws
also set the prediction OU time. It is excluded from primary arm selection.

## Independent final importance sampling

Use a Laplace proposal at the voltage optimum plus a broader component and
eight conditional Laplace components anchoring adaptation decay at 11–450 ms
on a geometric grid. This covers alternate decay values even if the optimizer
lands on a boundary. Use multivariate t proposals with 8 degrees of freedom.
Two pilot samples (1,024 and 2,048) adapt center and covariance for each arm.
Cap normalized weights at .025 only during pilot adaptation. Freeze the mixture
with 15% mode, 5% broad, 25% anchors and 55% equally split across arm-specific
components. Draw a fresh 16,384 particles from an independent stream. Use the
exact mixture density, treating out-of-support draws as zero weight. Final weights
are never clipped or pooled with pilots. Share draws across the five primary
arms. Reject fits with ESS below 200 and withhold their scores. Do not tune or
retry the reserved validation set. A failed source blocks learning in its group.

Approximate each source's weak-fit marginal in inference coordinates by a
Gaussian with its estimated mean and variance. Use an independent half-normal
hyperprior on population SD with scale one quarter of support width. Integrate
location over its support with a uniform prior and integrate SD by 512-point
log quadrature over 0.00001 to 1 support widths. This approximates an untruncated
normal population likelihood. Match predictive mean and variance including
location uncertainty with a Student-t of 7 degrees of freedom, then truncate
to common support. Report spread and grid boundary mass. This avoids relying
on a single population EM optimum but drops cross-coordinate correlations.

## Controls and interpretation

Use W, S, S−, S+ and S×3 for every budget. Shift gap and increment by plus
or minus twice the inferred mean population SD. At budget zero also simulate
the generator and a shifted generator with the same reset distribution.
These oracle controls use the population law alone. Report raw bin CRPS and
skills against silent B0, source-segment B1 and calibrated target-segment B2
when available. Compare each forecast with its own segment-only Poisson rate.
Use 200 draws, paired simulation noise and common resampling uniforms.

Report per-cell (arm CRPS − W CRPS) / W CRPS and its mean, direct S− versus S,
raw scores, counts and sign changes. Retain undefined relative scores explicitly.
The existing 5% practical comparison is descriptive in this synthetic study.
Check ESS, time-constant error, adaptation and reset recovery, empirical central
90% interval inclusion, source spread, stress sensitivity and optimization flags.
The original smoke guide of roughly one posterior SD for passive parameters
and noise is a diagnostic, not a reason to trim cells. Hold real-data work
if diagnostics, recovery, transfer or mismatch checks remain unresolved.
