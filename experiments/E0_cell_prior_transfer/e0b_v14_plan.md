# E0b v1.4 • generated-only robustness protocol

15 December 2026. Owner authorized synthetic development and full validation.
This is a new experimental method, with no change to the frozen noise model
or permission to access cohorts. Do not use the detector on biological traces.

## Independent draws

Use v14-dev for implementation checks and v14-confirm-01 for the first full
run. Generate six independent groups, two each with base, fast and slow
adaptation. For each group draw eight sources, three target identities, a
calibration input and a prediction input. Generate two independent responses
to each current. Keep identities, current pairs and random innovations paired
across perturbations when applicable. The 72 target-condition cases represent
18 independent targets. Use a fresh cell-level uniform reset offset in ±3 mV.
Use the v1.3 population laws with 30% relative increment SD. See
scripts/e0b_v14_validation.py for the deterministic keys.

## Four target generators

1. Continuous. Source and target OU current timescale independently uniform
   on 2.5–11.5 ms. This is also the source condition for all groups.
2. Mixture. Two independent OU currents with timescales 1 and 24 ms, contributing
   60% and 40% of the variance. The total current noise SD stays unchanged.
3. Switching. Change timescale between 2 and 16 ms every half second. Use
   standardized Student t innovations with four degrees of freedom and carry
   state across transitions. Total process variance remains constant in expectation.
4. Correlated recording. Same underlying paths as continuous, but with correlated
   recording noise and greater annotation corruption. The paired held-out counts
   must be identical.

Neither mixture nor switching has a single true timescale. Report only its
effective fitted value. Do not compute timescale error against a fictitious truth.

## Measurements

Generate raw voltages at 10 kHz. Add unknown Gaussian measurement noise with
cell-level raw SD uniform on 0.20–0.69 mV, independent except for lag-one
coefficient 0.65 in the correlated condition. Simulate missed events with
probability 0.03, 0.2 ms Gaussian timing jitter, and Poisson extra annotations
with mean 0.5 per sweep. In the correlated stress case use 0.10, 0.4 ms and
1.5 respectively. These are stress assumptions, not measured detector rates.
Score against untouched events on prediction sweeps only.

Estimate measurement SD from robust lag-one and lag-two voltage differences
and propagate estimated short-lag correlation to the variance of a 10-sample
mean. The filter still ignores covariance between successive block measurement
errors. Treat these as plug-in estimates. Inspect abrupt drops between adjacent
four-sample means to check annotations, recover missing events and correct timing.
Require a drop of max(4 mV, 5 raw SDs) within 1 ms of a label and max(8 mV,
8 raw SDs) otherwise, with 1.8 ms peak separation. This assumes hard resets.
Match detections to generated events within 1 ms for reporting only. Compare
the free W fits with uncorrected labels for continuous and correlated cases.

## Analysis and decision

Primary candidate estimates OU time on log-uniform 2–12 ms support. Reference
fixes 5 ms. Both use the v1.3 B event approximation, priors and independent
final estimation, including the uncertain reset. Learn separate population
priors from complete groups only. At zero target evidence, use 5 ms for both.
Use W, S, S−, S+, S×3 for all 0/1/2 budgets. Share prediction noise and
resampling uniforms. Each fit uses 16,384 final draws. Keep ESS ≥ 200, with
no substitution for failures. Use 200 forecasts per sweep with raw 20 ms
count CRPS, B0/B1/B2 and rate-only controls. Report observed and predicted
counts. The primary measure is mean paired per-cell relative CRPS versus W
within each generator and budget, after averaging two held-out sweeps. Also
compare free against fixed by arm. Do not compute a complete-panel contrast
if any required cell is absent.

Evaluate physical parameter recovery, empirical 90% inclusion, numerical
failures, detector errors and pre-event voltage innovation diagnostics separately.
Inspect residual correlations and half-second variance heterogeneity as
descriptive checks, never exclusion rules. Preserve all failures and withhold
cohort work for unresolved calibration, misspecification or transfer concerns.
The study is exploratory and does not estimate biological performance.
