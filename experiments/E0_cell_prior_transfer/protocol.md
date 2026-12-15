# E0 v2 — source priors under sparse calibration and changing responses

## Research target

Estimate the change in new-waveform predictive error at a fixed amount of target evidence when a source-only hierarchical prior replaces a weak prior. Examine negative transfer under source mismatch. Prediction, not unique biological mechanism recovery, is the primary claim.

## Data and development exposure

The adapter-development specimen is **469803127**, donor **418778114**, mouse **VISpm5**. File ID **491201641**, SHA256 `c366e6450723018e09e457f70d85bae10f7751140c91ad29b1d801d9b40e2eb8`, NWB-1.0.5, 200 kHz, current in A and voltage in V. Noise 1 sweeps: **55, 57, 59, 61**; Noise 2: **56, 58, 60**. All seven have now been inspected and are development evidence. None can support a new confirmatory claim.

Within each noise family, the inspected input arrays are byte-identical after conversion. A simple 0 V crossing count yields 38/18/16/9 events across Noise 1 repeats and 23/16/14 for Noise 2. These are QC observations, not a validated spike detector or proof of biological drift. The variability forbids assuming exchangeable stationary repeats without checking acquisition quality, baseline state and response stability.

For the pilot transfer cohort, `cohort_candidates.json` contains **16 Scnn1a-Tg3, VISp4 cells from 16 donors**, with actual sweep IDs. `split_manifest.json` assigns 8 source, 4 development and 4 pilot test donors by a fixed hash of donor ID. This restricts the biological claim to that population; it does not establish all-cell transfer. Four target donors give only an exploratory result.

**QC and eligibility are frozen (rule v1.0, 15 December 2026; see `qc_rule.md` and `eligibility_lock.json`).** Model input is stimulus + bias current. Pilot-test cell 320207387 is ineligible, so the pilot test has 3 cells; development cell 313861828 is ineligible for the 2-sweep budget, because sweeps 38 and 40 have no recorded bias current (raw stage, `eligibility_lock_raw.json`). The cohort's raw files are downloaded (15 of 16, hashed), but no response waveform has been examined. Its file metadata and sizes are in `evidence/cohort_file_sizes.json` (total 1,020,626,196 bytes). Splits remain provisional until protocol/QC eligibility and the download envelope are resolved. Exclusion rules must be declared without predictive performance; lock the resulting IDs and hash before fitting. Do not fill an excluded slot by looking for a cell that produces a larger effect.

Specimen **464212183** is an exposure-aware reference only: it occurs in the neuralgbi author extraction script. Quarantine historical target model configurations and all existing target-fitted parameters.

## Two steps, two distinct claims

**E0a: engineering replication.** Run a basic LIF/GLIF against development-only stimuli with explicit observation conventions. Validate the adapter, units, stimulus alignment, reset/spike-cut behavior and numerical convergence. The included synthetic smoke example checks forward/inverse wiring only; it is not a successful organic decoder.

**E0b: scientific transfer pilot.** After locking eligibility/splits, fit source hyperparameters and compare target-calibration curves. Fitting is specified in `e0b_fitting_spec.md` v1.1 (v1.0 adopted and amended to v1.1 on 2026-12-15). Do not reuse development-cell predictions as the final result.

## Proposed equations and parameterization

For a compact adaptive candidate:

\[
\tau_m\dot V=E_L-V+R(I-a),\qquad \tau_a\dot a=-a.
\]

When V crosses threshold, record a spike, reset V and increment a by A. Specify refractory behavior and any process noise separately. This is a deliberately simplified candidate; it is not an undocumented reimplementation of all five Allen GLIF classes.

Initial broad *engineering* search support, to be narrowed only using source/development evidence:

| Parameter | Provisional support | Handling |
|---|---|---|
| Membrane time constant | 3–80 ms | Log scale |
| Resistance | 20–1,000 MΩ | Log scale; capacitance derived as tau/R |
| Resting voltage | −90 to −45 mV | Source/development constraints |
| Threshold above rest | 5–45 mV | Enforce positive gap |
| Reset relative to rest | −10 to +10 mV | Require reset below threshold |
| Adaptation time constant | 10–500 ms | Log scale; absent in basic model |
| Adaptation increment | 0–300 pA | Nonnegative outward adaptation current |
| Noise parameter | σ, SD of Ornstein–Uhlenbeck input-current noise (τn = 5 ms), 0–200 pA (adopted 2026-12-15, `noise_process.md` v1.0) | In amperes, not a voltage-noise SD or diffusion coefficient; drift D0 primary, D1 sensitivity |

These ranges are proposals, not validated biological population distributions. Published target configurations cannot determine them. Begin with fewer varying parameters if sensitivity analysis shows an uninformative direction.

The initial weak prior and source-derived prior must share admissible support. Learn source hyperparameters with shrinkage/uncertainty; do not mistake dispersion of noisy point fits for the true population distribution or double-count target evidence. Add a deliberately mismatched source-prior condition and a widened-prior fallback.

## Observation and preprocessing contract

Read full sweeps in SI units, retain the original timebase, and use documented epoch indices to separate the test pulse and experimental interval. In the inspected file, the experiment epoch begins at sample 150,000 but includes more than the nominal 19-second noise protocol. Score the declared stimulus interval, not the entire baseline-padded sweep. Keep time origins explicit.

If downsampling, apply a declared anti-alias filter and validate its effect on development spike timing. Detect spikes at original resolution before binning; validate the detector against documented features or another trusted extractor. The included 0 V count is QC only. Use matched masking around observed and model spike/reset intervals for subthreshold metrics, and report how much data is masked.

A model's integration step is not automatically the acquisition sampling rate. Preserve the physical meaning of spike-cut/refractory durations when changing resolution. Compare half-step and base-step solutions before attributing an error to biology.

Default prediction consumes known test current, not test voltage/spikes. If a method uses a prestimulus target voltage to initialize state, count that as additional target evidence and report a separate initialized condition. The zero-calibration arm gets no target-voltage initialization.

## Baselines and allowed evidence

Required: population-prior predictor; local basic and adaptive mechanistic fits; regularized current/history GLM with autonomous prediction; hierarchical GLM; weak-prior inference matched to the source-prior method. Add a reduced GBI/ACE comparison once computationally feasible. If its task, simulator or simulation budget differs, label that limitation instead of presenting it as a reproduction.

Target budgets: zero, one and two Noise 1 sweeps initially, selected chronologically without observing held-out performance. Additional repeats are optional development sensitivity work, not extra evidence silently given to one arm. Noise 2 outcomes remain withheld for each evaluation target. Fit preprocessing only within the allowed evidence.

## Outcomes and decision rules

Primary proposed metric: predictive spike-count CRPS in 20 ms bins within the fixed stimulus interval, averaged within each cell and then across independent target cells. Report firing-rate and constant-rate controls. Preserve this choice unless a development-only pilot establishes a clear problem; record any change before final evaluation.

**Baselines (fixed 2026-12-15, after E0a; see DECISIONS.md).** The E0a pilot found sparse firing: 96–99% of bins are empty, so raw CRPS differences are small. The metric is kept, and every method is reported alongside three reference forecasts, each scored exactly as a Poisson forecast (`src/scoring.poisson_crps`):

| Baseline | Forecast per bin | Evidence it may use |
|---|---|---|
| B0 always silent | Point mass at zero | None |
| B1 population rate | Poisson, mean count per stimulus segment over source cells | Source cells only; the zero-calibration reference |
| B2 target rate | Poisson, mean count per stimulus segment over the target's calibration sweeps | Exactly the calibration sweeps the method receives at that budget (1 or 2 Noise 1 sweeps) |

Stimulus segments are the three noise epochs and the two gaps between them. They are fixed by the stimulus layout, not by responses (`src/scoring.segment_constant_rate`). For each method and budget, report raw CRPS and the skill score 1 − CRPS/CRPS_ref (`src/scoring.crps_skill_score`) against every baseline available at that budget. The comparison that matters for each arm is the matched-evidence baseline: B1 at zero calibration, B2 otherwise. A method that does not beat it has shown no stimulus-specific predictive value. The primary transfer comparison (source prior against weak prior at equal target evidence) is unchanged and still uses raw CRPS. A skill score is undefined (NaN) when its reference is perfect, for example B0 on a target with no spikes; report such cells, never drop them.

Secondary: timing distance at a fixed tolerance, masked subthreshold RMSE, predictive coverage/sharpness, error versus calibration seconds/trials, compute, and failure rates. Use repeat-aware or state-aware prediction if stationarity is unsupported. A broad interval does not compensate for poor proper scores.

Evaluate ambiguity and calibration under synthetic known truth, plus an intentionally omitted mechanism. On organic data, parameters are unknown: evaluate predictions and prior sensitivity, not “true parameter recovery.”

Freeze a practical improvement threshold after development. A suggested starting value is 5% relative CRPS improvement, subject to observed score scale and repeat variability. Report paired per-cell effects and donor-level uncertainty. An exploratory four-target result does not establish generalization; expand replication only if its effect and failure analysis justify the cost.

Stop/redirection: input/response alignment fails; prior gains require leaked target fits; hierarchical/simple baselines match the proposed method; confidence does not warn of serious mismatch; or response instability defeats the fixed-state model. Each yields a specific engineering fix or negative scientific finding, rather than an automatic larger network.
