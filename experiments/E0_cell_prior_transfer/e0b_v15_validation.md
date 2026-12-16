# E0b v1.5 synthetic validation · 15 December 2026

**The learned prior helped most when the target supplied little information about spiking.** With one deliberately quiet sweep, S reduced mean paired forecast loss by 11.64% versus W. It won on 16 of 18 targets and in all six group averages. Adding a normal second calibration sweep erased the benefit. Keep cohort work on hold. The estimator still reported narrow intervals that missed the true membrane time on 14 of 18 targets with an unfamiliar noise mixture.

## Study and audit

The [locked protocol](e0b_v15_plan.md) used v15-confirm-01 once, after a smaller v15-dev check. It ran in 987 seconds. Six independent groups covered three adaptation families twice each. The audit confirmed 48 new sources, 18 new targets and 12 new input waveforms against earlier synthetic runs. Seven conditions reused the same targets. Continuous, correlated, gradual and quiet share held-out events. Results across those rows are dependent.

Each method learned priors independently. Free used the v1.4 single OU model. Adaptive selected a noise template by calibration likelihood, fitted ramp onsets, included a soft threshold constraint for silent sweeps and sampled weakly identified coordinates from a mixture of priors in all-silent fits. Proposal covariances were regularized. These changes were tested jointly. The study cannot attribute the improvement to any one change.

### Numerical accounting

- All 48 adaptive sources passed (minimum ESS 3,522 rounded). All selected a single OU. Source membrane-time mean absolute error was 0.539 ms with 40/48 central 90% intervals covering truth.
- All 1,260 corrected adaptive target fits passed ESS ≥ 200 (minimum 553 rounded), including all 90 quiet first-sweep fits across five priors. The selected mode optimizer did flag unsuccessful termination twice, for off-grid group 3 cell 0 at two sweeps and correlated group 5 cell 0 at one. Both passed final importance sampling. ESS alone cannot certify the mode or the model.
- Uncorrected controls passed 71/72. The correlated two-sweep W fit for group 0 cell 1 had ESS 1.53. Its complete contrast is withheld.
- The free reference failed positive definiteness on silent source 6 in group 2. This blocked that group's reference targets. Four additional free target jobs failed the covariance check for group 1 cell 0 under mixture, switching, quiet and off-grid. Of 1,010 returned calibrated reference fits, 992 passed. All 18 low-ESS cases occurred at one quiet sweep, including 10 of 14 returned W fits. **No complete 18-target adaptive versus free prediction contrast is available.** Neither missing jobs nor low-ESS rows were replaced.

## Held-out transfer

Positive numbers mean a reduction in 20 ms spike-count CRPS for the source prior S relative to the weak prior W, using the adaptive method. Scores average two new-stimulus sweeps with 200 forecasts each. Percentages average per-target reductions. Raw two-sweep calibration scores are shown to expose scale effects.

| Condition | Zero sweeps | One sweep | Two sweeps | Two-sweep W | Two-sweep S | Observed spikes | Predicted W / S at two |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuous | 21.13% | 0.49% | 0.05% | .0147245 | .0146960 | 23.39 | 22.85 / 22.87 |
| Exact mixture | 22.74% | −79.20% | −0.15% | .0149640 | .0150046 | 23.33 | 23.12 / 23.12 |
| Switching | 22.57% | −61.85% | −163.63% | .0140449 | .0140492 | 23.22 | 23.05 / 23.07 |
| Correlated recording | 21.13% | 0.07% | 0.15% | .0147448 | .0147233 | 23.39 | 22.85 / 22.89 |
| Gradual reset | 21.13% | 0.10% | −0.17% | .0146800 | .0147175 | 23.39 | 22.83 / 22.84 |
| Quiet first sweep | 21.13% | **11.64%** | −0.35% | .0147034 | .0147265 | 23.39 | 22.77 / 22.82 |
| Off-grid mixture | 21.45% | −0.42% | 0.26% | .0162120 | .0161831 | 23.83 | 24.25 / 24.21 |

**Why silence matters.** All 18 quarter-amplitude first sweeps had zero generated and detected events. Their voltages still constrain passive dynamics. Spike-driven adaptation remains largely unidentified. For adaptation increment the median absolute relative error was 231.2% under W and 18.9% under S. Mean predicted counts rose from 19.61 to 21.47 against 23.39 observed. Mean CRPS fell from .018494 to .016595. Median paired gain was 9.26%. Group gains were 15.99%, 16.74%, 17.24%, 8.66%, 0.56% and 10.66%. The widened prior gained 6.63%. The lower-excitability and higher-excitability shifts lost 1.34% and 54.14% respectively. The quiet condition combines weaker input and silence, so it does not isolate their causal contributions.

At zero sweeps W predicted 87.16 spikes and S predicted 24.89. The lower-excitability shift also improved on W by 22.84–24.08% across generators, often beating S. Zero-sweep performance alone gives weak evidence for source-specific information.

**Why the extreme percentages need care.** Group 1 cell 0 produced no held-out spikes in the mixture and switching cases. With two switching sweeps W CRPS was 0.000000395 and S was 0.000012013 for this cell. That ratio alone was about 30.4. The locked overall decline of 163.63% coexists with a median decline of 0.32% and a difference of only 0.00000433 in mean raw CRPS. For one mixture and one switching sweep the same cell produced ratios of 15.25 and 12.17. Median gains were 0.19% and 0.37% respectively. All observations remain in the primary score.

For two continuous sweeps the S rate-only CRPS was .021046. S skill was 35.90% against B1 and 22.04% against B2. B0 skill was undefined on one silent outcome. For one quiet sweep the S rate-only score was .021244, B1 skill was 26.32%, and B0 and B2 each had one undefined comparison. The summary includes every arm, budget, baseline, definedness count and paired score.

## Physical recovery

Two-sweep adaptive W results. Errors are mean absolute membrane-time errors and median absolute relative errors for adaptation. Inclusion counts refer to central 90% intervals out of 18.

| Condition | Chosen noise family | Membrane error (ms) | Membrane inclusion | Noise SD inclusion | Increment error | Decay error |
|---|---|---:|---:|---:|---:|---:|
| Continuous | 18 single | 0.580 | 15 | 18 | 6.0% | 6.6% |
| Exact mixture | 18 mixture | 0.431 | 17 | 17 | 5.9% | 8.6% |
| Switching | 18 switching | 0.380 | 16 | 14 | 4.9% | 7.2% |
| Correlated | 18 single | 0.608 | 14 | 12 | 6.1% | 6.7% |
| Gradual | 18 single | 0.580 | 15 | 18 | 6.0% | 6.6% |
| Quiet | 18 single | 0.564 | 15 | 16 | 10.2% | 10.9% |
| Off-grid | 11 single, 7 mixture | 2.119 | 4 | 4 | 16.1% | 28.5% |

The model knew the candidate 1/24 ms mixture and the 2/16 ms switching schedule in advance. It chose using calibration data only. The 1.6/18 ms stress mixture had a different variance split. Neither candidate represented that process. S also covered just 4/18 membrane times there. Good sampling and apparently reasonable forecasts can coexist with badly biased physical estimates. Uncertainty about covariance choice and residual recording correlation remains unmodeled.

## Detector

The adaptive detector matched all 830 gradual calibration events without extras. Mean absolute timing error was 0.0096 ms. On the 15 identities available to both detectors, the hard-edge detector missed 64 of 652 events and added 15, with 0.500 ms timing error on matches. The ramp detector matched 652/652 with 0.0081 ms error. Against uncorrected labels, adaptive W improved gradual prediction by 7.08% and 12.55% at one and two sweeps, and correlated prediction by 15.72% at one. Linear ramps remain idealized. This detector has no demonstrated applicability to real traces.

## Next synthetic tests

1. Replicate the quiet result with graded calibration currents and varied source mismatch. Track actual event counts, adaptation recovery, paired raw loss and group consistency. Separate low input from absence of events.
2. Fit varying component times and variance fractions, propagate uncertainty, and test on mixtures and switching schedules drawn outside the fitting grid.
3. Predeclare a stable score comparison alongside the original metric, such as paired differences in raw CRPS and the ratio of mean losses. Preserve silent outcomes. Investigate optimizer warnings and correlated measurement errors.

## Record

[Protocol](e0b_v15_plan.md) · [Model](../../src/e0b_v15.py) · [Driver](../../scripts/e0b_v15_validation.py) · [Audit](../../scripts/e0b_v15_summary.py) · [Development](../../results/e0b_v15_smoke.json) · [Full results](../../results/e0b_v15_full.json) · [Summary](../../results/e0b_v15_summary.json)

The audit verified the locked protocol hash, code hashes, fresh inputs and identities, pairing, missing jobs, arm availability and score gates. Running scripts/e0b_v15_summary.py regenerates the summary without fitting. All 46 synthetic regression tests passed. No recording-based tests or cohort access.
