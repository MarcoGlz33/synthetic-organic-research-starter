# E0b v1.3 B • fresh synthetic validation

15 December 2026 • **Keep cohort access closed.** The new estimator converged
and recovered the three adaptation regimes. Matched zero-sweep predictions
improved substantially over the weak prior. After calibration, the benefit was
small and inconsistent. Fixed noise timing failed the altered-noise stress test.

## What was tested

The full run used 24 independent synthetic sources and nine new target
identities in three populations. Each had separate calibration and prediction
currents. The same nine identities recur under matched generation, a +8 mV
reset and altered noise with event jitter. These are paired comparisons on
nine targets, not 27 independent targets. No recording, downloaded stimulus,
cohort metadata or pilot-test cell entered the run.

The first development candidate had four low-ESS fits. The revised proposal
spans the adaptation decay range, separates proposal learning from independent
final sampling, and uses 16,384 final draws. Candidate B passed all 114
primary and 12 sensitivity development checks. The full run used the reserved
v13-confirm-01 namespace once. All six new current waveforms differed from
each other and the six development waveforms. Code digests matched across
development B and confirmation. The run took 254.71 seconds.

| Confirmation check | Result |
|---|---:|
| Primary fits meeting ESS ≥ 200 | 294/294 |
| Minimum primary ESS | 4,509 |
| Largest normalized primary particle weight | 0.117% |
| Free-noise sensitivity fits meeting ESS ≥ 200 | 36/36 |
| Minimum sensitivity ESS | 8,984 |
| Primary mode optimizer warnings | 0 |
| Scored target predictions, including controls | 495 |

Each positive-budget comparison shares one proposal across five primary
arms. The 294 arm fits include 24 sources and 270 calibrated target-arm
fits. They are correlated, not independent convergence trials.

## Does learning from other cells help?

The primary measure below is the mean of the paired percentage reductions
in raw held-out CRPS relative to W. Positive means lower error. The score
is averaged over two prediction sweeps before computing each cell's ratio.
S is the learned prior. S− shifts towards lower excitability. S+ reverses
the shift. S×3 widens the learned prior.

| Generation | Calibration sweeps | S | S− | S+ | S×3 | S wins vs W |
|---|---:|---:|---:|---:|---:|---:|
| Matched | 0 | +28.10% | +26.48% | −11.65% | +15.21% | 9/9 |
| Matched | 1 | −0.71% | −0.14% | −0.66% | −0.24% | 3/9 |
| Matched | 2 | +0.49% | +0.13% | +0.15% | +0.21% | 5/9 |
| Reset +8 mV | 0 | +27.68% | +25.50% | −9.24% | +15.43% | 9/9 |
| Reset +8 mV | 1 | −0.48% | −1.13% | −0.64% | −0.03% | 3/9 |
| Reset +8 mV | 2 | −0.13% | +0.17% | +0.47% | +0.20% | 5/9 |
| Altered noise | 0 | +25.85% | +24.22% | −11.77% | +14.13% | 9/9 |
| Altered noise | 1 | +0.03% | −0.13% | −0.12% | +0.55% | 5/9 |
| Altered noise | 2 | −0.01% | +0.21% | +0.48% | +0.14% | 5/9 |

For matched targets, S's zero-sweep improvements were 27.67%, 28.46% and
28.17% in the base, fast and slow groups. No mean S gain after calibration
approached the 5% practical reference. The following descriptive summaries
average scores, skills and spikes per held-out sweep.

| Matched | W CRPS | S CRPS | S rate-only CRPS | S skill B0 | S skill B1 | S skill B2 | W count | S count | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .021792 | .015809 | .019930 | 29.0% | 20.4% | unavailable | 88.09 | 27.24 | 21.33 |
| 1 | .013423 | .013506 | .019623 | 40.6% | 33.2% | 32.5% | 22.51 | 22.55 | 21.33 |
| 2 | .013329 | .013305 | .019623 | 41.5% | 34.2% | 33.5% | 22.20 | 22.24 | 21.33 |

**Mismatch remains informative but not decisive.** At zero sweeps S− predicted
13.44 spikes and beat W on all nine cells. It also beat S on five, despite
worse mean CRPS (.016483 vs .015809). The true generator prior predicted
22.14 spikes and its shifted counterpart 11.42. The true generator beat the
shifted version on eight of nine cells. The asymmetry of S− and S+ is
consistent with W overpredicting. S beats its own segment-only Poisson
forecast, supporting timing information beyond a coarse rate adjustment.
Neither observation establishes unique biological transfer.

## Recovery and uncertainty

On 24 source cells the mean absolute errors were 0.332 ms for membrane time
constant, 3.11 MΩ for resistance, 0.041 mV for rest, 0.155 pA for noise
amplitude and 0.135 mV for reset. Median absolute relative errors were 5.2%
for adaptation increment and 6.4% for decay. Learned population centers were:

| Population | True increment (pA) | Learned (pA) | True decay (ms) | Learned (ms) |
|---|---:|---:|---:|---:|
| Base | 40 | 42.42 | 50 | 52.16 |
| Fast | 80 | 83.96 | 25 | 25.57 |
| Slow | 20 | 22.83 | 100 | 102.51 |

The estimated population SD for decay in log10 coordinates ranged from
0.035 to 0.166 versus a generating 0.08. Eight cells per group do not
pin down spread reliably. Source central 90% particle intervals covered
truth in 24/24 for membrane time constant, 22/24 for each adaptation
coordinate, and 20/24 for gap and reset. These small-sample diagnostics
do not establish calibrated uncertainty.

| Matched target recovery | τm MAE (ms) | Increment median absolute error | Decay median absolute error |
|---|---:|---:|---:|
| W, 1 sweep | 0.784 | 10.7% | 16.1% |
| S, 1 sweep | 0.645 | 3.0% | 9.2% |
| W, 2 sweeps | 0.419 | 6.5% | 12.4% |
| S, 2 sweeps | 0.352 | 4.4% | 6.0% |

With +8 mV reset and two sweeps, W and S reset MAE were 0.109 and 0.121 mV.
In this regime the fitted reset addressed the earlier fixed-reset sensitivity.
The event approximation still assumes a hard reset, synthetic voltage noise
and access to precise event times. It does not model the probability of
surviving below threshold between observed events.

## The remaining failure

The stress condition combines an 8 ms OU timescale, 0.15 mV recording noise
and 0.2 ms event-time jitter. The primary fit still assumes 5 ms. Compare the
weak arm with its prespecified separate sensitivity that estimates OU time.

| Stress | Fixed τm MAE | Free τm MAE | Fixed τm 90% inclusion | Free τm 90% inclusion | Free vs fixed CRPS gain |
|---|---:|---:|---:|---:|---:|
| 1 sweep | 3.541 ms | 0.861 ms | 0/9 | 8/9 | 1.98% |
| 2 sweeps | 3.001 ms | 0.294 ms | 0/9 | 9/9 | 1.83% |

At two sweeps, estimating OU time also reduced resistance MAE from 17.94
to 3.27 MΩ and median decay error from 27.1% to 4.4%. The OU timescale
itself had 0.147 ms MAE. On matched targets, free-noise W instead worsened
CRPS by 0.26% and 0.43% at one and two sweeps. A numerical pass alone cannot
identify model misspecification. The sensitivity was run for W only. It
does not replace the primary model or establish its effect on S.

## Decision and reproduction

Keep the synthetic-only restriction. The next independent test should cross
OU time, recording noise and timing error separately and compare fixed versus
inferred OU time in all arms, with new seeds, parameter coverage and direct
mismatch controls. Do not optimize toward a desired transfer sign. Preserve
the near-zero effects after calibration as a finding.

The method and seed plan are in e0b_fitting_v1_3.md. Development A, B and
confirmation are saved separately in results/e0b_v13_smoke_a.json,
e0b_v13_smoke.json and e0b_v13_full.json. Use scripts/e0b_v13_summary.py full
and scripts/e0b_v13_audit.py to reproduce the summary and integrity checks
without rerunning the study. The runner refuses to overwrite confirmation.
The summary JSON uses negative signs for lower loss, the opposite convention
to the improvement tables above. Full artifacts retain each sweep, score,
count, prior, parameter error and proposal diagnostics. No cohort release.
