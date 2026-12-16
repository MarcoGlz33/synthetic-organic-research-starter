# E0b v1.3 • independent noise stress test

**The fixed noise timescale explains most of the recovery failure under the tested perturbations.**
Estimating it reduced two-sweep membrane time-constant error from 3.17 to
0.67 ms when noise actually had an 8 ms timescale. Prediction improved by
about 2%. This is evidence for carrying the free-timescale candidate forward
in synthetic testing. The adopted 5 ms model remains unchanged.

## Integrity and scope

The first v13-factorial-01 run took 629.5 s. The audit verified six new
generated currents and 33 new identities, disjoint from development and the
previous confirmation. All 48 source fits and 1,440 calibrated target-arm fits
passed ESS ≥ 200. Minimum ESS was 3,162. The highest individual weight was
0.172%. No group was blocked. Numerical convergence does not establish a
correct likelihood.

There were 24 sources and nine targets, not 1,488 independent cells. For
each target, cross 5 and 8 ms OU time, 0.10 and 0.15 mV recording noise SD,
and 0 and 0.20 ms event jitter. Reuse the same innovations and cells for
paired comparisons. The filter knows recording SD. Jitter affects calibration
events, including the target baseline. The held-out counts use true events.
The fixed and free models learn separate priors on the seven shared coordinates.
Neither transfers the additional noise coordinate. At zero calibration both
predict with 5 ms. Recording perturbations have no zero-sweep effect.

## Recovery and interval inclusion

W denotes the weak prior, S the source prior. Free means the OU timescale was
estimated locally on 2–12 ms log-uniform support. Errors are mean absolute
errors in membrane time constant. Each interval inclusion count below covers
nine identities under four recording conditions. The 36 comparisons are paired
and should not be treated as independent coverage trials.

| True noise | Sweeps | W fixed | W free | W fixed 90% inclusion | W free 90% inclusion | S fixed | S free |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 ms | 1 | 0.67 ms | 0.74 ms | 33/36 | 32/36 | 0.61 ms | 0.66 ms |
| 5 ms | 2 | 0.56 ms | 0.59 ms | 36/36 | 34/36 | 0.52 ms | 0.54 ms |
| 8 ms | 1 | 2.86 ms | 0.79 ms | 12/36 | 32/36 | 2.50 ms | 0.70 ms |
| 8 ms | 2 | 3.17 ms | 0.67 ms | 2/36 | 32/36 | 2.87 ms | 0.62 ms |

For two sweeps under W, these are the paired changes in membrane time-constant
MAE when moving each factor from reference to perturbed, averaged over the
other two factors. Positive values indicate worse recovery.

| Change | Fixed model | Free model |
|---|---:|---:|
| Noise time 5 → 8 ms | +2.611 ms | +0.082 ms |
| Recording SD 0.10 → 0.15 mV | +0.036 ms | +0.033 ms |
| Calibration jitter 0 → 0.20 ms | +0.001 ms | +0.006 ms |

At 8 ms and two sweeps, free W estimated the noise timescale itself within
0.20 ms on average. Resistance MAE dropped from 19.75 to 6.80 MΩ and
adaptation decay MAE from 49.16 to 6.87 ms. S with estimated noise reduced
the latter further to 2.47 ms. At true 5 ms the fixed model retained a
small membrane time-constant accuracy advantage.

## Held-out prediction

Paired mean percentage CRPS reduction from estimating noise instead of fixing
it, within each arm. Average per-cell relative changes over the four recording
conditions. Positive means lower error. S− reduces excitability, S+ increases it
and S×3 widens the learned prior.

| True noise | Sweeps | W | S | S− | S+ | S×3 |
|---|---:|---:|---:|---:|---:|---:|
| 5 ms | 1 | +0.02% | −0.24% | −0.20% | −0.04% | +0.18% |
| 5 ms | 2 | +0.14% | +0.09% | −0.06% | −0.35% | +0.29% |
| 8 ms | 1 | +2.26% | +2.48% | +1.84% | +2.43% | +2.21% |
| 8 ms | 2 | +2.15% | +1.99% | +1.93% | +1.58% | +1.85% |

At 8 ms the average within-identity prediction contrast favored free noise
on 9/9 targets after one sweep and 7/9 after two for both W and S. The
improvement remains below the project's 5% practical reference. At 5 ms
effects were small and mixed.

## Source transfer and the mismatch control

With no calibration, fixed S improved paired CRPS over W by 21.10% at 5 ms
and 19.67% at 8 ms. It beat W on all nine targets in both cases. S− improved
by 19.18% and 17.50% and beat S on three of nine in each. S+ did worse than
W by 6.22% and 6.49%. W predicted 82.99 spikes per sweep, S 25.55 and S−
13.51, compared with 25.72 observed at 5 ms and 26.33 at 8 ms. At 5 ms the
mean S score was 0.01992 against its own rate-only 0.02378, with 14.72%
mean skill over the population-rate baseline. The large W contrast combines
a correction in average firing with stimulus-specific prediction.

After calibration, free S versus free W changed paired CRPS by −0.31% and
−0.04% improvement at 5 ms and +0.19% and +0.22% at 8 ms for one and two
sweeps respectively. No substantial calibrated transfer advantage appeared.
At two sweeps and 8 ms, free W predicted 26.25 and free S 26.18 spikes per
sweep against 26.33 observed. Parameter recovery and predictive transfer
answer different questions.

## Decision

Keep the cohort closed. The noise failure has a supported explanation within
this generator. The next scientific decision is whether to propose a versioned
noise amendment. Before adoption, validate on continuously varying and
out-of-family noise, unknown recording noise, event detection errors and
additional independent source groups. The event-conditioned criterion still
omits explicit no-crossing survival probabilities. The small differences after
calibration are results to preserve, not a reason to tune for a favorable sign.

The plan is e0b_v13_factorial_plan.md. The raw outputs include each cell,
sweep, count, baseline, weight diagnostic and interval rank. Run
`scripts/e0b_v13_factorial_summary.py` to repeat integrity checks and regenerate
`results/e0b_v13_factorial_summary.json` from `results/e0b_v13_factorial.json`.
JSON relative changes use negative values for lower loss. The tables above
report positive improvements. Do not rerun the fit over the original artifact.
