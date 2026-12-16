# E0b v1.4 robustness study · 15 December 2026

**Keep cohort work on hold.** Estimating the noise timescale worked well for single-timescale current noise. With two simultaneous timescales, only 2 of 18 nominal 90% membrane-time intervals contained the truth. The learned population prior helped before target calibration, but its largest measured mean benefit after calibration was 0.71%.

## Design and integrity

The [locked protocol](e0b_v14_plan.md) used six new synthetic groups, two each with base, fast and slow adaptation. Each supplied eight sources, three targets and two new current waveforms, one for calibration and one for prediction. The audit checked all 66 identities and 12 waveforms against earlier development and validation runs. The four conditions reuse the same 18 targets. Continuous and correlated conditions share the exact held-out events. The 72 cases therefore cannot be treated as independent replicates.

Sources used a single Ornstein–Uhlenbeck (OU) current process with a time constant drawn uniformly from 2.5–11.5 ms. Targets used that same law, a 60/40 variance mixture at 1 and 24 ms, switching between 2 and 16 ms with heavy-tailed innovations, or the single process with correlated measurement error and greater label corruption. Free fits inferred a local OU time within 2–12 ms. Fixed fits used 5 ms. Both used 5 ms before target calibration and learned their own source priors.

## Recovery with two calibration sweeps

W denotes the weak prior. Errors are mean absolute membrane-time errors in ms. Inclusion counts refer to central 90% intervals. Positive forecast gains mean lower 20 ms spike-count CRPS for free W relative to fixed W.

| Condition | Fixed error | Free error | Fixed inclusion | Free inclusion | Forecast gain |
|---|---:|---:|---:|---:|---:|
| Continuous | 2.261 | 0.477 | 6/18 | 16/18 | −0.19% |
| Mixture | 1.778 | 2.760 | 4/18 | 2/18 | −1.88% |
| Switching | 1.566 | 1.367 | 3/18 | 5/18 | +0.17% |
| Correlated | 2.209 | 0.455 | 6/18 | 18/18 | −0.03% |

Free W noise-time error averaged 0.178 ms for continuous and 0.395 ms for correlated measurements. The mixture and switching processes have no single true time. Their median effective fits were 3.98 and 5.22 ms. Median absolute relative errors for adaptation increment and decay were 4.7% and 7.4% for continuous, 24.0% and 60.7% for mixture, 11.2% and 21.2% for switching, and 5.6% and 7.1% for correlated. In the mixture, **none of 18** noise-amplitude intervals contained the truth.

On the 48 sources, estimating noise time reduced membrane-time error from 2.672 to 0.543 ms, resistance error from 14.995 to 4.579 MΩ, noise-amplitude error from 1.208 to 0.172 pA and adaptation-decay error from 32.882 to 9.737 ms.

## Transfer to held-out stimuli

Each entry shows the mean percentage reduction in CRPS for the learned prior S versus W under free OU, with target wins in parentheses. We averaged two prediction sweeps per target before computing each paired percentage, using 200 forecasts per sweep. A missing W score prevents a complete comparison.

| Condition | Zero sweeps | One sweep | Two sweeps |
|---|---:|---:|---:|
| Continuous | +28.78% (18/18) | Incomplete | +0.70% (11/18) |
| Mixture | +28.93% (18/18) | −0.16% (10/18) | +0.22% (9/18) |
| Switching | +29.82% (18/18) | +0.71% (11/18) | −0.34% (6/18) |
| Correlated | +28.78% (18/18) | Incomplete | +0.09% (9/18) |

Before calibration W predicted 86.8 spikes per sweep and S predicted 22.14 against observed means of 19.31–19.64. A prior shifted toward lower excitability also improved on W by 28.01–28.44%, so the large zero-sweep gain alone gives limited evidence for the specific learned prior. The opposite shift increased loss by 0.93–4.31%. Widening S threefold retained a 16.10–17.59% gain.

After two continuous sweeps W and S predicted 19.72 and 19.71 spikes against 19.36 observed. Mean S CRPS was 0.01220 versus 0.01222 for W and 0.01766 for the S rate-only forecast. S skill against B0, B1 and B2 was 38.12%, 33.92% and 31.06%. The summary preserves undefined baseline ratios separately. Percent gains above average individual ratios, which can differ from ratios of means.

## Numerical failures

The full run took 859 seconds. Each calibrated fit used 16,384 final draws with minimum effective sample size (ESS) 200. All 96 source fits passed (minimum 6,250 rounded). Corrected targets passed 720/720 fixed and 718/720 free fits.

Panel 2, target 2 had a silent first calibration sweep. Free W ESS was 97.21 for continuous and 118.40 for correlated. Both failed. The event approximation omits the probability of remaining spike-free, leaving weak constraints on event parameters in silent sweeps. This is a plausible contributor to unstable weights. The run cannot isolate the cause.

The uncorrected correlated control for that identity failed a positive-definiteness check. Its two budgets were unavailable. All 70 returned control fits passed out of 72 planned. No scores were substituted or failures removed.

## Measurement and residual diagnostics

We estimated measurement noise from 10 kHz voltage differences before averaging to 1 kHz. The filter uses estimated block variance and ignores covariance between blocks. The table gives median absolute relative error in block noise SD and raw calibration annotation counts. Residual columns give median lag-one correlation and coefficient of variation of half-second variances across 36 calibration sweeps per condition. These are standardized one-step voltage errors using free W two-sweep estimates up to the first event or 10.02 seconds.

| Condition | SD error | True events | Missed | Extra | Lag one | Variance CV |
|---|---:|---:|---:|---:|---:|---:|
| Continuous | 1.43% | 683 | 23 | 18 | 0.0094 | 0.0591 |
| Mixture | 1.50% | 679 | 22 | 16 | 0.0051 | 0.0620 |
| Switching | 1.37% | 683 | 23 | 24 | 0.0079 | 0.1590 |
| Correlated | 4.57% | 683 | 70 | 62 | 0.1107 | 0.0601 |

Voltage-edge correction recovered all calibration events with zero timing error. The generator's abrupt hard resets make this unusually easy. The detector remains synthetic-only. For continuous W with two sweeps, correction reduced membrane-time error from 1.759 to 0.477 ms and improved paired CRPS by 9.86% (11/18 wins). The correlated control lacks one target, precluding the complete comparison.

Switching increased variance heterogeneity and correlated measurements increased lag-one dependence. The mixture looked close to continuous on both checks despite severe undercoverage. These diagnostics alone cannot establish adequate fit. During review we corrected residual reconstruction to read the separately stored effective times for mixture and switching. Only residuals were regenerated. Fits and predictions were unchanged.

## Next synthetic experiments

1. Compare a two-timescale covariance model and a switching or robust alternative. Test interval inclusion and parameter recovery alongside predictive loss. Validate diagnostics against known mixtures even when lag-one correlation is small.
2. Isolate silent sweeps. Test a likelihood that accounts for time without events, preserve prior variation in weakly constrained directions and test covariance handling under near-singularity.
3. Challenge the detector with less abrupt synthetic resets and model residual measurement correlation. Repeat transfer comparisons on new groups before reconsidering cohort access.

## Reproduction record

The locked plan SHA-256 was a699cd13f59a4615e6a6004c1e604e7f98124cd7cb2b7a69cded937ed55be1ec. Development used v14-dev and 4,096 draws. The single full run used v14-confirm-01. Keep this run closed to tuning.

- [Validation driver](../../scripts/e0b_v14_validation.py) and [model](../../src/e0b_v14.py)
- [Full run](../../results/e0b_v14_full.json) and [development check](../../results/e0b_v14_smoke.json)
- [Audit and summary](../../results/e0b_v14_summary.json) from [summary script](../../scripts/e0b_v14_summary.py)
- [Residuals](../../results/e0b_v14_residuals.json) from [residual script](../../scripts/e0b_v14_residuals.py)
- 38 synthetic tests passed across test_e0b_v1*.py, test_e0b_diagnostics.py and test_synthetic_validation.py. Recording-based tests were excluded.
