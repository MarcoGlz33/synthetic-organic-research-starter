# E0b v1.6 synthetic validation · 15 December 2026

**The learned prior helped most after weak calibration.** One quarter-strength sweep produced an 8.76% reduction in average forecast loss. Half strength produced 13.08%. Both gains held in all six independent groups. After a normal second sweep both fell below 0.3%. The experiment leaves open how much of this effect is due to silence itself.

**Keep cohort work closed.** Flexible covariance estimation reduced membrane-time error on unfamiliar mixtures and changing noise, while several noise parameters still have unreliable intervals.

![Forecast gain by input strength and membrane-time coverage](../../results/e0b_v16_validation.png)

## What was tested

The [locked protocol](e0b_v16_plan.md) used six fresh groups, two for each adaptation family. Each supplied eight source cells, three targets, one calibration waveform and a different prediction waveform. The audit verified 66 fresh identities and 12 fresh base inputs. All 13 conditions reuse the same 18 targets. Each forecast used 200 simulations per held-out sweep and 20 ms spike counts. Two held-out scores were averaged within target before comparison.

W is the weak prior. S is learned from the eight source cells in the same group. **Raw gain** is mean W loss minus mean S loss, measured by the continuous ranked probability score (CRPS). Percentage gain divides the raw gain by mean W loss. Positive values favor S. The original average of individual percentages remains a sensitivity check because small individual denominators could dominate it in v1.5. No observations were dropped.

## Information scarcity

The second sweep always used full input. The repeat at 75% used independent response and measurement noise. The shortened full-input sweep ended at 18.22 seconds with ten bins of the last segment observed. The time-matched rate baseline used only observed exposure. Held-out counts were identical across these rows, averaging 26.94 spikes per sweep.

| First input | Silent / 18 | Median spikes | W loss | S loss | Raw gain | Gain | S wins / 18 | Gain after second sweep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 18 | 0 | .0208745 | .0190467 | .0018278 | 8.76% | 15 | 0.03% |
| 50% | 17 | 0 | .0213896 | .0185911 | .0027985 | 13.08% | 18 | 0.27% |
| 75% | 1 | 7 | .0171992 | .0169210 | .0002782 | 1.62% | 13 | −0.06% |
| 75% repeat | 1 | 8 | .0168717 | .0167873 | .0000844 | 0.50% | 9 | −0.46% |
| 100% | 0 | 25 | .0168747 | .0168577 | .0000170 | 0.10% | 9 | 0.09% |
| Shortened 100% | 1 | 4 | .0172892 | .0170604 | .0002288 | 1.32% | 12 | 0.25% |

For quarter input, leaving out each group in turn gave raw gains of .001377–.002054. For half input the range was .002202–.002986. The previous mean of per-cell gains was 9.31% at quarter strength and 12.60% at half strength. These agree on direction with the new measure. Without any calibration, S reduced mean loss by 20.68% for these held-out events. W and S respectively predicted 87.78 and 25.80 spikes.

**What changed with the prior?** At quarter input, mean predicted spikes rose from 20.64 to 26.43 and the median absolute relative error of the adaptation increment fell from 292.6% to 10.7%. At half input, counts rose from 13.97 to 24.73 and the error fell from 262.4% to 10.4%. Silence leaves the spike-triggered increment largely determined by the prior. After two normal sweeps W already estimated it to 5.1% median error and S gave 7.2%. These effects depend on the synthetic source and target populations sharing the same law.

| Prior gain versus W | Before calibration | 25% first sweep | 50% first sweep | Two normal sweeps |
|---|---:|---:|---:|---:|
| Learned S | 20.68% | 8.76% | 13.08% | 0.09% |
| Lower excitability S− | 13.20% | −5.10% | 0.11% | −0.21% |
| Higher excitability S+ | −0.74% | −26.04% | 5.37% | 0.23% |
| Threefold width S×3 | 16.09% | 5.86% | 9.22% | −0.19% |

At quarter strength S improved mean loss by 32.85% against silent B0, 23.45% against population rate B1, 32.85% against target rate B2 and 22.32% against its rate-only forecast. After two normal sweeps the corresponding gains were 40.92%, 32.65%, 31.46% and 30.88%. Beating these baselines does not establish a benefit of S over W.

### Does actual spike count explain the pattern?

| Detected spikes | Target-level observations | Distinct targets | S wins | Gain |
|---|---:|---:|---:|---:|
| 0 | 36 | 18 | 33 | 11.20% |
| 1–3 | 4 | 4 | 4 | 6.80% |
| 4–10 | 10 | 10 | 7 | 0.59% |
| 11+ | 22 | 17 | 11 | 0.21% |

These are descriptive strata over the four main input levels. The 72 rows are repeated observations. Only four had 1–3 spikes, so a cutoff cannot be estimated reliably. **None of the 18 repeated 75% pairs changed between silence and spiking.** Consequently the planned within-cell comparison at fixed input had no informative pairs. The shortened sweep also changes exposure to the strongest epoch. The data support an association with scarce evidence. They cannot separate the effects of amplitude, event count and the target's own excitability.

## Noise recovery and forecasts

Both methods saw the same fresh cases. The reference is v1.5 adaptive with fixed mixture and switching templates. V1.6 estimates two ordered times and, for mixtures, a variance fraction. For switching it screens a grid of three intervals. It also models covariance of averaged recording errors when the estimated raw correlation exceeds 0.15. The comparison includes these changes together.

Two-sweep W results follow. Errors are mean absolute membrane-time errors in ms. Coverage counts targets whose central 90% interval contains the truth. Forecast gain compares v1.6 W with v1.5 W.

| Generator | v1.5 error | v1.6 error | v1.5 coverage | v1.6 coverage | Forecast gain |
|---|---:|---:|---:|---:|---:|
| Single OU | .411 | .411 | 17/18 | 17/18 | 0.00% |
| Fixed mixture | .742 | .775 | 15/18 | 14/18 | 0.50% |
| Off-grid mixture | 1.581 | .781 | 10/18 | 14/18 | −0.31% |
| Random mixture | 1.452 | .786 | 9/18 | 15/18 | 1.22% |
| Fixed switching | .361 | .369 | 17/18 | 17/18 | 0.16% |
| Variable switching | 1.548 | .360 | 7/18 | 16/18 | 4.35% |
| Correlated recording | .513 | .491 | 18/18 | 17/18 | 0.41% |

V1.6 selected the correct family in every two-sweep corrected case and recovered both switching schedules in all 18 targets each. The true switching intervals belonged to the screened grid. We have no evidence here for arbitrary switching schedules. The fixed mixture lost one covered target. The off-grid mixture improved physical estimates while its mean prediction score worsened slightly.

**Remaining uncertainty problem.** For fixed, off-grid and random mixtures, fast-component time errors averaged .112, .218 and .166 ms. Their nominal 90% intervals covered only 10, 9 and 12 of 18 truths, respectively. Slow-component coverage was 14/18 in each. Mean absolute variance-share errors were .011, .016 and .011. With correlated measurement error the single noise-time interval covered just 7/18. Conditional family choice, plug-in measurement estimates, Gaussian switching forecasts and approximate event likelihoods all remain possible contributors. This study does not identify the cause.

The detector matched 903/903 calibration events without extras in both gradual-reset and correlated conditions. Mean timing error was .0075 ms on gradual ramps and zero in the correlated case. Two-sweep correction improved W forecast loss by 3.39% and 12.61% respectively over using the supplied corrupted labels. These are synthetic reset edges and ramps. Biological performance is unknown.

## Audit and reproducibility

The single v16-confirm-01 run took 1,542 seconds. All 396 target jobs returned. No group was blocked, no job raised an exception and all 3,768 fits passed the ESS ≥ 200 gate with 16,384 final draws per fit.

| Fits | Passed | Minimum ESS, rounded |
|---|---:|---:|
| v1.6 sources | 48/48 | 5,706 |
| v1.5 sources | 48/48 | 5,463 |
| v1.6 corrected targets | 2,340/2,340 | 363 |
| v1.5 corrected targets | 1,260/1,260 | 2,183 |
| v1.6 uncorrected controls | 72/72 | 670 |

Four reference optimizers reported unsuccessful termination on one-sweep fits, two random mixtures, one off-grid mixture and one switching case. All four passed final importance sampling. V1.6 had no selected-mode warnings. Passing ESS does not guarantee calibrated intervals.

Before confirmation the [initial development run](../../results/e0b_v16_smoke.json) exposed two failed uncorrected controls. Accounting for boundary slopes in the proposal raised their ESS from 1.01 and 2.92 to 471 and 419 in a separate [development check](../../results/e0b_v16_boundary.json). All ten checks passed. The original likelihood and ESS gate were retained. The entire confirmation used the revised proposal.

[Driver](../../scripts/e0b_v16_validation.py) · [Model](../../src/e0b_v16.py) · [Scoring](../../scripts/e0b_v16_scores.py) · [Full run](../../results/e0b_v16_full.json) · [Audited summary](../../results/e0b_v16_summary.json)

Run scripts/e0b_v16_summary.py and scripts/e0b_v16_plot.py to regenerate the analysis and figure without refitting. The audit verifies code and plan hashes, waveform and identity separation, observed outcome hashes, paired exposures, source gates, fit availability and baseline reporting. All 59 synthetic tests passed. No recording tests, cohort files or frozen documents were used for fitting.

## Recommended next synthetic work

1. Use a separate synthetic calibration pilot to choose inputs near each target's firing transition. Lock those inputs, then collect independent repeated responses at fixed amplitude. Keep pilot evidence out of the scored fits. Report how often matched pairs actually differ in silence.
2. Propagate uncertainty in estimated recording noise and test coverage against known-measurement controls. Include a wider range of mixture fractions and switching intervals outside the current grid. Retain a separate fresh confirmation.
