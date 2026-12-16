# E0b synthetic investigation • 15 December 2026

**Keep the cohort closed.** Modeling the current noise improves voltage recovery.
The planned mismatch control can beat the weak prior even with a known mismatch.
The current voltage window omits most of the information about adaptation in these
simulations. One of 24 new source fits failed. None of the diagnostic estimators
has been adopted for cohort fitting.

## Design and limits

All stimuli, responses and noise were generated from scratch. No recordings
were read. A synthetic 10 kHz current has a test pulse and three 3 s epochs at
30, 60 and 90 pA with 5 s gaps, 5 ms correlated fluctuations and −5 pA bias.
The two fixed input shapes use seeds 5001 and 5002. The three independent
populations share passive-parameter distributions and differ in adaptation.
Each has 8 sources and 24 separate targets with two calibration and two
prediction sweeps. Population centers for increment and decay are 40 pA/50 ms,
80 pA/25 ms and 20 pA/100 ms. Their products are equal. The generating
increment SD is 30% of its center.

Interpret these as paired development diagnostics. Target panels recur across
analyses. Repeated masks reuse the same noise. There is only one learned source
group per condition, and only two input waveforms. The results do not establish
performance on independent biological samples.

## 1. Voltage and membrane time constant

The existing AR(1) block leaves lag-one correlation about 0.265 in its innovations
at passive truth. A two-state linear filter tracks voltage and OU current noise.
It propagates all ten 0.1 ms updates into each 1 ms voltage mean, including the
covariance of that mean with the next state. It includes the generator's known
0.1 mV recording noise. The practical diagnostic estimates the OU scale. The
known-scale version is a control only.

### Same-cell comparison

Mean absolute errors on all 24 generated sources, fitting membrane time constant,
resistance and resting voltage jointly from the first 10.02 s of both sweeps:

| Voltage profile | Time constant (ms) | Resistance (MΩ) | Resting voltage (mV) |
|---|---:|---:|---:|
| AR(1) | 3.25 | 22.40 | 0.191 |
| OU, estimated scale | 0.98 | 8.56 | 0.075 |

OU was closer on 22/24 time constants. On the 23 sources with valid v1.2 B
fits, mean absolute time-constant errors were 3.51 ms for the combined posterior
estimate, 3.34 ms for the AR profile and 0.96 ms for the OU profile. The latter
two are comparable point estimates. The combined fit also uses spikes and
averages in inference coordinates. This comparison does not demonstrate that a
new posterior is calibrated.

### What changes under stress?

In 48 passive noise replicates at fixed true resistance and rest, ordinary-drive
mean absolute error fell from 1.32 to 0.79 ms. With weak fluctuations it fell
from 3.86 to 1.56 ms. The ordinary-drive truth lay within a twice-log-likelihood
drop of 3.84 in 37/48 AR cases and 48/48 OU cases. These are descriptive
likelihood checks, not posterior intervals. With a stronger first epoch and
spikes, the same fixed-resistance comparison favored AR at the 100 ms exclusion
(1.60 vs 1.87 ms). Excluding 250 ms instead gave 2.25 vs 1.15 ms.

With resistance and rest free, the high-drive stress test used 24 paired seeds
at each adaptation center. Errors below are mean absolute time-constant errors in ms.

| Adaptation | AR 100 ms | OU 100 ms | AR 250 ms | OU 250 ms |
|---|---:|---:|---:|---:|
| Base | 5.92 | 1.87 | 5.42 | 1.67 |
| Fast | 6.73 | 1.69 | 5.19 | 1.44 |
| Slow | 4.37 | 2.09 | 4.99 | 1.56 |

Longer exclusions discarded 21–23% of samples, versus 9–11%. OU still
underestimated resistance by 7–11 MΩ on average with the longer exclusion.
The filter is exact for the stated passive Gaussian control. It does not
condition on threshold crossings, reset, refractory dynamics or selection
of retained samples after spikes. The results support testing an explicit
noise model and separating passive from active windows. They do not justify
a blanket change of the mask.

## 2. Why a mismatched prior can win

For zero calibration, compare a draw from the generating law with a paired
draw shifted toward lower excitability by two generating SDs in threshold gap
and adaptation increment, clipped to support. The weak prior W greatly
overpredicts counts. An erroneous shift can still improve that comparison.

| Population | Observed count | W count | Generator count | Shifted count | Shift beats W | Shift beats generator |
|---|---:|---:|---:|---:|---:|---:|
| Base | 20.63 | 81.07 | 22.26 | 11.30 | 24/24 | 7/24 |
| Fast | 25.02 | 87.15 | 23.53 | 12.19 | 21/24 | 4/24 |
| Slow | 22.94 | 84.65 | 21.14 | 10.39 | 22/24 | 8/24 |

The known mismatch beat W on 67/72 targets and beat the generating prior
on 19/72. It won more often on low-count targets. Enumerating the 2,024
overlapping three-cell subsets in each panel, the shifted generator beat
the matched generator on the W-normalized measure in 41.4%, 14.8% and
36.2% of subsets respectively. These are sensitivity checks on the observed
panels, not independent replications or probabilities for future experiments.

### Learned prior comparisons

The table reports mean per-cell percentage improvement over W using held-out
CRPS (positive favors the listed arm), and counts per sweep. S− uses the
specified learned-scale shift. S+ reverses it. Rate-only S uses Poisson rates
constant within each stimulus segment from the same forecasts.

| Panel | S | S− | S+ | Rate-only S | B1 | S count | S− count | S− wins vs S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 26.04% | 28.30% | 16.20% | 10.78% | 10.76% | 22.51 | 15.95 | 11/24 |
| Slow | 23.10% | 24.70% | 20.30% | 10.87% | 10.53% | 26.79 | 24.42 | 15/24 |

Timing carries value beyond the rate-only baseline. The contrast with W
also includes a large reduction in overprediction. In the base panel raw
mean CRPS favored S (0.015554 vs 0.015715), while the prespecified mean
percentage gain favored S−. Dividing by each cell's W score gives more weight
to a fixed absolute difference on lower-loss targets. In the slow panel the
shift moved predicted counts closer to observations. Keep the prespecified
comparison and report S− versus S, raw differences, counts and B1 alongside it.
A mismatch failing to lose against W is not by itself evidence of a coding error.

### Convergence and population estimation

All base and slow source fits passed. Fast source 2 reached full temperature
at round 13 with single-batch ESS 1.3. Its pooled ESS reached only 44.62
by round 40, even though the last batch alone had ESS 294.3. The full weight
history remains in the results. No fast S, S− or S+ was learned or scored.
The base population EM used the entire 200-iteration budget, so its stopping
tolerance is unconfirmed. Its learned increment SD was just 1.20 pA against
12 pA in the generator. In the slow panel the learned gap SD was 0.23 mV
against 2.5 mV. A two-learned-SD shift need not represent the same challenge
across populations.

## 3. What identifies adaptation?

The learned centers were 105.6 pA/35.9 ms (base) and 114.5 pA/24.6 ms
(slow), far from their generating centers. Median within-source posterior
correlation between increment and log decay ranged from −0.54 to −0.67
on converged fits. Adaptation strength and duration can compensate.

Holding other parameters at truth, compare each true pair with half and
double decay and inverse changes in increment. Two fast targets lacked
one admissible alternative, leaving 70 three-way comparisons. The current
20 ms count likelihood picked truth 25/70 times. None of the 70 had a spike
in the first 10.02 s of either calibration sweep, giving 70 exact ties for
replay restricted to that window. Replaying observed spike events throughout
both calibration sweeps, excluding 5 ms after each spike, picked truth 61/70
times. This uses observed events only in calibration.

A continuous diagnostic then estimated passive parameters and OU scale from
early voltage and fitted adaptation from full-sweep voltage. It uses spike
times as inputs to the deterministic reset and adaptation recurrence. At fixed
decay, the voltage template is affine in adaptation increment. The fit uses
OU-weighted least squares and profiles decay from 10 to 500 ms.

| Population | Median fitted increment / decay, 5 ms | Median absolute relative error, 5 ms | Same errors, 100 ms |
|---|---:|---:|---:|
| Base | 41.0 pA / 49.4 ms | 8.4% / 13.0% | 51.2% / 60.0% |
| Fast | 86.5 pA / 22.9 ms | 8.4% / 11.5% | 58.1% / 60.5% |
| Slow | 23.4 pA / 90.2 ms | 20.5% / 21.8% | 25.2% / 24.5% |
| All 72 | — | 11.9% / 16.3% | 47.8% / 45.0% |

Three fits hit or nearly hit a boundary with 5 ms exclusion and 11 with
100 ms. Within the slow population, individual correlations with truth were
only 0.24 and 0.18 with 5 ms exclusion. Separating population centers is
easier than recovering each individual's parameters.

**Reset sensitivity.** For 24 base cells with an unmodeled +8 mV reset,
assuming a zero offset raised median errors to 59.7% and 385.3%. Estimating
the reset jointly reduced those to 16.1% and 23.8%, with median offset
7.09 mV. When reset really was zero, allowing a free offset raised errors
from 8.4%/13.0% to 16.5%/15.0%.

**Held-out prediction.** With the threshold gap fixed at 30 mV in all arms,
compare the two point estimates with fixed 40 pA/50 ms adaptation, using
200 fresh simulations per sweep. Short exclusion beat fixed adaptation on
44/72 targets, a mean relative improvement of 0.62%. Long exclusion won
42/72 and improved 1.49%. Mean counts were 21.47, 20.44 and 20.75 for short,
long and fixed, versus 22.86 observed. Better parameter recovery did not
consistently translate to larger predictive gains. Replay uses exact synthetic
spike times and assumes a hard reset. Its weighted residual criterion is
not a validated joint likelihood and should not be multiplied into the
current posterior without checking dependence and possible double counting.

## Recommended synthetic gate

1. Compare the passive state-space approach and original model on unseen
   stimuli and populations, including altered noise scales, event-time error
   and reset uncertainty. Require joint recovery and held-out predictive checks.
2. Separate proposal adaptation from fresh final estimation in a controlled
   sampler comparison. Retain the failing panel and measure failures on
   additional seeds. Check population EM convergence and spread recovery.
3. Predeclare direct matched-versus-shifted comparisons, rate-only controls
   and count calibration alongside the existing W contrast. Validate all
   arms and budgets again before considering a real-data stage.

## Reproduction

From the repository root run the environments in HANDOFF.md with temporary
and cache directories on F:. Call `scripts/e0b_synthetic_investigation.py`
with each stage in order: `voltage`, `stress`, `joint`, `sources`, `paired`,
`oracle`, `learned`, `discrimination`, `recovery_panel`, `predict_panel`,
`reset_check`. Run `scripts/e0b_diagnostic_summary.py` last. The separate
stages write `results/e0b_diagnostic_*.json`. The summary retains raw
comparisons and exclusions. The original v1.2 validation files are unchanged.
