# E0a development pass: specimen 469803127

15 December 2026. Development-only engineering evidence. No model was fitted and no transfer claim is made. Reproduce with `python scripts/e0a_development.py`. Numbers come from `results/e0a/summary.json`; figures are in `results/e0a/`.

## 1. Stimulus timing: resolved

All seven sweeps have the same layout at 200 kHz, measured from sweep start:

| Segment | Time (s) | Current |
|---|---|---|
| Test pulse | 0.005–0.015 | 50 pA square |
| Noise epoch 1 | 2.02–5.02 | mean 30 pA, SD 6 pA |
| Noise epoch 2 | 10.02–13.02 | mean 60 pA, SD 12 pA |
| Noise epoch 3 | 18.02–21.02 | mean 90 pA, SD 18 pA |

The scored stimulus interval is **2.02–21.02 s** (samples 404,000 to 4,204,000). This matches Allen's declared start of 2.02 s and duration of 19 s. The NWB experiment epoch starts at 0.75 s and runs to the end of the sweep at 28.02 s, so it includes baseline padding that must not be scored. Within each noise family the injected current is byte-identical across repeats.

## 2. Spike detection: validated against published counts

`src/spikes.py` detects spikes as an upward crossing of 20 V/s in a 25 µs-smoothed dV/dt, with the peak above −30 mV within 2 ms. It reports the threshold-crossing time. The raw one-sample derivative is unusable: it has about 10 V/s of noise and crosses 20 V/s some 44,000 times per sweep.

| Sweep | 55 | 56 | 57 | 58 | 59 | 60 | 61 |
|---|---|---|---|---|---|---|---|
| Allen `num_spikes` | 38 | 23 | 18 | 16 | 16 | 14 | 9 |
| This detector | 38 | 23 | 18 | 16 | 16 | 14 | 9 |

Counts are identical at 10, 20 and 40 V/s, and every spike falls inside the stimulus interval. Spike threshold is stable at −32.7 to −33.8 mV (SD under about 1 mV within each sweep), with peaks near +42 mV. Spike times have since been compared with Allen's own extracted times (section 7).

## 3. Repeat variability: the cell is not stationary

Spikes per epoch, in recording order:

| Sweep | 55 (N1) | 56 (N2) | 57 (N1) | 58 (N2) | 59 (N1) | 60 (N2) | 61 (N1) |
|---|---|---|---|---|---|---|---|
| 30 pA | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 60 pA | 12 | 5 | 1 | 1 | 1 | 0 | 0 |
| 90 pA | 26 | 18 | 17 | 15 | 15 | 14 | 9 |

- **Monotonic decline.** Total spikes against recording order give a Spearman correlation of −0.96. The fall cuts across both noise families, so it is a change in the cell or the recording, not in the stimulus. Most of it happens in the first two sweeps, then a slower decline follows.
- **State indicators move with it.** Allen's leak current goes from +0.8 pA (sweep 55) to between −4 and −8 pA from sweep 57 onward. Pre-stimulus baseline voltage varies between −75.8 and −77.4 mV. The cell is close to threshold in the 60 pA epoch, so changes of a few picoamps or about 1 mV can plausibly switch that epoch from 12 spikes to none. This is a hypothesis, not a demonstrated cause.
- **Spike timing is weakly reproducible.** Only 13% (Noise 1) and 32% (Noise 2) of spikes have a partner within 5 ms in another repeat of the same current.

**Consequence for E0b.** Repeats of this cell cannot be treated as exchangeable draws from one fixed model. A model calibrated on an early sweep will over-predict later ones. The protocol already anticipates this ("use repeat-aware or state-aware prediction if stationarity is unsupported"), and this cell does not support stationarity. Cohort cells need the same check before their repeats are pooled.

## 4. Primary metric: kept, with baselines

The protocol's primary metric is spike-count CRPS in 20 ms bins over the 19 s interval. At this cell's firing rate (0.5–2 spikes/s, nothing in the 30 pA epoch) 96–99% of bins are empty, and the score barely separates predictors. Leave-one-repeat-out CRPS, in spikes per bin:

| Target | Other repeats as ensemble | Poisson, per-bin mean | Poisson, segment rate | Always silent |
|---|---|---|---|---|
| 55 | 0.0385 | 0.0374 | 0.0363 | 0.0400 |
| 57 | 0.0170 | 0.0163 | 0.0170 | 0.0189 |
| 59 | 0.0170 | 0.0157 | 0.0154 | 0.0168 |
| 61 | 0.0151 | 0.0120 | 0.0096 | **0.0095** |
| 56 | 0.0195 | 0.0192 | 0.0220 | 0.0242 |
| 58 | 0.0155 | 0.0140 | 0.0153 | 0.0168 |
| 60 | 0.0155 | 0.0132 | 0.0134 | 0.0147 |

Poisson columns are exact (`src/scoring.poisson_crps`). An earlier run of this table used 2,000 Poisson samples, and values differed by 0.0001 at most.

Using the cell's own repeats is often no better than a constant rate, and for sweep 61 "never spikes" wins. Drift contributes, because the ensembles mix earlier and later repeats. Differences between predictors are a few thousandths, comparable to the proposed 5% improvement threshold. The protocol says the metric stays unless a development pilot shows a clear problem. This is evidence of one, but this cell is VISpm5 and the cohort is Scnn1a VISp4, so the cohort's firing rates may differ.

**Decision (15 December 2026):** keep the metric and always report it against fixed baselines: B0 always silent, B1 population rate and B2 target rate. See `protocol.md` and `DECISIONS.md`. Baselines are judged by skill, 1 − CRPS/CRPS_ref.

Here are the baselines run the way E0b will run them on this cell: calibrate on the first k Noise 1 sweeps in recording order, then score the withheld Noise 2 sweeps. B1 needs source cells, so it cannot be computed here.

| Calibration | Target | B0 silent | B2 target rate | B2 skill vs B0 |
|---|---|---|---|---|
| sweep 55 | 56 | 0.0242 | 0.0223 | +7.8% |
| sweep 55 | 58 | 0.0168 | 0.0166 | +1.3% |
| sweep 55 | 60 | 0.0147 | 0.0150 | −1.8% |
| sweeps 55, 57 | 56 | 0.0242 | 0.0218 | +9.9% |
| sweeps 55, 57 | 58 | 0.0168 | 0.0156 | +7.1% |
| sweeps 55, 57 | 60 | 0.0147 | 0.0139 | +5.6% |

The target-rate baseline is only a few percent better than silence, and with one early calibration sweep it can be worse, because drift makes sweep 55 over-predict later sweeps. A mechanistic model has to clear B2, not just B0, to show stimulus-specific value.

## 5. Simulator cost and step-size convergence

Adaptive LIF on the 19 s stimulus, with hand-set parameters that are **not fitted** (64 model spikes):

| Integration rate | Step | Time per run | Largest spike-time shift vs 200 kHz |
|---|---|---|---|
| 200 kHz | 5 µs | 1.7 s | — |
| 50 kHz | 20 µs | 0.40 s | 0.045 ms |
| 20 kHz | 50 µs | 0.15 s | 0.15 ms |
| 10 kHz | 100 µs | 0.08 s | 0.32 ms |
| 5 kHz | 200 µs | 0.04 s | 0.92 ms |

The cost is about 0.4 µs per step in pure Python, and spike count is identical at every step size. At 20 kHz, 10,000 simulations take about 25 minutes on one CPU core, so fitting cost is not a blocker for E0b. The input current is block-averaged to each step, which is an exact boxcar anti-alias filter for the step-wise constant input the integrator assumes. **Recommendation:** integrate at 20 kHz (shifts of 0.15 ms or less, well inside the 5 ms timing tolerance) and confirm at 50 kHz for final runs.

## 6. Drift test: the bias current explains about a third of the decline

`scripts/e0a_drift_fit.py`, output in `results/e0a/drift_fit.json` and `drift_fit.png`. A deterministic adaptive LIF was fitted twice in the same way. The only difference was the input: stimulus only (A), or stimulus + bias current (B).

- **Passive stage.** τm, R and E_L are shared by all 7 sweeps. They are fitted by least squares to the voltage from 0.75 to 10.02 s, which is spike-free.
- **Spiking stage.** Threshold height, adaptation increment and adaptation τ were set by grid search. The target was Poisson deviance of epoch spike counts in the 60 and 90 pA epochs of the four Noise 1 sweeps. The three Noise 2 sweeps were held out. No best value sits on the edge of the grid.

| | A: stimulus only | B: stimulus + bias |
|---|---|---|
| Passive fit RMSE | 1.03 mV | 0.80 mV |
| τm, R, E_L | 38 ms, 354 MΩ, −76.5 mV | 38 ms, 349 MΩ, −75.0 mV |
| Predicted spikes, sweeps 55–61 | 20 21 20 21 20 21 20 | 27 25 20 21 20 25 18 |
| Observed spikes | 38 23 18 16 16 14 9 | same |
| Calibration deviance (Noise 1) | 33.8 | 18.4 |
| Held-out deviance (Noise 2) | 10.4 | 16.0 |
| Spearman, predicted vs observed totals | −0.39 | 0.64 |

**What this shows**

- **Model A is flat, as it must be.** Repeats of a noise family carry byte-identical stimulus, so without the bias the model cannot drift.
- **Model B reproduces about a third of the decline.** Its first-to-last range is 9 spikes against the observed 29. It improves the passive fit and the calibration deviance.
- **Model B does worse on the held-out sweeps.** Its bias-driven upturn at sweep 60 (−4.2 pA, 25 spikes) runs against the observed count of 14.
- **The leftover error trends with recording order.** Observed minus model B is +11, −2, −2, −5, −4, −11, −9.
- **Most of the 60 pA epoch decline is unexplained.** That epoch falls from 12 spikes to 0; model B predicts 6 to 3.

**Why the bias cannot be the whole story.** Across the session the bias moved by −8.8 pA. At about 350 MΩ that should shift the baseline by about −3 mV. Instead, pre-stimulus Vm stayed within −75.8 to −77.4 mV with no trend in recording order (r = −0.14). Its slope against bias is only about 105 MΩ.

Spike threshold voltage is also stable (section 2). So the cell became less excitable at an unchanged baseline and threshold. Bias, the current the amplifier held, tracks part of this change but is not its cause.

**Conclusion (development cell only, deterministic model, one cell).** Keep stimulus + bias as the input (QC v1.0, Part 0); it is necessary and helps. It is not sufficient: a model fitted on early sweeps will over-predict later ones. The owner adopted D0 (no drift term) as primary, with D1 (linear threshold drift) as a pre-registered sensitivity analysis (`noise_process.md`, v1.0).

## 7. Spike timing: agrees with Allen's extracted times on noise stimuli

`scripts/e0a_spike_crosscheck.py`, output in `results/e0a/spike_crosscheck.json`. The NWB file stores Allen's own extracted spike times in `analysis/spike_times`. I compared against those instead of installing IPFX, whose pinned dependencies conflict with this environment.

Detected times are matched to Allen's one-to-one, within 1 ms. This covers all 119 dev-cell sweeps that carry a bias current; 2 sweeps without one were skipped.

- **Noise 1 and Noise 2:** 134 of 134 spikes match, with no extras or misses. The median offset is +20 µs; the largest is 150 µs.
- **Long squares, 2 s suprathreshold squares, Ramp to Rheobase and the hold −60/−80 mV short squares:** 287 of 287 Allen spikes match.
- **Ramp:** 14 of 14 match, plus one extra spike from this detector.
- **Short Square:** 7 of 8 match. In sweep 28, this detector's one spike is more than 1 ms from Allen's.
- **Short Square – Triple:** 1 of 69 match. These are 3 ms pulses of 840 pA. The pulse itself charges the membrane faster than 20 V/s, so this detector fires at pulse onset, about 1.9 ms before Allen's threshold. Allen's threshold sits at about −42 mV, where the upstroke starts.

So the detector is valid for the E0 noise stimuli, which never drive dV/dt that high. It is not a general-purpose extractor for large brief pulses. It was not changed, so E0a results stand. Any use on other stimuli would need IPFX-style threshold refinement: walk back from the upstroke to a fraction of the maximum dV/dt.

## Still open in E0a

- None for the model specification. The noise process and drift handling are adopted in `noise_process.md` v1.0. E0a's remaining caveat is that it rests on one cell.
