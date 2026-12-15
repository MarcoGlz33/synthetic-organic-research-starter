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

Counts are identical at 10, 20 and 40 V/s, and every spike falls inside the stimulus interval. Spike threshold is stable at −32.7 to −33.8 mV (SD under about 1 mV within each sweep), with peaks near +42 mV. This is agreement on counts only; spike times have not been compared with an independent extractor such as IPFX.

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

## Still open in E0a

- Compare detected spike times with an independent extractor (IPFX) to confirm timing, not just counts.
- Freeze the QC and drift rule: draft v0.1 is in `qc_rule.md`, with five owner decisions listed there.
- Test on this cell whether giving the model stimulus + bias current (now exposed by `src/nwb1.py`) accounts for the drift. This needs a simple fit.
- Pick the noise process for the model; the protocol requires its units before fitting.
