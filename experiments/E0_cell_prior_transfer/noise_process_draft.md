# E0 noise process and drift handling: DRAFT v0.1 (not adopted)

Status: draft for the project owner, 2026-12-15. Nothing here is frozen. The protocol requires the noise process and its units to be specified before any cohort fitting (`protocol.md`, Noise parameter row). Evidence comes only from development cell 469803127 (`e0a_report.md`). No cohort response has been examined.

## 1. What the noise process must do

E0a measured three things a deterministic model cannot produce.

- **Variable repeats.** Byte-identical noise repeats give different spike trains. Only 13% (Noise 1) and 32% (Noise 2) of spikes have a partner within 5 ms in another repeat.
- **Spike-count spread.** The CRPS score needs a predictive distribution over spike counts, not a single train.
- **Drift across the session.** The bias current explains about a third of it (`e0a_report.md`, section 6). Drift is a slow, ordered change, not repeat noise, so it is handled separately (section 4).

## 2. Candidates (implemented in `src/stochastic.py`, tested in `tests/test_stochastic.py`)

| | C1: input-current noise | C2: escape noise |
|---|---|---|
| Process | Ornstein–Uhlenbeck current added to the input: τn dη = −η dt + σ √(2τn) dW | Hard threshold replaced by a hazard ρ(V) = ρ0 exp((V − θ)/Δ) |
| Free parameter(s) and units | σ, stationary SD in **pA**; τn in s (draft: fixed at 5 ms) | Δ, softness in **mV**; ρ0 in Hz (draft: fixed at 1 kHz) |
| Mechanistic reading | Unobserved synaptic and channel noise entering as current | Threshold jitter; the standard GLM/GLIF link |
| Limit | σ = 0 reproduces `simulate_adaptive_lif` exactly (tested) | Δ → 0 approaches the hard threshold (tested) |
| Not to be confused with | A voltage-noise SD; σ is in amperes, and the voltage it causes depends on R and τm | A diffusion coefficient |

## 3. Development-cell comparison

`scripts/e0a_noise_compare.py` → `results/e0a/noise_compare.json`. This is one cell, so it informs the draft and decides nothing.

**Method**
- **Starting point.** The deterministic stimulus + bias fit (`drift_fit.json`, condition B). Passive and adaptation parameters are held fixed.
- **Calibration.** For each candidate, a grid over noise level and threshold height, scored by mean 20 ms CRPS on the four Noise 1 sweeps. Ensembles have 12 realisations.
- **Held-out test.** The best setting is scored on the three Noise 2 sweeps with 60 realisations, against B0 and B2. B2 is the segment rate from the four Noise 1 sweeps.
- **Grid edges.** After one widening, no best value sits on the grid edge.

| | C1: current noise | C2: escape noise | Cell |
|---|---|---|---|
| Best setting | σ = 40 pA, θ = E_L + 34 mV | Δ = 2 mV, θ = E_L + 40 mV | |
| Held-out CRPS (mean of 3) | 0.0144 | 0.0149 | B0 0.0186, B2 0.0169 |
| Skill vs B2 (matched evidence) | **+0.15** | +0.12 | |
| Skill vs B0 | +0.23 | +0.20 | |
| Mean predicted spikes, sweeps 56 / 58 / 60 | 11.6 / 9.2 / 10.0 | 10.2 / 8.1 / 8.9 | 23 / 16 / 14 |
| Repeat reliability (5 ms) | 5% | 7% | 13% (Noise 1), 32% (Noise 2) |

**What this shows**

1. **Both candidates beat both baselines on held-out sweeps.** C1 is slightly ahead. The difference between C1 and C2 is small next to the sweep-to-sweep spread (C1 skill against B2 ranges from +0.10 to +0.20 across the three sweeps), so this cell does not separate them.
2. **CRPS-optimal settings under-predict the spike count by 30–50% here, but partly because adaptation was held fixed (see the dry run below).** With 96–99% of bins empty and timing that is hard to predict, CRPS rewards hedging toward silence: missing a spike costs less than a misplaced one. A model calibrated on CRPS alone will look biased on counts. **Recommendation:** report the predicted against observed spike count alongside CRPS for every method. Count calibration is already in the baselines' favour (B2 matches the rate by construction).
3. **Both models' spike timing is too unreliable.** It is 5–7% against the cell's 13–32%. A single noise term trades rate against timing, and here it is used mostly to hedge. Frozen-noise structure (stimulus-locked spikes) is under-modelled. A richer process, for example a smaller σ with a better-fitted adaptation, may do better, but that is an E0b fitting question, not a choice of noise family.

**End-to-end dry run** (`scripts/e0b_dryrun_dev.py` → `results/e0b_dryrun_dev.json`).

This is the weak-prior arm only, on the development cell. For each budget, the model is fitted only on the first k Noise 1 sweeps: the passive stage on their spike-free voltage, then a grid over threshold, adaptation increment (40 or 160 pA) and σ (0–80 pA) by calibration CRPS. It then predicts the three Noise 2 sweeps.

| Budget k | Best setting | Held-out CRPS | Skill vs B2 (same k sweeps) | Predicted / observed spikes per sweep | Best deterministic (σ = 0): skill vs B2, spikes |
|---|---|---|---|---|---|
| 1 | θ = E_L + 28 mV, A = 160 pA, σ = 20 pA | 0.0177 | +0.02 | 23.3 / 17.7 | −0.16, 4.0 |
| 2 | θ = E_L + 34 mV, A = 40 pA, σ = 40 pA | 0.0137 | +0.21 | 17.4 / 17.7 | +0.17, 6.0 |
| 4 | θ = E_L + 30 mV, A = 40 pA, σ = 20 pA | 0.0137 | +0.19 | 16.7 / 17.7 | −0.09, 1.0 |

**What the dry run shows**
- **The whole path runs end to end:** sweep selection, passive fit, noise grid, held-out scoring and baselines.
- **With adaptation fitted too, counts are well calibrated at k = 2 and 4.** So the under-prediction above is not a property of CRPS alone.
- **At k = 1 the model over-predicts by about a third.** Its only calibration sweep is 55, the cell's most excitable sweep. This is the drift problem of section 4 in its starkest form.
- **The deterministic model hedges by staying nearly silent.** It needs a noise process to be competitive with B2, which supports adopting one.
- **No best value sits on the grid edge.** Each budget's grid had 110 settings, 12 realisations per calibration sweep and 60 per held-out sweep. Run time was 2.5 minutes on 24 cores.

**Draft recommendation**
- **Adopt C1, input-current OU noise, for E0b.**
- **Free parameter:** σ in pA, fitted per cell with the other parameters, support 0–200 pA.
- **Fixed:** τn = 5 ms.

C1 is chosen for three reasons: its units are physical and comparable across cells, so a source-cell prior over σ is meaningful; it reduces exactly to the tested deterministic model at σ = 0; and it did at least as well here. C2 stays as a pre-registered sensitivity analysis, not a second primary.

## 4. Drift handling: options for the owner

Section 6 of `e0a_report.md` shows that bias explains about a third of the decline on this cell. The remainder trends with recording order. In E0b, calibration sweeps are the first k Noise 1 sweeps and prediction sweeps are the Noise 2 sweeps interleaved with them. So uncorrected drift makes later prediction sweeps systematically over-predicted.

| Option | What it does | Cost / risk |
|---|---|---|
| D0: no drift term (stimulus + bias only) | As frozen in QC v1.0. Drift becomes model error, measured and reported. | Simplest and fully pre-specified. Penalises all mechanistic arms equally; B2 suffers the same. |
| D1: linear excitability drift | Threshold shifts linearly in recording time, θ(t) = θ0 + β·t. β is fitted on calibration sweeps only and extrapolated to prediction sweeps. | Needs k ≥ 2 (k = 1 cannot identify β); budget 1 falls back to D0. Extrapolation can overshoot. |
| D2: drift as a source-prior quantity | As D1, but β gets a prior learned from source cells. | Matches E0's question (does source information help?), but adds a parameter to the transfer comparison. |

**Draft recommendation:** primary D0, pre-registered sensitivity D1.

D0 keeps the primary comparison as frozen and treats drift as a shared handicap. D1 shows how much of any gap drift explains. D2 is the scientifically interesting version but should wait until D0 results exist.

Whatever is chosen, decide and record it in DECISIONS.md before any cohort response is opened.
