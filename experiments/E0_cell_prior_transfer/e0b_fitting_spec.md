# E0b fitting specification: DRAFT v0.1 (not adopted)

Status: draft for the project owner, 2026-12-15. Nothing here is frozen, and no cohort response has been examined. It builds on the frozen pieces and does not change them:
- QC rule v1.0 (`qc_rule.md`);
- eligibility locks (`eligibility_lock.json`, `eligibility_lock_raw.json`);
- noise process and drift v1.0 (`noise_process.md`);
- baselines and metric (`protocol.md`).

Where the protocol leaves a choice open, this draft proposes one and lists it in section 9.

## 1. Model and parameters

Adaptive LIF with OU input-current noise, driven by stimulus + bias current (`src/stochastic.simulate_stochastic_lif` with `CurrentNoise`).

| Parameter | Status | Support (from `protocol.md`) | Coordinates for inference |
|---|---|---|---|
| τm | free | 3–80 ms | log |
| R | free | 20–1,000 MΩ | log |
| E_L | free | −90 to −45 mV | linear |
| Threshold gap θ − E_L | free | 5–45 mV | linear |
| τa | free | 10–500 ms | log |
| Adaptation increment A | free | 0–300 pA | linear |
| σ (OU noise SD) | free | 0–200 pA | linear |
| Reset − E_L | **fixed at 0** | (protocol allows ±10 mV) | — |
| Refractory period | fixed at 2 ms | — | — |
| τn | fixed at 5 ms (`noise_process.md` v1.0) | — | — |

There are 7 free parameters. Reset is fixed because the protocol allows fewer varying parameters at the start, and spike-count data in 20 ms bins carry little information about it.

**Simulation conventions**
- **Step.** Integration at 10 kHz with block-averaged input. On a development sweep, 10, 20 and 50 kHz give identical deterministic bin counts. The stochastic mean count agrees within Monte Carlo error (20.4 ± 0.3 against 19.9 ± 0.3 spikes). Cost is 0.13 s per 20 s simulation.
- **Lead-in.** Each simulation starts 1 s before the scored interval, at the model's own steady state for the input at that moment.
- **No target-voltage initialisation**, in any arm or at any budget.

## 2. Evidence per arm and budget

| | Budget 0 | Budget 1 | Budget 2 |
|---|---|---|---|
| Target calibration sweeps | none | first passing Noise 1 | first two passing Noise 1 |
| Target evidence used | stimulus + bias of prediction sweeps only | the calibration sweeps' voltage and spikes | the same |
| Prediction sweeps | all passing Noise 2 (eligibility lock) | same | same |

Sweep lists come only from `src/e0b.select_sweeps`. Development cell 313861828 is run at budgets 0 and 1 only.

**Source cells.** For learning the source prior, each source cell contributes its first two passing Noise 1 sweeps. That matches the target budget-2 evidence, so drift exposure is comparable. Each source cell's Noise 2 sweeps are used only to check its own fit (posterior predictive CRPS against B2), never for the prior. B1 is computed from the source cells' Noise 2 sweeps, which are the predicted family (see section 9, item 3).

## 3. Likelihood

There are two independent blocks per calibration sweep.

**Spikes**
- Observed 20 ms counts y_b over the scored interval follow Poisson(λ_b(θ)).
- λ_b is estimated from M = 8 simulations: λ̂_b = (Σ_m c_mb + κ·r̄_s(b)) / (M + κ), with κ = 1.
- r̄_s is the simulations' own mean count per bin in that bin's stimulus segment. This keeps bins with no simulated spike from giving λ = 0. There is a floor of 1e-4.
- This is a synthetic likelihood. Its Monte Carlo noise is accepted and declared, not corrected.

**Subthreshold voltage**
- Recorded voltage from 0 to 10.02 s, sampled at 1 kHz, is compared with the same model with spiking switched off.
- Samples from 2 ms before to 100 ms after each detected spike are masked. The masked fraction is reported per sweep.
- Residuals follow a Gaussian AR(1) model; the innovation SD and φ are profiled per cell. AR(1) stops 9,000 correlated samples from counting as independent evidence.

Budget 0 has no likelihood: the prediction is the prior predictive.

## 4. Inference (identical for every arm)

Population Monte Carlo (adaptive importance sampling) in the coordinates of section 1:

1. **Round 1:** N = 2,000 draws from the arm's prior.
2. **Rounds 2–4:** N = 2,000 draws from a 5-component Gaussian mixture fitted to the weighted particles of the previous round, with defensive mixing of 10% prior. Weights are prior × likelihood / proposal, so a source prior never enters twice.
3. **Diagnostics.** The effective sample size of the final round must be at least 200. If it is not, run up to 4 more rounds; if it still fails, the fit is reported as failed (protocol: failure rates). Thresholds are not loosened per cell.
4. **Prediction.** Resample 200 parameter draws by weight, and run one fresh-noise simulation per draw per prediction sweep. That gives a 200-member ensemble scored by `src/e0b.score_target` against B0, B1 and B2. Predicted against observed counts are always reported (`noise_process.md` v1.0).

**Same compute and seeds for all arms.** Every arm gets the same N, rounds, M and ensemble size. Seeds are `crc32(specimen, arm, budget, round, draw index)`, so the arms share noise realisations draw for draw.

## 5. Priors

**Weak prior (W).** Uniform over the section 1 support in its inference coordinates: log-uniform for τm, R and τa; uniform otherwise.

**Source prior (S), hierarchical with shrinkage**
1. Fit each source cell under W, using section 4 with its two Noise 1 sweeps.
2. Population model: z ~ N(μ, diag(τ²)), truncated to the support. Estimate μ and τ by EM over the source cells' weighted posterior particles, which divides out W (a constant, since W is uniform).
   - Per-cell posterior uncertainty is therefore not mistaken for population spread, as the protocol warns.
   - Each τ_d gets a half-normal hyperprior with scale equal to a quarter of that coordinate's support width, which shrinks it.
3. The target prior is the population predictive: independent Student-t per coordinate with ν = 7 (8 source cells − 1), location μ̂_d and scale τ̂_d·√(1 + 1/8), truncated to the support.
4. The covariance is diagonal. Eight cells cannot estimate 21 correlations, so known correlations (for example between τm and R) are given up. This is declared as a limitation.

**Mismatched source prior (S−), required by the protocol.** S with μ shifted by +2 τ̂ in threshold gap and +2 τ̂ in A, everything else unchanged. This is a declared under-excitability mismatch, its direction chosen before any target fit. The comparison of interest is whether S− does worse than W, which would be negative transfer.

**Widened source prior (S×3), the protocol's fallback.** S with every scale multiplied by 3, still truncated to the support.

All four priors share the same admissible support, as the protocol requires.

## 6. Arms and sensitivity analyses

| | Arms | Budgets | Cells |
|---|---|---|---|
| Primary | W, S | 0, 1, 2 | development (4) and pilot test (3) |
| Required conditions | S−, S×3 | 0, 1, 2 | same |
| Sensitivity: noise | W, S with C2 escape noise (Δ in mV instead of σ) | 1, 2 | same |
| Sensitivity: drift D1 | W, S plus β | 2 only | same |

For D1, β (mV per minute of recording, from the NWB `starting_time` of each sweep) is added as an eighth parameter. The prior on β is uniform on [−β_max, β_max] in both arms. β_max is set from the development cells' calibration sweeps before any test cell is fitted (section 9, item 5).

The other comparators in `protocol.md` (the GLMs and the reduced GBI/ACE) are outside this specification. They get their own specification and the same evidence table (section 2).

## 7. Order of work and what may be tuned

1. **Synthetic check.** Simulate targets from known parameters drawn from a synthetic population. Confirm that W and S recover predictive performance and that S beats W when the population is right. Do this also with an omitted mechanism (the protocol's ambiguity test).
2. **Source fits and the source prior.** Record μ̂, τ̂ and each source cell's posterior predictive check.
3. **Development cells, all arms and budgets.** The following may be changed here, each recorded in DECISIONS.md before step 4: N, rounds, M, κ and the ESS threshold (only if the diagnostics fail); β_max; and the practical improvement threshold (protocol default 5% relative CRPS, to be frozen here).
4. **Freeze.** Record the code commit, this specification's hash and all settings.
5. **Pilot test cells, run once.** Nothing is changed after seeing them. Failures are reported, not retried with new settings.

## 8. Outcomes

- **Primary.** Per test cell and budget, the paired difference in mean held-out CRPS between S and W: (CRPS_S − CRPS_W) / CRPS_W. It is reported per cell and as the mean over the 3 test cells.
- **With 3 cells there is no meaningful interval across cells.** Report each cell's effect, its sign and its within-cell sweep-level spread. The result is exploratory, as the protocol states.
- **Also reported:** skill against B0, B1 and B2; predicted against observed counts; S− and S×3 against W; fit failures; and compute time per fit.

**Estimated compute, primary plus required conditions.** About 6 million simulations, around 9 hours on this 24-core machine:
- 8 source fits: about 1.0 M;
- target fits, 13 cell–budget pairs × 4 arms: about 4.9 M.

The C2 and D1 sensitivity analyses add roughly 10–15 hours.

## 9. Open choices for the owner

1. **Fix reset at E_L** (7 free parameters), or free it within ±10 mV (8)?
2. **Voltage in the likelihood** (section 3), or spikes only? Voltage strongly constrains τm, R and E_L, so the source prior matters less at budgets 1–2. Spikes only makes the transfer question sharper but leaves the passive parameters poorly identified.
3. **Which source sweeps define B1.** The protocol fixes B1 as "mean count per stimulus segment over source cells" but doesn't name the sweeps. This draft uses source Noise 2, the predicted family.
   - Stimulus amplitude is scaled per cell (30–165 pA in the first epoch), so B1 averages over different drives.
   - This is a property of the frozen baseline, not a change to it.
4. **Diagonal source covariance** (section 5), or a low-rank alternative?
5. **β_max for D1**: set from development cells as drafted, or fixed now (for example 1 mV per minute)?
6. **Compute budget**: about 9 hours primary and 10–15 hours sensitivity, as estimated in section 8.
