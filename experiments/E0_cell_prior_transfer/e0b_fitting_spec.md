# E0b fitting specification: v1.1 (adopted)

Status: **v1.0 adopted by the project owner on 2026-12-15**, with the recommended answers to every open choice (section 9). **v1.1 adopted the same day** (amendments A1–A5, section 10), after the synthetic check (section 7, step 1) showed that v1.0's sections 3 and 4 could not produce valid fits. No cohort response had been examined at either version. Both are recorded in DECISIONS.md. Changes are allowed only as section 7 permits (development-stage settings, each recorded before the freeze in step 4); any other change needs a new version and a recorded reason. It builds on the frozen pieces and does not change them:
- QC rule v1.0 (`qc_rule.md`);
- eligibility locks (`eligibility_lock.json`, `eligibility_lock_raw.json`);
- noise process and drift v1.0 (`noise_process.md`);
- baselines and metric (`protocol.md`).

Where the protocol left a choice open, section 9 records how it was resolved.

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
- **Step.** Integration at 10 kHz with block-averaged input. On a development sweep, 10, 20 and 50 kHz give identical deterministic bin counts. The stochastic mean count agrees within Monte Carlo error (20.4 ± 0.3 against 19.9 ± 0.3 spikes). Cost is 0.13 s per 20 s simulation in pure Python, and 2.9 ms with the compiled simulator (v1.1, A4), which is tested to match the reference bit for bit.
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
- λ_b is estimated from M = 32 simulations (v1.1, A1). Each simulation's counts are first smoothed along time with a Gaussian kernel of SD 40 ms (2 bins, edge mode "nearest"), giving c̃_mb. Then λ̂_b = (Σ_m c̃_mb + κ·r̄_s(b)) / (M + κ), with κ = 1.
- Smoothing applies only to the likelihood. Forecasts are scored on raw 20 ms counts (section 8).
- r̄_s is the simulations' own mean count per bin in that bin's stimulus segment. This keeps bins with no simulated spike from giving λ = 0. There is a floor of 1e-4.
- This is a synthetic likelihood. Its Monte Carlo noise is accepted and declared, not corrected. On a synthetic cell at the true parameters its SD is about 0.3 log units, against 3.6 under v1.0 (`e0b_fitting_v1_1_proposal.md`).

**Subthreshold voltage**
- Recorded voltage from 0 to 10.02 s, sampled at 1 kHz, is compared with the same model with spiking switched off.
- Samples from 2 ms before to 100 ms after each detected spike are masked. The masked fraction is reported per sweep.
- Residuals follow a Gaussian AR(1) model; the innovation SD and φ are profiled per cell. AR(1) stops 9,000 correlated samples from counting as independent evidence.

Budget 0 has no likelihood: the prediction is the prior predictive.

## 4. Inference (identical for every arm)

Population Monte Carlo (adaptive importance sampling) with adaptive tempering, in the coordinates of section 1 (v1.1, A2 and A3):

1. **Round 1:** N = 1,000 draws from the arm's prior.
2. **Tempering.** After each round, β (0 < β ≤ 1) is raised as far as keeps the ESS of the tempered weights, prior × L^β / proposal, at N/2 or more. It never decreases.
3. **Later rounds:** N = 1,000 draws from a 5-component Gaussian mixture fitted to the previous round's tempered weights, with defensive mixing of 10% prior.
   - Final weights are prior × likelihood / proposal, so a source prior never enters twice.
4. **Diagnostics.** The posterior is the first round in which β = 1 and the effective sample size is at least 200. If that is not reached within 40 rounds, the fit is reported as failed (protocol: failure rates). Thresholds are not loosened per cell.
5. **Prediction.** Resample 200 parameter draws by weight, and run one fresh-noise simulation per draw per prediction sweep. That gives a 200-member ensemble scored by `src/e0b.score_target` against B0, B1 and B2. Predicted against observed counts are always reported (`noise_process.md` v1.0).

**Same compute and seeds for all arms.** Every arm gets the same N, M, round cap and ensemble size; the number of tempering rounds is adaptive and reported. Seeds are `crc32(specimen, budget, round, draw index)`, with no arm, so the arms share noise realisations draw for draw (v1.1, A5; the v1.0 formula included the arm, which contradicted this sentence).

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

**Estimated compute (v1.1).** A fit costs N × rounds × M × k simulations, about 0.5–1 M at k = 1 with 15–30 tempering rounds. The machine has 12 physical cores (24 logical), and the compiled simulator takes 2.9 ms per sweep. The primary programme (8 source fits, 13 cell–budget pairs × 4 arms) is roughly 3–6 hours; the sensitivity analyses take about as long again. The synthetic check measures the actual round counts. (v1.0 estimated about 9 h, assuming 180 simulations per second; the measured pure-Python rate was about 70.)

## 9. Choices resolved at adoption (2026-12-15)

| # | Choice | Adopted |
|---|---|---|
| 1 | Reset | Fixed at E_L; 7 free parameters |
| 2 | Voltage in the likelihood | Included: the AR(1) subthreshold block of section 3, alongside spikes |
| 3 | Source sweeps defining B1 | Source cells' passing Noise 2 sweeps. The per-cell amplitude scaling (30–165 pA in the first epoch) is a declared property of B1 |
| 4 | Source covariance | Diagonal |
| 5 | β_max for D1 | Set from the development cells' calibration sweeps before any test cell is fitted, and recorded in DECISIONS.md (section 7, step 3) |
| 6 | Compute | About 9 h for the primary runs and required conditions, plus about 10–15 h for the C2 and D1 sensitivity analyses, on this machine |

## 10. Amendments in v1.1 (adopted 2026-12-15)

Evidence: `e0b_fitting_v1_1_proposal.md`, from synthetic cells only.

| # | v1.0 | v1.1 |
|---|---|---|
| A1 | λ from per-bin counts of M = 8 simulations, κ = 1 | Counts smoothed by a 40 ms Gaussian kernel before κ shrinkage; M = 32 |
| A2 | Plain PMC, 4 + 4 rounds | Adaptive tempering; posterior at the first β = 1 round with ESS ≥ 200; at most 40 rounds |
| A3 | N = 2,000 | N = 1,000 |
| A4 | Pure-Python simulator | numba-compiled loop (numba 0.68.1, llvmlite 0.50.0), tested bit for bit against the reference |
| A5 | Seed included the arm | Arm left out, so arms share noise draw for draw |

Everything else is unchanged. A related engineering fix, not a protocol change: pooled scripts run single-threaded BLAS with at most 20 workers, after a 24-worker pool committed about 40 GB on this 31 GB machine.
