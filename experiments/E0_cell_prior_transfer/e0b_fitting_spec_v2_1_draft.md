# E0b fitting specification: v2.1 amendment (DRAFT for owner review and adoption)

**Status:** DRAFT, 16 December 2026. This document amends the adopted `e0b_fitting_spec_v2_0.md` (SHA256 in `DECISIONS.md`). **Every rule of v2.0 not changed below stays in force.** Frozen documents are not edited. **Cohort responses remain closed** until the owner adopts v2.1 and the Step 2 exposure is logged in `DECISIONS.md`.

Code: `src/e0b_v21.py`, a copy of `src/e0b_v18.py`, which stays unchanged for the v1.8 audit. With `wide_noise=False` and `smc_mode="off"` it reproduces v1.8 exactly (`tests/test_e0b_v21.py`).

## 0. Why v2.1

v2.0 Step 1b on development cell `469803127` failed the convergence gate: 1 of 12 arm fits reached ESS ≥ 200 (`e0b_step1b_dev_report.md`). Diagnosis on that cell:
- **The real-cell posterior is extremely narrow.** Recording noise is about 0.016 mV per 1 kHz block, so LIF misfit is absorbed as input-current noise.
- **Some posteriors press against hard bounds.** τ_a sits at 500 ms at k = 1; reset sits at ±10 mV with the 100 ms mask.
- **The recording-noise nuisance bounds were calibrated on synthetic data and are too tight** for real, roughly 1/f noise. ρ sat on its upper bound.
- **A model-discrepancy (voltage-error) term was tried and rejected by the data.** It was pushed to its 0.02 mV floor every time. It stays in the code, switched off.

## A1. Recording-noise nuisance bounds (amends v2.0 §1.2)

| Coordinate | v2.0 | v2.1 |
|---|---|---|
| `log_sd` | `N(0, se_log_sd²)` truncated to `[−0.32, +0.32]` | same prior, truncated to **`[−2.0, +2.0]`** |
| `ρ` | `N(ρ̂, se_ρ²)` truncated to `ρ̂ ± 0.15` (within [0, 0.95]) | same prior, truncated to **`ρ̂ ± 0.40`** (within [0, 0.95]) |

The priors (centres and SDs from the calibration-only d2 estimator) are unchanged; only the hard truncation widens.

## A2. Sampler (amends v2.0 §4.1–4.3)

1. **Importance sampling first.** The v2.0 shared-draw Laplace + anchored importance sampler runs unchanged (two pilots, final N = 16,384). If every arm reaches ESS ≥ 200, its result is used, exactly as in v2.0.
2. **Tempered SMC fallback.** If any arm falls below ESS 200 and the calibration evidence has at least one detected spike, a tempered sequential Monte Carlo sampler runs instead. For the whole fit, all arms are then taken from the SMC result.
   - **Reference target:** L(z) · p_ref(z), where p_ref is the equal mixture of all arm priors.
   - **Path:** geometric, π_β ∝ q(z)^(1−β) · (L(z) p_ref(z))^β, from the final v2.0 proposal mixture q (β = 0) to the reference target (β = 1).
   - **Temperatures:** each next β is chosen so the incremental-weight ESS is 50% of the particles, followed by systematic resampling.
   - **Moves:** random-walk Metropolis inside the v2.1 bounds, with covariance (2.38²/d) · scale² · particle covariance. The scale adapts toward 23.4% acceptance. Moves repeat until the mean number of accepted moves per particle reaches 5 at each intermediate temperature (at most 60 moves) and 20 at β = 1 (at most 200 moves).
   - **Replicas:** 4 independent replicas of 4,096 particles each (16,384 pooled), with at most 80 stages.
3. **Arms from SMC.** Each arm is importance-reweighted from the pooled particles by p_arm / p_ref. Arms therefore still share every draw, as in v2.0.
4. **SMC gate (replaces the ESS gate for SMC fits).** For each of the 7 transferred coordinates:

   mixing ESS = replicas × (pooled variance) / (variance of the 4 replica means), capped at 16,384.

   - `mixing_ess` is the minimum over the 7 coordinates.
   - An arm's gate ESS is its p_arm / p_ref importance ESS × mixing_ess / 16,384.
   - An arm passes if every replica reached β = 1 and its gate ESS ≥ 200.
   - Failed fits are reported, never scored, and never refitted with other settings, as in v2.0.
5. **Silent calibration** (no detected spike): there is no SMC fallback. The v2.0 importance sampler's result and gate apply unchanged.

## A3. D1 clock (amends v2.0 §6.1)

NWB `starting_time` in this Allen NWB-1 file is rounded to 256 s steps, so it cannot time sweeps. **v2.1 defines the D1 clock as recording order:** t = (sweep number − sweep number of the first calibration sweep), in units of one sweep step. Held-out sweeps are extrapolated to their own t. β is cell-local, so its unit (mV per sweep step) never crosses cells. The prior N(0, 3²) and bound ±5 are unchanged, now per sweep step. No cohort metadata needs to be read to apply this rule.

## A4. Model discrepancy (documented negative result)

`src/e0b_v21.py` keeps an inferred white voltage-error SD (`discrepancy=True`). It is **off** in v2.1, because on `469803127` the data pushed it to its 0.02 mV floor in every fit and it lowered the fit quality.

## A5. Evidence

**Development cell `469803127`, v2.0 Step 1b repeated with v2.1** (`results/e0b_step1b_dev_v21.json`, `scripts/e0b_step1b_dev.py full v21`, 48 min wall clock on 7 processes). All 12 arm fits pass, against 1 of 12 under v2.0:

| Budget | Mask | Drift | Sampler | v2.0 IS ESS (W) | v2.1 gate ESS (W / W_weak) | SMC mixing ESS | Replica spread (max, SD units) |
|---|---|---|---|---:|---:|---:|---:|
| k = 1 | 50 ms | D0 | SMC | 6 | 819 / 819 | 819 | 0.17 |
| k = 1 | 100 ms | D0 | SMC | 5 | 1,223 / 1,230 | 1,230 | 0.13 |
| k = 2 | 50 ms | D0 | IS (wide bounds) | 209 | 209 / 215 | — | — |
| k = 2 | 100 ms | D0 | SMC | 2 | 653 / 653 | 659 | 0.18 |
| k = 2 | 50 ms | D1 | SMC | 184 | 4,704 / 4,706 | 4,710 | 0.06 |
| k = 2 | 100 ms | D1 | SMC | 1 | 671 / 672 | 678 | 0.17 |

**Held-out Noise 2 forecasts (W arm; W_weak is within 0.01 skill).** Skill is against B2.

| Budget | Mask | Drift | Skill vs B2 | Predicted / observed spikes (56, 58, 60) |
|---|---|---|---:|---|
| k = 1 | 50 ms | D0 | −0.01 | 32 / 23, 28 / 16, 29 / 14 |
| k = 1 | 100 ms | D0 | −0.10 | 33 / 23, 29 / 16, 30 / 14 |
| k = 2 | 50 ms | D0 | +0.31 | 16 / 23, 10 / 16, 12 / 14 |
| k = 2 | 100 ms | D0 | +0.19 | 19 / 23, 13 / 16, 15 / 14 |
| k = 2 | 50 ms | D1 | +0.32 | 16 / 23, 9 / 16, 10 / 14 |
| k = 2 | 100 ms | D1 | +0.26 | 18 / 23, 9 / 16, 8 / 14 |

At k = 1 the only calibration sweep (55, 38 spikes) is the cell's most excitable, so the forecasts over-predict. D1 at k = 2 infers β ≈ +0.24 mV per sweep step (90%: −0.23 to +0.72) at 50 ms, a weak drift toward lower excitability.

**Synthetic no-harm check** (`results/e0b_v21_noharm.json`; fresh namespace `v21-noharm-01`; 6 archetypes × 2 cells × {continuous, quarter, correlated_mix, glif_full} × k = 1, 2; N = 16,384; W and W_weak):
- v1.8 and v2.1 both pass 192 of 192 arm fits.
- 170 of 192 fits give identical ESS; the other 22 move only through the wider noise bounds.
- Mean CRPS is identical to 4–5 digits in every condition.
- 90% truth coverage is identical on all 7 transferred coordinates.
- The SMC fallback was never triggered at N = 16,384.

**Synthetic SMC correctness check** (`results/e0b_v21_smccheck.json`; SMC forced on 42 cases and 84 arm fits at 2,048 particles per replica, half the adopted size, compared with v2.1 importance sampling on the same cases):
- Both samplers pass 84 of 84.
- The SMC posterior means differ from IS by at most 0.062 IS-posterior SD (median 0.013).
- The SMC/IS posterior-SD ratio is 0.97–1.02 (5th–95th percentile).
- Mean CRPS differs by −0.014%, and truth coverage is the same.
- Mixing ESS is at least 1,408.

**Threshold jitter in forecasts (choice 3 development check; not adopted).** `src/e0b_v21.forecast_jitter` redraws the threshold after each simulated spike from N(gap, thresh_sd²), using each draw's inferred thresh_sd. With thresh_sd = 0 it reproduces the hard-threshold forecast exactly (test).

- **Development cell** (`results/e0b_v21_jitter_dev.json`; same posterior draws for both forecast kinds; SMC fits at 2,048 per replica):
  - CRPS is lower with jitter in all 4 fits (k = 2 / 50 ms: −5.7%; k = 2 / 100 ms: −16.0%; k = 2 / 50 ms D1: −4.9%; k = 1 / 50 ms: −0.9%).
  - The 90% coverage of total counts does not improve (4 of 12 hard, 3 of 12 jitter), and predicted counts fall further below observed.
- **Synthetic** (`results/e0b_v21_jitter_synth.json`; fresh namespace `v21-jitter-01`; 6 archetypes × {continuous, glif_full, escape_full, adex_full} × k = 1, 2; 48 forecasts per condition):
  - No change on LIF, GLIF or AdEx (CRPS within ±0.2%, same coverage).
  - Worse on soft escape-noise cells: CRPS +0.9%, coverage 0.75 → 0.65.

Jitter therefore improves bin-level timing dispersion on this real cell but does not fix the count overconfidence. It is not adopted as primary.

**Cost.** An SMC fit takes 12–48 min on one core. The 8 source cells and 4 + 3 target cells (Steps 2–5) remain feasible in parallel on 16–20 workers. Expect hours, not the under 1 hour that v2.0 §8 estimated.

## A6. Known limitations exposed by Step 1b under v2.1

1. **The spike-count forecasts are overconfident.** Across the 18 held-out forecasts of the W arm (6 fits × 3 sweeps), the observed count fell inside the predicted 90% interval only 5 times. This is the under-dispersion that v2.0 §6.5 named as the trigger for its soft-threshold (C2) sensitivity, so that sensitivity becomes **required** in Step 3. It is implemented as the threshold-jitter forecast (choice 3).
   - Adding the inferred threshold jitter to the forecasts did not fix it (§A5).
   - **Sweep-level excitability offsets did not fix it either** (exploratory; `results/e0b_v21_offsets_dev.json`, option `sweep_offsets=True`, off by default). At k = 2 each calibration sweep's threshold gets δ_s ~ N(0, τ²) with τ inferred, and held-out forecasts draw a fresh δ:
     - The data keep τ small: median 0.26 mV (90%: 0.11–1.21) at 50 ms, and 0.17 mV at 100 ms.
     - CRPS changes by only −0.4%, and coverage is unchanged (1 of 3 and 2 of 3).
     - Two calibration sweeps do not identify sweep-to-sweep variability. The calibration sweeps' different counts (38, 18) are explained through the voltage-driven state.
   - The overconfidence therefore stays a **declared limitation of the compact LIF** for v2.1. It affects every arm through the same forecaster. The primary E0 comparison is paired, at equal evidence.
2. **One calibration sweep cannot see within-session drift.** On this cell that made k = 1 lose to B2. This is a property of the cell and the budget, not a sampler failure. It is reported, not tuned away.
3. **The development cell has been used to choose the v2.1 settings.** It was already fully exposed in E0a and is not a cohort cell. No cohort result informs v2.1.

## A7. Open choices for owner adoption (recommended first)

| # | Choice | Recommended | Alternative |
|---|---|---|---|
| 1 | Sampler | IS first; tempered SMC fallback with the mixing-ESS gate of §A2 | SMC for every fit (≈ 10–25× slower; identical results where IS passes) |
| 2 | D1 clock | Recording order (§A3) | Audit cohort NWB `starting_time` metadata first (reads cohort metadata, not responses; needs an exposure log entry) |
| 3 | Forecast under-dispersion | Keep hard-threshold forecasts as primary. Report threshold-jitter forecasts (`forecast_jitter`) as a required Step 3 sensitivity, standing in for v2.0 §6.5's C2 sensitivity. Declare overconfidence a known limitation; the primary E0 comparison (S vs W at equal evidence) is paired and uses the same forecaster for every arm. | Hold Step 2 until a model change fixes count coverage on `469803127` (a v2.2). Threshold jitter and sweep-level offsets have already been tried without success (§A5–A6). |
| 4 | Next step after adoption | Step 2: fit the 8 cohort source cells (first cohort exposure, logged first) | One more development-cell check of choice 3 before Step 2 |
