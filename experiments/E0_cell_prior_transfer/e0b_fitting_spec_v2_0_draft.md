# E0b fitting specification: v2.0 (DRAFT for owner review and adoption)

**Status:** **DRAFT** prepared 2026-12-16 after completion of the final synthetic validation round (`v18-confirm-01`), per the owner directive of 16 December 2026. This document **does not modify** frozen `qc_rule.md` v1.0, `noise_process.md` v1.0, or `e0b_fitting_spec.md` v1.1. **Cohort responses remain closed** until the project owner reviews and adopts v2.0 (recording the adoption and LF-normalized SHA256 in `DECISIONS.md`) and explicitly authorizes Step 2 (source-cell fits).

---

## 0. Why v2.0 replaces v1.1 (synthetic evidence summary, `v1.2–v1.8`)

Step 1 of `e0b_fitting_spec.md` v1.1 (the synthetic known-truth check) revealed two blockers that prevented advancing to cohort recordings under v1.1:
1. **Tempered PMC stalled under v1.1** (`ESS = 1–2` at round 40 even on voltage-only and noise-free toy controls; `results/e0b_synthetic_smoke.json`).
2. **AR(1) passive residuals and fixed `τ_n = 5 ms` biased physical recovery** (`tau_m` MAE `3.25 ms`, `0/9` coverage under altered OU timescale; `e0b_v13_validation.md`, `e0b_v13_factorial_report.md`).

Six locked, fresh synthetic confirmation studies (`v13-confirm-01` through `v18-confirm-01`, all strictly synthetic, zero cohort access) iteratively resolved these blockers and validated the consolidated v2.0 method (`src/e0b_v18.py`):

| Component | Adopted v1.1 | Proposed v2.0 (`src/e0b_v18.py`) | Synthetic validation evidence |
|---|---|---|---|
| Likelihood | Synthetic Poisson count likelihood (`M = 32`) + 0–10.02 s AR(1) voltage | Full-sweep 1 kHz linear-Gaussian OU Kalman filter with observed-event adaptation replay + silent-sweep peak censoring | `v13`–`v18`: deterministic exact Kalman loglik (zero MC likelihood noise); `tau_m` MAE `3.25 → 0.41 ms`; beats `B2` by `+10.7%–29.2%` even under `AdEx+AP`, `GLIF+thresh`, `Escape` mismatch |
| Input noise covariance | Fixed single OU `τ_n = 5 ms` (`noise_process.md` v1.0) | Calibration-only family selection (`single`, 2-component `mixture`, alternating `switching`; ΔLL ≥ 8 over `single`) with continuous inferred timescale(s); fixed `τ_n = 5 ms` retained as sensitivity | `v14`–`v18`: restores `tau_m` coverage from `2/18` → `15–18/18` under mixed/switching noise; `2.1%` false-switch rate on single OU; clean fallback to `mixture` on off-grid switching (`18/18`) |
| Recording noise | Profiled AR(1) on passive residuals | Unbiased 2nd-difference 98%-trimmed variogram (`d2`) + joint Bayesian inference of `(log_sd, rho)` (with `rho` inferred when pooled $\hat{\rho} > 0.15$) | `v17`–`v18`: cuts `block_sd` slope bias 10× (white) and 3×–4× (correlated); matches known-measurement oracle coverage across $\rho = 0, 0.65, 0.80$ and `correlated_mix` (`fast_ms` `16–17/18`, `block_sd` `16–18/18`, $\rho$ `17/18`); `+0.12%–0.23%` bias even with `+30 mV` AP peaks |
| Reset potential | Fixed at `E_L` | Cell-local non-transferred nuisance `reset − E_L ∈ [−10, min(10, gap)]` mV (uniform conditional on `gap`) | `v13`, `v18`: eliminates `+8 mV` reset-mismatch bias without transferring reset across cells |
| Threshold crossing noise | None (hard crossing in forward sim) | Calibration-gated adaptive `thresh_sd ∈ [0.15, 6.0]` mV (inferred when calibration `n_events >= 4`, else `0.25 mV`) | `v18`: tracks sharp LIF (`0.20 mV`), AdEx (`0.33 mV`), GLIF (`0.89 mV`), Escape (`2.5 mV`); zero cost on sharp LIF (`−0.01%` to `+0.07%`); 5× higher min-ESS on soft Escape sources (`5,548` vs `1,118`) |
| Spike detection & masking | `src/spikes.py`, mask `−2..+100 ms` | `src/spikes.py` (`20 V/s`, peak ≥ −30 mV) at native rate; primary mask **`−3..+50 ms`** (`+100 ms` sensitivity) | `e0a` (`134/134` match to Allen); `v18` (`1.000/1.000` recall/precision, `0.073 ms` MAE on `AdEx+AP`; `50 ms` vs `5 ms` mask within `±0.4%` CRPS) |
| Sampler | Tempered PMC (`N = 1,000`, ≤ 40 rounds) | Shared-draw Laplace + ridge-anchored importance sampling (`8` adaptation, `4` fast-timescale, `4` data-driven reset anchors when `sd(reset) > 1.5 mV`, exact 90/10 right-truncated silent gap proposal, 2 pilots `1024/2048`, `N = 16,384` final, `df = 6`) | `v17`: `2,748/2,748` passed (`min ESS = 1,468`); `v18`: `384/384` sources (`min ESS = 780`), `378/378` D1 fits (`min ESS = 1,615`), `684/684` (`100%`) on `W`, `S`, `Sx3`, `683/684` (`99.85%`) on `W_weak` |
| Weak reference prior | Uniform `W` on `F.SPACE` | Primary `W` (continuity with `protocol.md`) **paired with required co-reference `W_weak`** (non-uniform: `gap ~ t_7(25, 8)` truncated to `[5, 45]` mV + shifted log-uniform `A ~ 1/(A + 10)` on `[0, 300]` pA) | `v17`–`v18`: `W`'s flat `[5, 45]` mV wall and `150 pA` linear midpoint inflated near-threshold silent transfer (`+7.7% → +14.4%`); `W_weak` eliminates that artifact (`+5.4% → +6.7%`, $p = 0.39$) while confirming genuine silent transfer across all 6 archetypes (`+6.91%`, $p = 2.5\times 10^{-4}$) |
| Drift sensitivity `D1` | Uniform `β ∈ [−β_max, β_max]` in synthetic likelihood (`k = 2`) | Joint Kalman `θ(t) = θ_0 + β·t` (`k ≥ 2, n_events ≥ 2`, `β ∈ [−β_max, β_max]` with `N(0, 3.0^2)` prior, default `β_max = 5.0` mV/min) applied to spiking events & silent censoring, extrapolated per particle to held-out `starting_time` | `v18`: zero penalty on `zero_drift` (`+0.21%–0.46%`, `16/18` cov); `+5.23%–6.02%` (`+11.2%–11.8%` at `t=3`, `18/18` cov) on `drift_linear`; `+4.84%–5.09%` (`+8.7%–9.0%` at `t=3`) on E0a-like `drift_decel` |

---

## 1. Model and parameters

Compact adaptive LIF with input-current OU noise, driven by `stimulus + bias` current (`qc_rule.md` v1.0, Part 0). Integration remains at 10 kHz with boxcar-averaged input, 2 ms refractory clamp, 1 s lead-in at steady state, and **no target-voltage initialization** in any arm or budget.

### 1.1 Transferred biological coordinates (`F.SPACE`, 7 parameters)

Unchanged from `protocol.md` and `e0b_fitting_spec.md` v1.1:

| Index | Parameter | Support | Inference coordinate | Transferred in `S`? |
|---:|---|---|---|---|
| 0 | `τ_m` | 3–80 ms | `log10(ms)` | Yes |
| 1 | `R` | 20–1,000 MΩ | `log10(MΩ)` | Yes |
| 2 | `E_L` | −90 to −45 mV | linear (mV) | Yes |
| 3 | `gap = θ_0 − E_L` | 5–45 mV | linear (mV) | Yes |
| 4 | `τ_a` | 10–500 ms | `log10(ms)` | Yes |
| 5 | `A` | 0–300 pA | linear (pA) | Yes |
| 6 | `σ` (total OU SD) | 0–200 pA | linear (pA) | Yes |

### 1.2 Cell-local nuisance coordinates (never transferred across cells)

| Parameter | Support / prior | When active |
|---|---|---|
| `reset − E_L` | Uniform on `[−10, min(10, gap)]` mV conditional on `gap` | Always (index 7) |
| OU covariance coords | `single`: `log10(τ_n) ∈ [log10(2), log10(12)]` ms; `mixture`: `log10(τ_fast) ∈ [0.5, 3.5]`, `log10(τ_slow) ∈ [9, 36]`, `f ∈ [0.15, 0.85]`; `switching`: `log10(τ_fast), log10(τ_slow)` with period ∈ `{400, 500, 600}` ms | Conditional on selected family (`k ≥ 1`); `k = 0` predicts with `single, τ_n = 5 ms` |
| `log_sd` (recording-noise scale multiplier) | `N(0, se_log_sd^2)` truncated to `[−0.32, +0.32]` (`se_log_sd = max(0.08, 2·SE_chunk)`) | Always at `k ≥ 1` |
| `ρ` (10 kHz AR(1) recording-noise corr.) | `N(ρ_hat, se_rho^2)` truncated to `[max(0, ρ_hat−0.15), min(0.95, ρ_hat+0.15)]` (`se_rho = max(0.025, 2·SE_chunk)`) | When pooled $\hat{\rho} > 0.15$ |
| `log10(thresh_sd)` (crossing jitter SD) | `N(log10(0.45), 0.55^2)` truncated to `[log10(0.15), log10(6.0)]` mV | When calibration `n_events >= 4` (else fixed `0.25 mV`) |
| `β` (linear threshold drift, `D1` only) | `N(0, 3.0^2)` truncated to `[−β_max, +β_max]` mV/min (default `β_max = 5.0`) | `D1` sensitivity at `k ≥ 2` and `n_events >= 2` |

*Relation to frozen `noise_process.md` v1.0:* Allowing inferred/flexible OU covariance replaces v1.0's fixed `τ_n = 5 ms` as the primary v2.0 likelihood; fixed `τ_n = 5 ms` is retained as a pre-registered sensitivity comparison. Adopting v2.0 explicitly authorizes this amendment (logged in `DECISIONS.md`).

---

## 2. Evidence per arm and budget

Identical to `e0b_fitting_spec.md` v1.1 §2:
- **Sweep selection:** Strictly via `src/e0b.select_sweeps` from locked `eligibility_lock_raw.json`. Development cell `313861828` runs at budgets `0` and `1` only.
- **Source cells (8 cells):** First two passing Noise 1 sweeps define each source cell's fit under `W` and learn `S`. Source Noise 2 sweeps are used only for `B1` and per-source posterior predictive checks—never for learning `S`.
- **Target cells (4 development, 3 pilot test):** Budgets `k = 0` (stimulus + bias only), `k = 1` (first passing Noise 1 sweep), `k = 2` (first two passing Noise 1 sweeps). All passing Noise 2 sweeps are withheld for scoring.
- **Audited override preserved:** `src/nwb1.AUDITED_SCALING_OVERRIDES` for source specimen `395785266` remains intact.

---

## 3. Preprocessing and likelihood

1. **Downsampling & spike detection (calibration sweeps only):**
   - Detect action potentials at native acquisition rate (50 or 200 kHz) using validated `src/spikes.py:detect_spikes` (`dvdt_threshold = 20 V/s`, `min_peak_v = −0.030 V`, `smoothing_s = 25 µs`), matching Allen spike times (`e0a_report.md` §7).
   - Boxcar-average `stimulus + bias` and recorded voltage from sweep start to `layout.scored_stop` to 10 kHz (and 1 kHz block means for Kalman voltage observations). Map native threshold-crossing times `t_sp` to 10 kHz event flags (`events[round(t_sp * 1e4) - 1] = True`).
   - Mask 1 kHz voltage samples within **`−3 ms` to `+50 ms`** of every detected spike (`before = 0.003`, `after = 0.050`); report masked fraction per sweep. (`−3 ms` to `+100 ms` is run as a development sensitivity check.)
2. **Calibration-only recording-noise estimation (`src/e0b_v17.py:estimate_recording_noise`):**
   - Estimate `(raw_sd, rho, block_sd)` and 10-chunk empirical SEs from the 10 kHz calibration voltage trace using 98%-trimmed second differences at strides 1 and 2 (`_TRUNC98_VAR = 0.8734649911150023`), cancelling linear membrane slope and excluding action potentials.
3. **Kalman event-replay likelihood (`src/e0b_v18.py:criterion`):**
   - Exact discrete-time Kalman filter over `[V − E_L, R·η_fast, R·η_slow]` (plus exact AR(1) block-average observation-error covariance when $\rho > 0.15$) on all unmasked 1 kHz voltage blocks over the full sweep (`0` to `scored_stop`).
   - Observed spike events replay deterministic adaptation increments `a ← a + A`, enforce the 2 ms refractory reset `V = E_L + reset_mv`, and contribute a Gaussian threshold-crossing observation `gap + β·t_sweep − V ~ N(0, p_VV + thresh_sd^2)`. No duplicate count likelihood is added.
   - Completely silent sweeps (`0` detected events) contribute a single soft peak-voltage lower bound `log_ndtr((E_L + gap + β·t_sweep − V_peak) / hypot(thresh_sd, block_sd))`.
4. **Family selection:** Fit Laplace modes for `single`, `mixture`, and `switching` (screening periods `400, 500, 600` ms) on calibration sweeps only; choose `single` unless the best alternative exceeds `single` by at least `8.0` log-likelihood units.

---

## 4. Inference, convergence gates, and prediction

Identical shared-draw importance sampling for every arm (`src/e0b_v18.py:estimate`):
1. **Proposal construction:** Laplace mode with bound-aware inward-slope push (`cov @ push`), plus 8 adaptation decay anchors (`11–450` ms), plus 4 fast-timescale ridge anchors (`0.58, 0.90, 1.45, 2.35` ms) when `family == "mixture"`, plus 4 linear reset-voltage ridge anchors (`−7, −2, +3, +7.5` mV) when `not silent` and `sqrt(cov[7,7]) > 1.5 mV`.
2. **Adaptation & final sampling (separated RNG streams):** Two pilot importance rounds (`1,024` and `2,048` draws, pilot weight cap `0.025` for covariance fitting only), followed by a single independent final draw of **`N = 16,384`** particles from the `df = 6` multivariate-$t$ mixture. On silent sweeps (`n_events == 0`), unidentifiable coordinates `(gap, tau_a, A, reset)` are drawn from an exact normalized mixture of the arm priors using the 90%/10% right-truncated `gap_floor` proposal. Final importance weights are never clipped.
3. **Convergence gate (unchanged):** A fit passes iff `ESS >= 200.0` and all weights are finite. Failed fits are reported honestly with their ESS and diagnostics; settings are never loosened per cell. If any of the 8 source cells fails `ESS >= 200`, source-prior learning is blocked until resolved at the specification level.
4. **Prediction:** Using shared resampling indices across arms (`M_forecast = 200` draws), simulate each withheld Noise 2 sweep forward at 10 kHz with independently seeded OU noise (`single`/`mixture`/`switching` matching the fitted family; for `D1`, shift each particle's `gap` by `+ β_i · (t_pred − t_ref)` in minutes) and score 20 ms raw spike counts via `src/e0b.score_target` against `B0`, `B1`, `B2`, and `rate_only`. Predicted vs. observed spike counts are always reported per sweep.

---

## 5. Priors and hierarchical learning

All priors share identical support `F.SPACE`:
- **`W` (Primary weak reference):** Uniform in `F.SPACE` coordinates (continuity with `protocol.md` and v1.1).
- **`W_weak` (Required non-uniform weak co-reference):** `gap ~ StudentT(df=7, loc=25.0, scale=8.0)` truncated to `[5, 45]` mV; `A ~ shifted log-uniform 1/(A + 10)` on `[0, 300]` pA; uniform on the remaining 5 coordinates (`log10(τ_m)`, `log10(R)`, `E_L`, `log10(τ_a)`, `σ`). Prevents flat uniform-box upper-wall censoring artifacts without peeking at any cohort population.
- **`S` (Hierarchical source prior, `src/e0b_v13.py:source_prior`):** Learned from the 8 valid source `W` posteriors by exact 512-point grid marginalization over each coordinate's population spread (half-normal hyperprior, scale = support width / 4) and truncated Gaussian population center, moment-matched to independent Student-$t$ ($\nu = 7$) truncated to `F.SPACE`. Diagonal covariance (limitation declared).
- **`S−` (Required negative-transfer control):** `S` shifted `+2 τ̂` in `gap` and `A` (lower excitability).
- **`S+` (Opposite-direction mismatch control):** `S` shifted `−2 τ̂` in `gap` and `A` (higher excitability).
- **`S×3` (Required widened fallback):** `S` scales multiplied by `3`, truncated to `F.SPACE`.

---

## 6. Sensitivity analyses (pre-registered)

1. **`D1` linear excitability drift (`k = 2`, primary sensitivity from `noise_process.md` v1.0):** Uses NWB `starting_time` (minutes relative to calibration sweep 0) for each sweep; fits `β` jointly with all parameters and extrapolates per particle to each Noise 2 sweep's `starting_time`. At `k = 1`, `D1` is reported as N/A (never relabelled `D0`).
2. **`W_weak` co-reference:** Reported alongside `W` for every budget (`0, 1, 2`) and arm.
3. **Biological mask width sensitivity (`development` stage):** Compare `−3..+50 ms` against `−3..+100 ms` on development cells before Step 4 freeze.
4. **Fixed `τ_n = 5 ms` comparison:** Run on development cells to quantify real-recording benefit of flexible OU covariance vs. `noise_process.md` v1.0 fixed `5 ms`.
5. **Optional `C2` escape-noise sensitivity:** Retained as a declared sensitivity if development-cell diagnostics show hard-threshold C1 forecasts under-disperse timing reliability (`noise_process.md` v1.0 §3).

---

## 7. Order of work, cohort latch, and tunable development settings

1. **Step 1 — Synthetic validation:** **COMPLETE** (`v13-confirm-01` through `v18-confirm-01`; no further synthetic versions per 2026-12-16 owner directive).
2. **Step 1b (Recommended before unlocking cohort) — Adapter & real-spectrum check on already-exposed development specimen `469803127`:** Verify NWB→10 kHz adapter, `d2` real-recording noise diagnostics (`rho`, `block_sd`, `1/f` residual check), `50 ms` vs `100 ms` AP masking, `D0` vs `D1` on its 38 → 9 drift trajectory, and ESS on this non-cohort cell (already fully inspected in E0a). Record in `DECISIONS.md`; zero cohort access.
3. **Step 2 — Source fits (8 eligible Scnn1a VISp4 source cells):** First cohort exposure; **log in `DECISIONS.md` before unlocking `allow_cohort_responses=True` for source cells only.** Record `μ̂`, `τ̂`, `B1`, per-source ESS, family selection, `d2` estimates, and Noise 2 predictive checks.
4. **Step 3 — Development cells (4 eligible cohort development cells; `313861828` at `k = 0, 1` only):** Log exposure in `DECISIONS.md` first. Run all arms (`W`, `W_weak`, `S`, `S−`, `S+`, `S×3`), budgets (`0, 1, 2`), and sensitivities (`D1`, `100 ms` mask, fixed `5 ms`). **Only the following settings may be tuned here, each logged in `DECISIONS.md` before Step 4:**
   - `mask_after` (`50 ms` vs `100 ms`),
   - `β_max` and `β` prior SD for `D1`,
   - `thresh_sd` event gate/bounds if real APs require adjustment,
   - `N` (only if `ESS < 200` on real recording noise),
   - the practical improvement threshold (protocol default `5%` relative CRPS).
5. **Step 4 — Freeze:** Record exact git commit, v2.0 spec SHA256, and all locked Step 3 settings in `DECISIONS.md`.
6. **Step 5 — Pilot test (3 eligible cohort pilot-test cells: `470098860`, `476129135`, `515202564`):** Run **once** after Step 4 freeze. No retuning, no exclusions, no replacement of failed fits.

---

## 8. Outcomes, expectation calibration, and known limitations

- **Primary outcome (unchanged from `protocol.md` / v1.1):** Paired change in mean 20 ms spike-count CRPS (`S` vs `W`, and co-reported `S` vs `W_weak`) at each budget (`0, 1, 2`), reported per cell (with raw paired difference, ratio of means, within-cell sweep spread, skill against `B0`, `B1`, `B2`, `rate_only`, predicted vs. observed spike counts per sweep, fit ESS/failures, and compute time). With 3 pilot-test cells, all test-set results are explicitly exploratory.
- **Pre-declared expectation calibration from v1.7/v1.8:** Under full-trace 1 kHz intracellular observation, synthetic confirmation predicts **large transfer at `k = 0`** (`+13%–29%`), **moderate genuine transfer on silent/subthreshold `k = 1` sweeps** (`+6%–7%` vs `W_weak`), and **small (`< 1–2%`) transfer on actively spiking `k = 1, 2` sweeps** because 19 s of subthreshold voltage plus observed crossings constrains the compact LIF tightly. Seeing `< 1–2%` at active `k = 1, 2` on real cells is therefore an expected mechanistic regime boundary, not a software bug.
- **Declared limitations:**
  1. Diagonal source covariance (8 cells cannot identify 21 off-diagonal correlations).
  2. Shared-proposal importance sampling can drop below `ESS = 200` on severely mismatched arms (`S−`, `S+`) when strong prior–likelihood conflict occurs (`15/17` misses in `v18-confirm-01` occurred on mismatched arms, vs `0/684` on `W`, `S`, `S×3`).
  3. Compact LIF surrogate can under-predict counts under strong exponential spike initiation (observed `−22%` on `AdEx+AP` while still beating `B2` by `+10.7%–19.7%`).
  4. Real patch-clamp electrode noise (`1/f` / multi-pole spectra) and multi-compartment dendritic currents are untested until Step 1b/Step 2; innovation residual diagnostics will be reported alongside all real fits.
  5. Linear `D1` extrapolation can mildly overshoot downward under decelerating drift (measured `−2.4` spikes on `t = 3` in v1.8 vs `D0`'s `+4.4` upward bias).
- **Estimated compute (16 workers, single-threaded BLAS, 31 GB RAM):** At ~40–85 s per cell–budget job (`N = 16,384`), 8 source cells (~3 min) + 4 development cells + 3 pilot-test cells (~15–25 min including `D1` and sensitivities) will complete in **under 1 hour total**, well within the 31 GB memory envelope.

---

## 9. Open choices for owner adoption

Before adopting v2.0 and logging adoption in `DECISIONS.md`, please confirm or adjust these four items (recommended defaults shown first):

| # | Choice | Recommended default | Alternative |
|---|---|---|---|
| 1 | Input noise covariance primary | Flexible OU (`single`/`mixture`/`switching`, ΔLL ≥ 8) primary; fixed `τ_n = 5 ms` as sensitivity | Keep fixed `τ_n = 5 ms` primary, flexible OU as sensitivity |
| 2 | Primary post-spike voltage mask | `−3..+50 ms` primary, `−3..+100 ms` sensitivity on development cells | `−3..+100 ms` primary (exact `e0b_fitting_spec.md` v1.1 window) |
| 3 | Weak reference reporting | `W` (uniform, `protocol.md` primary) **co-reported** with `W_weak` (non-uniform) in every table | `W_weak` primary, `W` sensitivity |
| 4 | Step 1b on already-exposed `469803127` | Run Step 1b adapter/spectrum/drift check on `469803127` first, then unlock Step 2 (8 cohort source cells) | Proceed straight to Step 2 (8 cohort source cells) upon v2.0 adoption |
