# E0b v1.7 synthetic causal-scarcity and measurement-uncertainty protocol

15 December 2026. Strictly synthetic — no cohort responses, real recordings, or frozen document edits. Keep all earlier protocols and confirmation runs intact. Use `v17-dev` for development and `v17-confirm-01` once for confirmation. No post-confirmation tuning or replacement of failed cases. Base population laws, five prior arms (`W`, `S`, `S-`, `S+`, `Sx3`), held-out simulation settings, and CRPS scoring helpers follow the [v1.6 protocol](e0b_v16_plan.md) unless explicitly extended below.

## 1. Fresh synthetic cohort and anti-leakage contract

Generate six fresh independent groups (two base, two fast, two slow adaptation families), eight source cells and three target cells per group (66 fresh identities), plus one fresh calibration waveform and one fresh prediction waveform per group (12 fresh base inputs). Audit SHA256 hashes of all base inputs and parameter identities against v1.3–v1.6 runs and `v17-dev` to confirm complete disjointness.

## 2. Information scarcity and causal mechanism

To separate spike availability from stimulus amplitude, neuronal excitability, and weak-prior censoring geometry:

1. **Separate firing-transition pilot.** For each target identity, run seven independently seeded simulations (`R.seed(*key, "pilot", rep)`, `rep = 0..6`) under continuous single-OU noise with automatic bracket expansion (`[0.1, 1.6]`, expanding up to `6.4` or down to `0.01` if needed) and 10 bisection steps to find each realization's spike-onset amplitude scale. Lock `level` to the median of the seven onset thresholds. Pilot realizations never enter calibration, prior learning, or held-out scoring; inference arms receive only the known input current waveform and never know how `level` was selected.
2. **Repeated fixed-input measurements (`near0`..`near4`).** Generate five independent first-sweep realizations (`rep = 10..14`) at the locked `level`, sharing an identical full-strength second calibration sweep (`rep = 1`) and identical held-out prediction sweeps (`calibration = False, rep = 0, 1`) with `quarter` (25% first input) and `continuous` (100% first input).
3. **Pre-declared repeated-measures analyses (budget `k = 1`, with `k = 2` check):**
   - **Within-neuron spike availability at fixed amplitude:** Restrict to discordant targets (at least one silent `0`-spike and one active `>= 1`-spike repeat among `near0..near4`). Average raw paired CRPS gain (`CRPS_W - CRPS_S`) within each target's silent repeats and active repeats separately so every discordant neuron receives equal weight (`n <= 18`, clustered across 6 groups). Report mean within-neuron shift (`silent - active`), win count, exact paired sign / Wilcoxon check, leave-one-group-out range, and descriptive split by `0`, `1`, and `2+` detected spikes.
   - **Within-neuron amplitude / one-sided censoring contrast holding silence fixed:** Compare `quarter` (25%, silent) against silent `near` repeats (higher amplitude, still `0` spikes) on the exact same neurons. Report posterior mean biases of `W` and `S` in `gap_mv`, `a_pa`, `tau_a_ms`, and `predicted_spikes`, plus shifted-prior controls (`S-`, `S+`, `Sx3`), to quantify how much silent-sweep gain reflects unidentifiability versus one-sided threshold-censoring asymmetry under the uniform weak prior.
   - **Excitability association:** Report correlations across the 18 targets between target-level S gain and `level`, true `gap_mv`, true `a_pa`, true `r_mohm`, and held-out spike count.

## 3. Recording-noise uncertainty propagation and stress tests

Development checks on `v17-dev` established two causes of v1.6 undercoverage: (i) first-difference MAD variograms (`src/e0b_v14.py`) suffer positive slope bias from $V'(t)\,\Delta t$ (+0.85% on white noise, +4.1% up to +18.5% on correlated $\rho = 0.65$), inflating both $\hat{\rho}$ and `block_sd`; and (ii) fixing plug-in $\hat{\rho}$ while only varying `log_sd` still severely undercovers under stronger correlation ($\rho = 0.80$) and compound correlated mixtures.

The v1.7 `joint` model (`src/e0b_v17.py`) implements:
- **Calibration-only second-difference estimator:** 98%-trimmed variances of stride-1 and stride-2 second differences ($y_{t+2s} - 2y_{t+s} + y_t$, calibrated by exact central-98% standard normal variance `0.8734649911150023`), solving $R(\rho) = (1+\rho)(3-\rho^2)/(3-\rho)$ on `[-0.1, 0.95]`, with gated white `block_sd` when $\hat{\rho} \le 0.15$ and 10-chunk empirical SEs (`se_log_sd`, `se_rho`).
- **Joint measurement inference:** Pool estimates across available calibration sweeps only. Always infer a log block-SD multiplier on `[-0.32, +0.32]` with prior SD `max(0.08, 2 * se_log_sd_pooled)`. Whenever pooled $\hat{\rho} > 0.15$, also infer $\rho$ jointly on `[max(0, rho_hat - 0.15), min(0.95, rho_hat + 0.15)]` with prior centered at $\hat{\rho}$ and SD `max(0.025, 2 * se_rho_pooled)`.
- **Posterior-preserving proposal upgrades:** `df = 6` multivariate-t proposals; neutral `log_sd = 0` initialization for mixture/switching modes; four fast-timescale ridge anchors (`0.58, 0.90, 1.45, 2.35` ms along $\sigma^2 f \tau_{\text{fast}} \approx \text{const}$) for `mixture`; and exact 90%/10% right-truncated silent gap proposal (`gap_floor = max(peaks) - mode_el - 2.0` mV, 10% full-box defensive branch) to preserve high ESS under near-threshold censoring.

**Matched three-way method comparison (`REFERENCE`):** On six conditions — `continuous`, `random_mix`, `offgrid`, `correlated` ($\rho = 0.65$), `correlated_high` ($\rho = 0.80$), and compound `correlated_mix` (`random_mix` + $\rho = 0.65$) — compare:
1. `joint` (v1.7 second-difference front end + joint `(log_sd, rho)` propagation),
2. `plugin` (v1.6 first-difference plug-in reference `src/e0b_v16.py`), and
3. `oracle` (exact generating `(block_sd, rho)` plugged into `src/e0b_v16.py`),
all using identical generated raw traces, held-out outcomes, and shared group-level learned priors from `joint` sources.

**Additional stress conditions (`joint`):**
- `variable_switch`: on-grid switching interval in `{400, 600}` ms with `t4` innovations;
- `offgrid_switch`: out-of-grid switching interval drawn from `{320, 450, 700}` ms with `t4` innovations, deliberately outside the `{400, 500, 600}` ms screened grid;
- `gradual`: ramped reset edges (6–18 steps wide), ramp-corrected.

## 4. Integrity, diagnostics, and reporting rules

- Confirmation settings: `16,384` final draws per fit, `ESS >= 200`, 8/8 valid source gate per group, 200 forecast simulations per held-out sweep, 16 worker processes with single-threaded BLAS (`OPENBLAS/OMP/MKL_NUM_THREADS = 1`).
- Never drop or replace failed fits, exceptions, or optimizer warnings; withhold incomplete panel contrasts while reporting all raw rows and failures plainly.
- Report empirical central 90% coverage, bias, and MAE for all physical parameters, all noise-model parameters (`time_ms`, `fast_ms`, `slow_ms`, `fast_share`), and inferred recording parameters (`block_sd`, `rho`) at both `k = 1` and `k = 2`.
- Keep all cohort files closed and all earlier confirmation runs untouched.
