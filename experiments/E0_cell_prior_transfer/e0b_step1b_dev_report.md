# E0b v2.0 Step 1b: development cell 469803127 · 16 December 2026

**Result: Step 1b fails the convergence gate.** Of 12 arm fits, only one reached the required ESS ≥ 200: k = 2, 50 ms mask, `W_weak`, with an ESS of 204. The other 11 reached ESS 1–198. Under spec v2.0 §4.3 a fit below the gate is reported and never scored, and the settings may not be loosened per cell. This is a specification-level problem, so the fix belongs in a v2.1 draft for owner adoption. Cohort files stay closed.

Engineering check only: this cell was fully inspected in E0a, no cohort file was opened, and there are no source cells, so no S arm. Script: `scripts/e0b_step1b_dev.py`. Output: `results/e0b_step1b_dev.json` (N = 16,384; total run time 49 s).

## What works

- **Adapter.** Native-rate detection, the 10 kHz boxcar adapter and the 1 kHz blocks are consistent. Spike counts in the scored interval are 38 and 18 for calibration sweeps 55 and 57, and 23, 16 and 14 for held-out sweeps 56, 58 and 60. A detector run on the 10 kHz trace finds the same spike count as native detection. The scored interval aligns exactly with the 10 kHz and 1 kHz grids.
- **Masking.** The 50 ms mask removes 9.7% of samples in sweep 55 and 4.6% in sweep 57. The 100 ms mask removes 16.0% and 7.5%.
- **Run time.** Each fit took 19–46 s, well inside the spec's estimate.

## What fails

| Budget | Mask | Drift | Family | ESS W | ESS W_weak |
|---|---|---|---|---:|---:|
| k = 1 | 50 ms | D0 | mixture | 5.3 | 5.4 |
| k = 1 | 100 ms | D0 | mixture | 2.0 | 2.2 |
| k = 2 | 50 ms | D0 | mixture | 197.8 | **203.7 ✓** |
| k = 2 | 100 ms | D0 | mixture | 1.0 | 1.0 |
| k = 2 | 50 ms | D1 | mixture | 167.7 | 170.7 |
| k = 2 | 100 ms | D1 | mixture | 1.2 | 1.2 |

**Signs that the likelihood is far sharper than the model's real accuracy:**
- The log-likelihoods are huge: about 38,000 at k = 1 and 77,500 at k = 2.
- The estimated recording noise is tiny: block SD 0.016 mV, ρ ≈ 0.56.
- At k = 1 the adaptation time constant sits on its 500 ms upper bound.
- The fitted reset (+9.7 mV above E_L) sits near its upper bound. This matches the visualiser observation that the real cell stays just under threshold between spikes instead of resetting to rest.
- The fitted gap (35–39 mV) differs a lot from E0a's 23.5 mV.

**The one passing fit is overconfident.** It beats B2 on every held-out sweep (skill 0.18, 0.40 and 0.38), but it predicts too few spikes: 15.9 against 23 observed, 10.2 against 16, and 12.0 against 14. Its 90% interval misses the observed count on two of the three sweeps. That is what too-sharp likelihoods look like.

**Recording noise is not white.** The Welch PSD slope of the 1.9 s pre-stimulus baseline over 300–3,000 Hz is between −0.83 and −0.94 on every sweep. That is roughly 1/f, not flat. The AR(1) recording-noise model is an approximation here.

**Zero calibration sweeps without a source prior** over-predict badly, as expected: 101 spikes (W) and 136 (W_weak) predicted against 17.7 observed. Both lose to B0, the always-silent baseline. That gap is exactly what S is meant to close.

## Spec deviation found

This file's NWB `starting_time` values are rounded to 256 s steps: sweeps 55–57 read 1024 s and 58–61 read 1280 s. That makes them unusable as the D1 clock that v2.0 §6.1 specifies. Step 1b used recording order instead: t = sweep number − 55, in sweep steps. Whether cohort files have the same rounding is unknown. Checking needs only metadata, but no cohort file has been opened.

## Likely cause and candidate v2.1 changes (for owner decision; none applied)

The synthetic cells were exact LIF neurons, so their posteriors were near-Gaussian, and the Laplace + t-mixture proposal covered them. A real cell is not an LIF neuron. With 19,000 voltage observations per sweep and almost no recording noise, the model's misfit makes the posterior extremely narrow and oddly shaped, and a single importance-sampling step cannot cover it. Candidates:

1. **A model-discrepancy term in the voltage likelihood.** For example, an inferred extra voltage-error SD with a floor of a few tenths of a mV, so the likelihood stops treating LIF misfit as information. This is the most principled option and is expected to fix both the ESS collapse and the overconfidence.
2. **A tempered or sequential sampler** on top of the current proposal, so a sharp posterior can be reached in stages.
3. **A clock for D1:** define one that does not depend on NWB `starting_time` (for example recording order), or audit cohort `starting_time` metadata first.

Iterating on this development cell stays within the owner directive, which ended synthetic rounds only. Each change would be logged in `DECISIONS.md` and locked into a v2.1 draft before any cohort access.

## v2.1 attempt 1: a model-discrepancy term (16 December 2026): rejected by the data

`src/e0b_v21.py` adds an inferred white 1 kHz voltage-error SD `disc` (log-uniform prior on [0.02, 3] mV). With the term off it reproduces v1.8 exactly (`tests/test_e0b_v21.py`). It was rerun on all 6 Step 1b fits (`results/e0b_step1b_dev_v21disc.json`).

- **Every fit put `disc` on its 0.02 mV floor and lost log-likelihood** (k = 1: 36,400 against 38,019 without the term). The fitted recording-noise scale also went to its lower bound, and ρ to its upper bound. Even 0.02 mV is larger than the measured recording noise (0.016 mV): the 1 kHz voltage really is that clean. The LIF misfit is absorbed as **input-current (process) noise**, not as observation error, so no observation-side term can soften the likelihood.
- ESS stayed below 200 in all 12 arm fits (3–76).

## What the probes found instead (`scripts/e0b_v21_probe_bounds.py`, `scripts/e0b_v21_probe_k1.py`)

1. **The recording-noise priors are too tight for real 1/f noise.** With the v1.7/v1.8 calibrated bounds (log_sd ±0.32, ρ ±0.15 around the d2 estimates), ρ sits on its upper bound. Widening them to log_sd ±2.0 and ρ ±0.40, with no discrepancy term, lifts **k = 2, 50 ms to ESS 387 / 388 (W / W_weak), and 367 with a second seed**. That passes the gate.
2. **The remaining failures all have a biological parameter pinned at a hard bound:**
   - k = 1: τ_a at its 500 ms upper bound (A ≈ 6–7 pA, so adaptation is nearly unidentified from one sweep).
   - 100 ms masks: reset at −10 or +10 mV.

   There ESS is 1.5–3.7 at N = 16,384 and rises only to 7.0 at N = 65,536. The Laplace + t-mixture proposal is a poor shape for a posterior pressed against a bound. More draws will not fix that.

## Implication for v2.1

The discrepancy term is a documented negative result (default off). Supported changes:
- (a) widen the recording-noise nuisance bounds for real recordings;
- (b) a sampler that copes with bound-pressed, non-Gaussian posteriors, for example tempered SMC started from the current proposal (report option 2).

The 500 ms τ_a bound and the ±10 mV reset bound are `protocol.md` provisional supports. Widening them would be a protocol change, and it would not by itself fix the sampler. Owner decision pending. Cohort stays closed.

## v2.1 candidate: wider noise bounds + tempered SMC fallback (16 December 2026): Step 1b passes

Full write-up: `e0b_fitting_spec_v2_1_draft.md` §A5–A6. Results: `results/e0b_step1b_dev_v21.json`.

- **All 12 arm fits pass the gate**, against 1 of 12 under v2.0:
  - One fit (k = 2, 50 ms, D0) passes on importance sampling once the noise bounds are wider (ESS 209 / 215).
  - The other five go to the tempered SMC fallback, with gate ESS 653–4,706, mixing ESS 659–4,710, and replicas agreeing within 0.06–0.18 posterior SD.
- **Forecast skill against B2:** +0.19 to +0.32 at k = 2. At k = 1 it is −0.01 (50 ms) and −0.10 (100 ms), because the single calibration sweep is the cell's most excitable, so forecasts over-predict.
- **The count forecasts are overconfident:** 5 of 18 held-out counts fall inside the predicted 90% interval. The forecast simulator uses a hard threshold, while the fit infers a threshold jitter of about 2 mV. See `e0b_v21_jitter_dev.py` for the follow-up.
- **Synthetic checks:**
  - v2.1 against v1.8 on 192 arm fits: identical where v1.8 works.
  - Forced SMC against IS on 84 arm fits: posterior means within 0.062 SD.
  - Both are described in the v2.1 draft.
