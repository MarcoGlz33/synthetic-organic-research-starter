# Project state — 8 October 2026

Phase 0 has a bounded completed audit, a feasible development sample and a concrete provisional E0 protocol. Scientific transfer evaluation has not begun.

Completed: 18 resource records, 18 scoped claims, 7 machine-readable connection records plus the expanded human-readable matrix; one 97 MB Allen sample; 16 donor-disjoint cohort candidates; pretrained checkpoint/overlap audit; close-predecessor review; seven passing software tests; deterministic matched-family synthetic smoke test.

The seven machine-readable edges are the most concrete audited relationships, not a complete biological graph. Documentation-only records remain explicitly marked; no implication that every source is equally verified.

Download accounting: 119,828,829 bytes of recorded payloads, wheels and known aborted reads. Use a conservative **150 MB** allowance for the work to date, not an exact network-meter reading. Phase cap remains **500 MB**. Cohort acquisition alone would add **1,020,626,196 bytes** and is deferred. Spending: **$0**. Raw recording and third-party full text are excluded from the ZIP.

Next bounded task: E0a development-only observation/forward-model validation, using the already inspected specimen if present or the hash-checked fetch script if budget permits. Determine stable stimulus timing, a validated spike extractor, repeat variability and practical CPU fitting cost. Do not fit or select methods against the provisional pilot-test outcomes.

Next decision gate: freeze QC eligibility and the E0b protocol, then agree the cohort data/storage and training envelope. A planning option is approximately 1.1 GB raw acquisition plus derived files, with 3–5 GB free working storage; measure actual resident memory and per-simulation runtime before approving training scale. Streaming one sweep at a time is preferred. The archive is compressed HDF5 and need not be materialized as an uncompressed file.

Open blockers: stationarity/QC for the development cell; full cohort raw eligibility; exact historical/pretraining exposure; checkpoint licensing where unspecified; selected simulator's adequacy and identifiable parameter count; behavior/semantic grounding for later phases. These do not justify substituting a generic EEG classifier for the central question.

Migration note, 15 December 2026: the project moved from macOS to Windows. Part of the started E0a pass was lost before the move: `src/scoring.py`, `tests/test_forward_models.py` and `evidence/e0a_download_ledger.json`. `src/scoring.py` and `tests/test_forward_models.py` were rewritten from the documented contracts and are not the original files. The new forward-model tests (26) cover validation, timing conventions, reduction to the basic LIF and adaptation bookkeeping; each of six deliberately planted simulator bugs made at least one of them fail. The ledger was not recreated, so the E0a matplotlib download cost is unrecorded. The Windows rerun (Python 3.12.6, same pinned packages) is logged separately in `results/tests_windows_2026-12-15.txt`: 33 of 33 pass at migration (73 after E0a added spike-detector, baseline-scoring and QC tests), and the NWB contract test runs against the hash-verified recording. These are software checks, not scientific results.

E0a progress, 15 December 2026 (see `experiments/E0_cell_prior_transfer/e0a_report.md`):
- Stimulus timing resolved: score 2.02–21.02 s; three 3 s noise epochs (30/60/90 pA mean).
- New detector `src/spikes.py` matches Allen's published spike counts on all seven sweeps.
- The development cell is not stationary: spike counts fall from 38 to 9 across repeats (Spearman −0.96), alongside a leak-current shift. Spike timing repeats poorly (13–32% within 5 ms).
- Metric decided: keep 20 ms spike-count CRPS as primary and always report skill against baselines B0 (always silent), B1 (population rate) and B2 (target rate, matched evidence). See protocol.md.
- QC and drift rule v1.0 is frozen (`experiments/E0_cell_prior_transfer/qc_rule.md`, `src/qc.py`). Eligibility is locked at the metadata stage (`eligibility_lock.json`) and the raw stage (`eligibility_lock_raw.json`). Model input is stimulus + bias current.
- Cohort downloaded: 15 of 16 NWB files (918,684,762 bytes, hashes in `evidence/cohort_raw_downloads.json`, stored in the git-ignored `data/cohort/`). 320207387 was skipped as ineligible. Every downloaded cell passes access and seal limits, and Allen marks none as failed. The input/access ratio was not applied (disclosed in DECISIONS). Final eligibility: 8 source; 4 development (3 for the 2-sweep budget); 3 pilot test. No cohort response has been examined.
- Simulator cost is not a blocker: 0.15 s per 19 s run at 20 kHz, with spike times converged to 0.15 ms or better.

Work done while the owner was away, 15 December 2026 (development cell, synthetic data and cohort inputs only):
- **Drift test** (`e0a_report.md`, section 6). Stimulus + bias reproduces about a third of the 38 → 9 decline. The rest trends with recording order while baseline Vm and threshold stay stable, so drift needs handling in E0b; adopted as D0 primary, D1 sensitivity (`noise_process.md`, v1.0).
- **Spike timing** (section 7). The detector matches Allen's own extracted times on all 134 noise-stimulus spikes, with a median offset of 20 µs. It is not valid for 840 pA, 3 ms triple pulses. The E0 stimuli are unaffected.
- **E0b harness** (`src/e0b.py`, `src/stimulus.py`). Loads stimulus + bias input, selects sweeps from the raw lock and scores against B0/B1/B2. A latch refuses cohort responses unless explicitly allowed. `src/nwb1.read_stimulus` reads inputs without opening voltage.
- **Cohort stimulus check** (`results/e0b_stimulus_check.json`, inputs only). 14 of 15 eligible cells have the audited layout and identical repeats. Two sampling rates are present (50 and 200 kHz); amplitudes scale per cell (30–100 pA first epoch).
- **Source cell 395785266 needs an owner decision.** Its NWB attributes say conversion = 1e-12 for the stimulus and 0.001 for voltage, but the stored stimulus values are already in amperes (they match Allen's stated amplitude). The adapter now refuses unaudited scaling instead of guessing. **Resolved 15 December 2026 with owner approval:** only its pre-stimulus baseline (0.10–2.00 s) was read. That baseline matches Allen's `pre_vm_mv` as stored volts, so both attributes are ignored for this specimen via an audited override (DECISIONS.md). All 15 eligible cells now pass the stimulus check.
- **Noise-process candidates** (`src/stochastic.py`) are drafted and tested, and compared on the development cell (`noise_process.md`). Both beat B0 and B2 on held-out sweeps, and C1 (OU current noise, σ in pA) is the draft recommendation. With adaptation held fixed, CRPS-optimal settings under-predicted counts by 30–50%. In the end-to-end dry run (`results/e0b_dryrun_dev.json`), where adaptation is also fitted, counts are calibrated at budgets 2 and 4 (skill vs B2 about +0.2). At budget 1 the model over-predicts, which is drift again. **Adopted 15 December 2026 as `noise_process.md` v1.0:** C1 primary (σ in pA, support 0–200, τn = 5 ms); C2 as a sensitivity analysis; drift D0 primary and D1 as a sensitivity analysis; predicted against observed counts always reported.

- **E0b fitting specification v1.0 adopted** (`e0b_fitting_spec.md`; DECISIONS.md, 15 December 2026). The synthetic known-truth check (step 1) showed that v1.0's likelihood was too noisy to fit with, so **v1.1** was adopted the same day: 40 ms rate smoothing with M = 32, adaptive tempering, N = 1,000, a numba-compiled simulator, and shared seeds across arms. Fitting code is in `src/e0b_fit.py`. Also fixed: a 24-worker pool committed about 40 GB on this 31 GB machine; pooled scripts now use single-threaded BLAS and at most 20 workers. No cohort response has been examined.

Continuity: read README, research brief, E0 protocol and this file; run offline tests; log each new scientific decision in DECISIONS. Treat the supplied test outcomes as prior execution records and label new reruns separately.

### 15 December 2026, 16:27 — synthetic smoke failed

This supersedes HANDOFF.md sections 5–6 on run status. The earlier uncorrected smoke process was stopped. After correcting truncated proposal weights, adding B1 and failure handling, and restoring 200 prediction draws, 119 tests passed. The corrected synthetic smoke run took 2,497 seconds. Both fits exhausted 40 rounds with beta unchanged after the first round (see results/e0b_synthetic_smoke.json). No full run or cohort access followed.

The current beta search returns the previous beta if both the full step and the starting point fall below 500 effective particles. In separate diagnostic runs (../scratch/diagnose_corrected.py), round 2 began at ESS 367.76 for voltage alone and 409.29 for a noise-free toy likelihood constraining only three of seven parameters. Both controls failed by round 40. Spike simulation noise alone cannot explain the stall. Check whether any intermediate beta is feasible before proposing a v1.2 change. Keep the final ESS threshold and cohort latch intact.

### 15 December 2026, 17:10 — v1.2 synthetic diagnostic complete

See experiments/E0_cell_prior_transfer/e0b_v12_validation.md and
e0b_fitting_v1_2.md. Candidate B converged at both smoke budgets and all
56 full fits. The synthetic recovery and mismatch checks remain unresolved.
Keep the cohort closed. No frozen specification changed. The v1.2 path is
opt-in via --v12. Do not infer validation success from a zero process exit.

### 15 December 2026 — generated-only follow-up

See experiments/E0_cell_prior_transfer/e0b_synthetic_investigation.md and
results/e0b_diagnostic_summary.json. On three new populations 23/24 synthetic
source fits converged. The fast group could not support prior learning. The
voltage filter and event replay are diagnostics only. No recording was read
during the investigation. Keep the cohort closed. Further work is synthetic
calibration, reset sensitivity, independent proposal validation and mismatch
controls as detailed in that report.

### 15 December 2026 — v1.3 B fresh synthetic validation complete

Read experiments/E0_cell_prior_transfer/e0b_v13_validation.md. The one-time
v13-confirm-01 artifact is in results/e0b_v13_full.json. All numerical fits
passed. Zero-sweep prediction improved, calibrated transfer was inconsistent,
and the fixed timescale failed under altered noise. Keep all work synthetic.
No recordings were used in this study. Do not overwrite the confirmation run.

### 15 December 2026 — independent synthetic noise follow-up

Read experiments/E0_cell_prior_transfer/e0b_v13_factorial_report.md. The
v13-factorial-01 run verified a timescale mismatch as the dominant tested
stress factor. All 1,488 fits passed ESS. The free-timescale model remains
experimental. No cohort access or approved specification change. Keep the
v13-confirm-01 and v13-factorial-01 results separate.

## 2026-12-15 · E0b v1.4 synthetic robustness complete

[Report](experiments/E0_cell_prior_transfer/e0b_v14_validation.md) and [locked protocol](experiments/E0_cell_prior_transfer/e0b_v14_plan.md). Keep cohort work on hold. The single v14-confirm-01 run covered six fresh groups, 48 sources, 18 paired targets and 12 fresh inputs. Free OU improved single-process membrane-time recovery but nominal 90% inclusion fell to 2/18 under mixed noise and 5/18 under switching. Two corrected weak fits failed ESS on a silent sweep and one uncorrected control job failed. Learned priors helped at zero sweeps. No complete calibrated comparison against W under free OU reached 1% mean improvement. Next use independent synthetic tests for multiple noise timescales, silent sweeps, covariance stability and less idealized event detection. Preserve the confirmation results and existing thresholds.

## 2026-12-15 · E0b v1.5 complete, synthetic only

[Validation report](experiments/E0_cell_prior_transfer/e0b_v15_validation.md) and [locked plan](experiments/E0_cell_prior_transfer/e0b_v15_plan.md). Preserve v15-confirm-01. All 48 adaptive sources and 1,260 corrected target fits cleared ESS. The free reference lost a source group and four target jobs. One uncorrected adaptive control failed ESS. The learned prior helped 16/18 targets after one silent sweep (11.64% mean paired gain, positive in all six groups). No advantage persisted after adding normal calibration. With two sweeps membrane-time inclusion was 17/18 for the exact mixture and 4/18 for the unfamiliar mixture. Keep cohorts closed. Next replicate across graded evidence, infer covariance variation, and predeclare stable raw score comparisons alongside ratios sensitive to near-zero denominators.

## 2026-12-15 · E0b v1.6 complete, remain synthetic

[Full validation report](experiments/E0_cell_prior_transfer/e0b_v16_validation.md) · [Protocol](experiments/E0_cell_prior_transfer/e0b_v16_plan.md) · [Summary](results/e0b_v16_summary.json). Preserve v16-confirm-01. All 3,768 fits passed ESS and 59 synthetic tests passed. The learned prior reduced mean CRPS by 8.76% at quarter input and 13.08% at half input after one sweep. Both improved every group average. At full strength the gain was 0.10%. No repeated 75% pair changed silence status. Variable switching membrane error fell from 1.548 to .360 ms. Noise intervals still undercovered, particularly with correlated measurement errors. Recommended next synthetic work is fixed-input repeats near each target's firing transition and propagation of measurement uncertainty. No cohort access.

## 2026-12-15 · E0b v1.7 complete, remain synthetic

[Full validation report](experiments/E0_cell_prior_transfer/e0b_v17_validation.md) · [Locked protocol](experiments/E0_cell_prior_transfer/e0b_v17_plan.md) · [Audited summary](results/e0b_v17_summary.json) · [Figure](results/e0b_v17_validation.png). Preserve `v17-confirm-01` (`results/e0b_v17_full.json`, 2,018 s, 66 fresh identities, 12 fresh waveforms). All 2,748/2,748 `joint` fits (`min ESS = 1,468`, 0 optimizer warnings, 0 errors) and 1,080/1,080 `oracle` fits passed; v1.6 `plugin` had 1 ESS failure (`115.3`, `correlated_high` `k=1` `S`, retained). All 68 synthetic regression tests pass. **Causal scarcity:** across 14/18 discordant targets in 6/6 groups at locked pilot onset amplitude, `S` gain dropped tenfold on the first spike (`+15.57%` silent vs `+1.90%` active at identical input, `14/14` targets, $p = 1.22\times 10^{-4}$). Holding silence fixed (`n=16`), raising input from `25%` to near-threshold doubled `S` gain (`+8.67% → +15.36%`, `15/16`, $p = 6.1\times 10^{-5}$) due to one-sided weak-prior censoring (`W` `gap` bias `−0.32 → +6.72 mV`, letting mismatched `S+` beat matched `S` at `+19.50%` vs `+15.57%`). **Calibration:** unbiased second-difference estimation + joint `(log_sd, rho)` propagation + mixture fast-time anchors matched `oracle` across all 6 reference conditions (`correlated` `14/18` vs `9/18` `plugin`, `correlated_high` `13/18` k2 / `16/18` k1 vs `4/18`, `correlated_mix` `17/18` vs `6/17`, `block_sd` `15–18/18`, `rho` `14–18/18`). Out-of-grid switching fell back to `mixture` (`18/18`, `tau_m` `16/18`). Keep cohorts closed; next synthetic step is model-mismatch/drift transfer at 1–5 spikes and weak-prior sensitivity under silence, pending owner direction.

## 2026-12-16 · E0b v1.8 complete (final synthetic round); v2.0 spec drafted for owner adoption

[Full validation report](experiments/E0_cell_prior_transfer/e0b_v18_validation.md) · [Locked protocol](experiments/E0_cell_prior_transfer/e0b_v18_plan.md) · [Audited summary](results/e0b_v18_summary.json) · [Figure](results/e0b_v18_validation.png) · [v2.0 spec draft](experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0_draft.md). Preserve `v18-confirm-01` (`results/e0b_v18_full.json`, 2,023 s, 6 diverse archetypes, 66 fresh identities, 12 fresh waveforms). `384/384` sources (`min ESS = 780`), `378/378` `D1` fits (`min ESS = 1,615`), and `4,771/4,788` `D0` target fits passed (`0` errors, `0` blocked groups, `0` optimizer failures; `W`/`S`/`Sx3` `684/684 = 100%`, `W_weak` `683/684`, `15/17` ESS misses on mismatched `S−`/`S_cross`/`S+`, all retained). All `77` synthetic regression tests pass. **Prior geometry:** `S` beat non-uniform `W_weak` across all `6/6` diverse archetypes at `25%` silent (`+6.91%`, `16/18`, $p = 2.5\times 10^{-4}$; `+8.11%` vs `W`) and near-threshold silent (`+7.23%`, `10/10`), while `W_weak` eliminated v1.7's uniform-box amplitude-doubling inflation (`+5.40% → +6.72%`, $p = 0.389$ vs `W`'s `+7.73% → +14.37%`, $p = 6.1\times 10^{-5}$). **Biophysical mismatch (`AdEx+AP`, `GLIF+thresh`, `Escape`):** `k = 0` surrogate priors beat `W_weak` by `+21.1%–29.2%` (`18/18`, beating `B1` by `+8.6%–15.4%`) and `k = 1` compact LIF fits beat `B2` by `+10.7%–29.2%` with `1.000/1.000` blind AP detection, `+0.12%–0.23%` `d2` noise bias, and zero CRPS loss from `50 ms` biological masking; yet on active `1–6` spike sweeps `S vs W_weak` still collapsed to `+0.28%` (`AdEx+AP`), `+0.45%` (`GLIF+thresh`), and `+0.64%` (`Escape`). **Drift `D1` (`k = 2`):** zero penalty on `zero_drift` (`+0.21%–0.46%`, $\beta$ `16/18`), `+5.23%–6.02%` overall (`+11.2%–11.8%` at `t=3`, $\beta$ `18/18`) under `drift_linear`, and `+4.84%–5.09%` (`+8.7%–9.0%` at `t=3`, honest `−2.4` spike overshoot vs `D0` `+4.4`) under E0a-like `drift_decel`. **Suite 4 (`correlated_mix`):** full v1.7 calibration parity (`18/18` `mixture`, `fast_ms` `17/18` k1 / `16/18` k2, `block_sd` `18/18` / `16/18`, $\rho$ `17/18`). Per owner directive (16 Dec 2026), synthetic development ends here; consolidated fitting specification v2.0 is drafted for owner adoption before any cohort source-cell fits (§7 step 2). Cohort remains closed.

## 2026-12-16 · E0b fitting specification v2.0 adopted

[Adopted spec](experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0.md). The owner adopted v2.0 with the four recommended §9 choices (flexible OU primary, 50 ms mask primary, W primary co-reported with W_weak, Step 1b first). It supersedes `e0b_fitting_spec.md` v1.1. Next: Step 1b on development cell 469803127. Cohort responses remain closed.

## 2026-12-16 · v2.0 Step 1b on development cell 469803127: fails the ESS gate

[Report](experiments/E0_cell_prior_transfer/e0b_step1b_dev_report.md). The adapter works. Only 1 of 12 arm fits reached ESS ≥ 200. The real-cell likelihood is far sharper than the LIF model's accuracy, and the one passing fit is overconfident. Recording noise is roughly 1/f, and NWB starting_time is too coarse for D1. A v2.1 direction is pending owner choice. Cohort stays closed.

## 2026-12-16 · v2.1 candidate: Step 1b passes

[v2.1 draft](experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_1_draft.md). Wider recording-noise bounds plus a tempered SMC fallback sampler (`src/e0b_v21.py`). Development cell 469803127: 12/12 arm fits pass (v2.0: 1/12). Synthetic: identical to v1.8 where v1.8 works (192 arm fits), and SMC matches IS (84 arm fits). Open: overconfident spike-count forecasts (5/18 inside 90%). Awaiting owner adoption. Cohort closed.

## 2026-12-16 · E0 closed; repository public

[E0 closing report](experiments/E0_cell_prior_transfer/E0_closing_report.md). Closed by the owner before the real-data test; cohort never opened. v2.1 remains a draft. The repository is public for non-commercial research (NOTICE.md).
