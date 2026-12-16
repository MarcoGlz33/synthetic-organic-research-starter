# Handoff: synthetic–organic research starter

Written 2026-12-15 so that any coding agent (Codex, Antigravity/Gemini, Claude or another) can continue this project. Read this file first, then `PROJECT_STATE.md` and `DECISIONS.md`. If this file disagrees with `DECISIONS.md` or a frozen document, **the frozen document wins**.

## Current handoff · 16 December 2026

**E0 closed by the owner, 16 December 2026, before the real-data test.** See `experiments/E0_cell_prior_transfer/E0_closing_report.md`. v2.1 (`e0b_fitting_spec_v2_1_draft.md`) stays an unadopted draft. Cohort responses were never opened and stay closed. To finish E0 later, follow the report's "What was not done" section. Everything below is history.

**v2.0 adopted, 16 December 2026.** The owner adopted `experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0.md` (SHA256 in `DECISIONS.md`) with all four §9 choices at their recommended defaults. It supersedes `e0b_fitting_spec.md` v1.1. **Step 1b ran on 16 December 2026 and FAILED the ESS gate** (11 of 12 arm fits below 200; see `experiments/E0_cell_prior_transfer/e0b_step1b_dev_report.md`). v2.1 attempt 1 (a model-discrepancy term, `src/e0b_v21.py`) was rejected by the data; see the report's v2.1 sections. Widening the recording-noise bounds passes k = 2, 50 ms. The k = 1 and 100 ms failures are a sampler problem at parameter bounds. **v2.1 candidate built and drafted** (`src/e0b_v21.py`, `experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_1_draft.md`): wider noise bounds + tempered SMC fallback. Step 1b passes 12/12 on the development cell; synthetic no-harm and SMC-correctness checks pass. Open: overconfident count forecasts (draft §A6–A7, choice 3). Waiting on owner adoption of v2.1; do not change the pipeline or open cohort files until then. Original Step 1b brief, kept for reference: (v2.0 §7): run the v2.0 pipeline on the already-exposed development cell `469803127` (`data/dev_469803127.nwb`): NWB→10 kHz adapter, real recording-noise diagnostics (`rho`, `block_sd`, 1/f residuals), 50 vs 100 ms masking, D0 vs D1 on its 38→9 spike drift, and ESS. Record the result in `DECISIONS.md` and report to the owner. Cohort files stay closed: Step 2 needs Step 1b recorded and the exposure logged first. The two paragraphs below are superseded where they conflict.

**Owner directive, 16 December 2026: v1.8 is the last synthetic round.** Finish v18-dev, lock `e0b_v18_plan.md` and run `v18-confirm-01` once, as already planned. Then stop synthetic development: no v1.9 or further synthetic studies. Gaps that v1.8 exposes are written up as limitations or sensitivity analyses, not new versions. Next step after v1.8: draft one consolidated fitting specification (v2.0) from the validated v1.7/v1.8 method, for owner adoption. Only after the owner adopts it does the work move to `e0b_fitting_spec.md` §7 step 2 (source-cell fits, with the exposure logged in `DECISIONS.md` first). Cohort files stay closed until that adoption.

**(Superseded by the v2.0 adoption above for the development cell only.) Owner required synthetic-only work until v2.0 was adopted.** No cohort files, recording-based tests, real fits, or frozen document edits. Sections 5–6 below are historical. Work in the nested repository on F:. Preserve all earlier changes and confirmation runs. Before new decisions append a row to `DECISIONS.md`. Use `.venv-win/Scripts/python.exe -B`, with `TMP`, `TEMP`, `NUMBA_CACHE_DIR`, and `MPLCONFIGDIR` under `..\scratch` (on `F:`), and `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`. Run synthetic regression tests only via `unittest discover -s tests -p` for each of `test_e0b_v1*.py`, `test_e0b_diagnostics.py`, `test_synthetic_validation.py`. Do not commit or push without owner authorization.

**E0b v1.8 complete (final synthetic round, `v18-confirm-01` locked and audited) and v2.0 fitting specification drafted.** No jobs are running. Read `experiments/E0_cell_prior_transfer/e0b_v18_validation.md`, `experiments/E0_cell_prior_transfer/e0b_v18_plan.md` (`SHA256 e63ae68a5a968d1f6e1c499e911c73f085d7707f888382b299c42daf7315de17`), and the draft specification `experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0_draft.md`. Preserve `results/e0b_v18_full.json`, `results/e0b_v17_full.json`, and all earlier confirmation runs (`v13`–`v17`) and hashed code (`src/e0b_v17.py`, `src/e0b_v18.py`, `scripts/e0b_v17_validation.py`, `scripts/e0b_v18_validation.py`).

- **What v1.8 implemented & verified (`src/e0b_v18.py`, `scripts/e0b_v18_validation.py`, `tests/test_e0b_v18.py`):**
  - `WeakInformativePrior` (`W_weak`: `gap ~ t_7(25, 8)` truncated to `[5, 45]` mV + shifted log-uniform `A ~ 1/(A+10)` on `[0, 300]` pA, exact silent right-truncated proposal support) + real cross-population mismatch `S_cross` across 6 diverse population archetypes (`base`, `fast`, `slow`, `high_adapt`, `high_thresh`, `excitable`).
  - Calibration-gated adaptive threshold-crossing jitter `thresh_sd` (`n_events >= 4`, `[0.15, 6.0]` mV), `noise_process.md` v1.0 `D1` linear excitability drift (`beta ∈ [-5, +5]` mV/min at `k >= 2, n_events >= 2`, applied to both spiking events and silent peak censoring with joint per-particle extrapolation), biological AP detector integration (`src/spikes.py:detect_spikes`), configurable post-spike masking (`50 ms` vs `5 ms`), and 4 data-driven reset-voltage ridge anchors (`(-7, -2, +3, +7.5)` mV whenever `sd(reset) > 1.5 mV`).
  - `v18-confirm-01` (`results/e0b_v18_full.json`, `2,023 s`, 16 workers, `N = 16,384`): **66 fresh identities, 12 fresh waveforms, 0 errors, 0 blocked groups, 0 optimizer failures.** `384/384` sources passed (`min ESS = 780`), `378/378` `D1` fits passed (`min ESS = 1,615`), `4,771/4,788` `D0` target fits passed (`W`/`S`/`Sx3` `684/684 = 100%`, `W_weak` `683/684`, `15/17` misses on mismatched `S−`/`S_cross`/`S+`, all retained). All `77` synthetic regression tests pass. Audit/plot reproducible via `scripts/e0b_v18_summary.py` and `scripts/e0b_v18_plot.py`.
- **Headline findings (v1.8):**
  1. *Prior geometry & silence:* `S` beat non-uniform `W_weak` across all `6/6` archetypes at `25%` silent (`+6.91%`, `16/18`, $p = 2.5\times 10^{-4}$; `+8.11%` vs `W`) and near-threshold silent (`+7.23%`, `10/10`). `W_weak` eliminated v1.7's silent amplitude-doubling inflation (`+5.40% → +6.72%`, $p = 0.389$ vs `W`'s `+7.73% → +14.37%`, $p = 6.1\times 10^{-5}$), and unconditionally across repeats `S` beat `S_cross` (`+1.99%`, `14/18`, $p = 4.0\times 10^{-3}$) and `S+` (`+0.67%`).
  2. *Biophysical mismatch (`AdEx+AP`, `GLIF+thresh`, `Escape`):* `k = 0` surrogate priors beat `W_weak` by `+21.1%–29.2%` (`18/18`, beating `B1` by `+8.6%–15.4%`); `k = 1` compact LIF fits beat `B2` by `+10.7%–29.2%` with `1.000/1.000` blind AP detection (`0.073 ms` MAE), `+0.12%–0.23%` `d2` noise bias despite `+30 mV` APs, and zero CRPS cost from `50 ms` biological masking. Yet on active `1–6` spike sweeps `S vs W_weak` still collapsed to `+0.28%` (`AdEx+AP`), `+0.45%` (`GLIF+thresh`), and `+0.64%` (`Escape`).
  3. *Session drift `D1` (`k = 2`):* Zero penalty on `zero_drift` (`+0.21%–0.46%`, $\beta$ `16/18`), `+5.23%–6.02%` overall (`+11.2%–11.8%` at `t=3`, $\beta$ `18/18`) under `drift_linear`, and `+4.84%–5.09%` (`+8.7%–9.0%` at `t=3`, honest `−2.4` spike overshoot vs `D0` `+4.4`) under E0a-like `drift_decel`.
  4. *Suite 4 (`correlated_mix`):* Full v1.7 calibration parity (`18/18` `mixture`, `fast_ms` `17/18` k1 / `16/18` k2, `block_sd` `18/18` / `16/18`, $\rho$ `17/18`).
- **Next step (awaiting owner adoption):** Owner reviews and adopts `experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0_draft.md` (with any edits). Only after owner adoption—and logging the source-cell exposure in `DECISIONS.md`—advance to `e0b_fitting_spec.md` §7 step 2 (the 8 cohort source cells). Do NOT run any v1.9 synthetic study, do NOT open cohort files, and do NOT commit/push without owner authorization.
- **Earlier milestone (`v17-confirm-01`):** Preserved in `experiments/E0_cell_prior_transfer/e0b_v17_validation.md` (`2,748/2,748` `joint` fits passed, `min ESS = 1,468`, resolving v1.6 measurement-noise undercoverage).

## 1. What the project is asking

**E0:** when predicting a new neuron's spiking response to a noise current, does a prior learned from *other* cells ("source prior") beat a weak prior at the same small amount of target data (0, 1 or 2 calibration sweeps)? The data are Allen Cell Types patch-clamp recordings. The model is an adaptive leaky integrate-and-fire neuron with input-current noise. The main score is spike-count CRPS in 20 ms bins, always reported against three baselines (B0 silent, B1 population rate, B2 target rate). The full protocol is in `experiments/E0_cell_prior_transfer/protocol.md`.

There is **no scientific result yet.** All work so far is groundwork, plus development on one already-inspected cell.

## 2. Rules that must not be broken

1. **Do not open cohort responses** (voltage or spikes of cells in `data/cohort/`) except through the order of work in `e0b_fitting_spec.md` §7. Loading is latched in code: `src/e0b.load_cell` and `src/e0b_fit.fit_sweep_from_nwb` refuse cohort cells unless `allow_cohort_responses=True`. Pass that only when the step being run permits it.
2. **The pilot-test cells (470098860, 476129135, 515202564) are run once, at the very end** (§7, step 5), after the freeze. Nothing may be tuned on them.
3. **Frozen documents may not be edited**: `qc_rule.md` (its hash is in the eligibility locks), `noise_process.md` v1.0, and `e0b_fitting_spec.md` v1.1. A change needs a new version, a recorded reason in `DECISIONS.md` and the owner's approval. Settings the spec names as tunable on development cells (§7, step 3) may change, but each change is recorded in `DECISIONS.md` *before* the freeze.
4. **Log every new decision or data exposure in `DECISIONS.md` before acting on it.** Example: reading any cohort value. That is how the 395785266 scaling check was handled.
5. **Log every download** in `evidence/e0a_download_ledger.json`, with bytes and hashes.
6. **Disk:** the owner does not want files on C: (it is nearly full). Use F: for everything: scratch files in `F:\synthetic-organic-research-starter\scratch` (outside the repo), and pip `--cache-dir` on F:.
7. **Memory:** the PC has 31 GB of RAM and 12 physical cores (24 logical). Any script that starts worker processes **must** set `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1` before importing numpy, and use at most 20 workers. Without this, a 24-worker pool committed about 40 GB and nearly crashed the machine. `src/e0b_fit.py` and the pooled scripts already do this; copy the block at their top.
8. Owner preference: confirm before anything hard to undo, and report failures plainly.

## 3. Environment (Windows 11)

- Repository: `F:\synthetic-organic-research-starter\synthetic-organic-research-starter`, branch `main`. Remote: the **private** GitHub repository `MarcoGlz33/synthetic-organic-research-starter` (`origin`), created 2026-12-15. Recordings in `data/` are not on GitHub (git-ignored); on a new machine, fetch them with `scripts/fetch_sample.py` and `scripts/fetch_cohort.py`, which check the hashes. Allen metadata in `evidence/` is under Allen Institute terms (NOTICE.md). Those terms were checked on 2026-12-16: non-commercial public redistribution with citation is allowed, and the repository was made public for non-commercial research on that date.
- Python 3.12.6 virtual environment: `.venv-win\` (git-ignored). Pins are in `environments/requirements.txt` plus `environments/requirements-e0a.txt` (matplotlib, numba 0.68.1, llvmlite 0.50.0; numpy 2.3.5).
- Run the tests (they must all pass before a commit):

```powershell
.\.venv-win\Scripts\python.exe -B -m unittest discover -s tests
```

- `.gitattributes` forces LF line endings, which keeps the SHA256 hashes in the locks and `DECISIONS.md` valid. Write text files with LF; Python's `write_text` on Windows produces CRLF, which git normalises on commit, and hashes are computed on LF-normalised bytes.
- Set `PYTHONIOENCODING=utf-8` if output containing `±` or `σ` crashes the console.
- Data, all git-ignored:
  - `data/dev_469803127.nwb`: development cell, freely usable.
  - `data/cohort/<specimen>.nwb`: 15 cohort cells, hash-verified (`evidence/cohort_raw_downloads.json`). Latched.
- Commit messages end with a co-author line, in the style of the existing history.

## 4. Where things are

| Path | What it is |
|---|---|
| `experiments/E0_cell_prior_transfer/protocol.md` | E0 protocol: baselines, budgets, outcomes |
| `.../qc_rule.md`, `eligibility_lock*.json`, `split_manifest.json` | Frozen QC v1.0, eligibility locks, and the source / development / pilot-test split (8 / 4 / 3 eligible) |
| `.../noise_process.md` | Adopted v1.0: OU input-current noise (σ in pA, τn = 5 ms); drift D0 primary, D1 sensitivity |
| `.../e0b_fitting_spec.md` | **Adopted v1.1: the fitting procedure.** §7 is the order of work |
| `.../e0b_fitting_v1_1_proposal.md` | Evidence for the v1.1 amendments |
| `.../e0a_report.md` | Development-cell findings (timing, detector, drift, noise) |
| `src/nwb1.py` | NWB-1 reader. Refuses unaudited scaling, except for audited specimen 395785266 |
| `src/spikes.py`, `src/stimulus.py`, `src/scoring.py` | Spike detector, stimulus layout, CRPS and baselines |
| `src/dynamics.py`, `src/stochastic.py` | Deterministic and stochastic LIF; `engine="compiled"` (numba) is bit-identical to `engine="python"` |
| `src/qc.py` | QC rule v1.0 in code |
| `src/e0b.py` | Harness: sweep selection, loading (latched), scoring against baselines |
| `src/e0b_fit.py` | **Fitting (spec v1.1):** parameter space, priors, likelihood, tempered PMC, source-prior learning, prediction, process pool |
| `scripts/e0b_synthetic_check.py` | §7 step 1, the synthetic known-truth check (`smoke`, `full`) |
| `scripts/e0a_*.py`, `e0b_dryrun_dev.py` | Development-cell analyses (finished) |
| `results/` | JSON and PNG outputs of all scripts |
| `PROJECT_STATE.md`, `DECISIONS.md` | Running state, and the decision log with reversal criteria |

## 5. Historical snapshot (2026-12-15, about 15:35)

**Done:**
- E0a on the development cell.
- QC frozen and eligibility locked.
- Cohort downloaded (responses not opened).
- Noise process adopted.
- E0b fitting spec adopted (v1.0, then v1.1).
- Fitting code written and unit-tested.
- Compiled simulator.

**Running when this was written:** `scripts/e0b_synthetic_check.py smoke`, which logs to `F:\synthetic-organic-research-starter\scratch\smoke_v11.log` and writes `results/e0b_synthetic_smoke.json`. It fits one synthetic cell under the weak prior at budgets 1 and 2 with v1.1 settings.

**Smoke pass condition:**
- final ESS ≥ 200 at both budgets;
- posterior means within about one posterior SD of the truth for σ, R, τm and E_L (`truth_z_error_in_posterior_sd`);
- held-out skill against B2 reported.

Threshold gap and adaptation increment are expected to be weakly identified, which is not a failure. If the log is empty and no `python.exe` is running, the run died: rerun it in the background, with the log on F:.

## 6. Historical plan, superseded by the synthetic-only instruction

1. **Check the smoke result.**
   - If it fails, diagnose on synthetic data only. Useful scratch tools are in `F:\...\scratch`: `llnoise.py` and `llvariants.py` measure likelihood noise, and `memprobe.py` measures memory.
   - Any change to spec §3 or §4 is a v1.2 amendment and needs owner approval.
2. **Full synthetic check:** `python scripts/e0b_synthetic_check.py full`. It covers 8 synthetic source cells → learned source prior → 3 synthetic targets × budgets 0/1/2 × arms W, S, S−, S×3, plus omitted-mechanism targets.
   - Pass: S beats W when the population is right, S− shows the expected penalty, and the omitted-mechanism case is reported.
   - Run it in the background and record its run time.
3. **Source fits** (§7, step 2) on the 8 real source cells, with the first two passing Noise 1 sweeps each. This is the first time cohort responses are opened, so record it in `DECISIONS.md` first (source cells only).
4. **Development cells** (§7, step 3): all arms and budgets; set β_max for D1 and the practical improvement threshold; record each in `DECISIONS.md`.
5. **Freeze** (§7, step 4): record the commit and spec hash.
6. **Pilot test, run once** (§7, step 5).
7. Sensitivity analyses: C2 escape noise, and D1 drift.

## 7. Known issues and lessons

- **The development cell drifts:** spike counts fall from 38 to 9 within the session, and the bias current explains about a third of it. Budget-1 fits over-predict.
- **CRPS can reward predicting near-silence.** Always report predicted against observed counts.
- The spike detector is valid for the noise stimuli; it is wrong for 840 pA, 3 ms triple pulses, which E0 doesn't use.
- **Source cell 395785266** has wrong NWB conversion attributes (stored values are already SI). This is handled by an audited override in `src/nwb1.py`; don't remove it.
- **Development cell 313861828** is eligible at budgets 0–1 only.
- B1 averages over cells whose stimulus amplitude differs (30–165 pA in the first epoch). This is a declared property, not a bug.
- **Throughput:** the compiled simulator takes about 3 ms per 20 s sweep. Per-round cost is dominated by N × M × k simulations.
