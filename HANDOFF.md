# Handoff: synthetic–organic research starter

Written 2026-12-15 so that any coding agent (Codex, Antigravity/Gemini, Claude or another) can continue this project. Read this file first, then `PROJECT_STATE.md` and `DECISIONS.md`. If this file disagrees with `DECISIONS.md` or a frozen document, **the frozen document wins**.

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

- Repository: `F:\synthetic-organic-research-starter\synthetic-organic-research-starter`, branch `master`. Remote: the **private** GitHub repository `MarcoGlz33/synthetic-organic-research-starter` (`origin`), created 2026-12-15. Recordings in `data/` are not on GitHub (git-ignored); on a new machine, fetch them with `scripts/fetch_sample.py` and `scripts/fetch_cohort.py`, which check the hashes. Allen metadata in `evidence/` is under Allen Institute terms (NOTICE.md), so keep the repository private unless those terms are checked.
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

## 5. Where the work stands (2026-12-15, about 15:35)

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

## 6. Next steps, in order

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
