# Synthetic–organic research starter

> **Status, 16 December 2026: experiment E0 is closed before its real-data test.** Read the [E0 closing report](experiments/E0_cell_prior_transfer/E0_closing_report.md) first. It covers what was asked, what was built, and what was learned, including how a fitting method that passed every synthetic test failed on a real neuron and was fixed. No cohort recording was ever opened.

A research brief, evidence audit and small tested code base for asking whether knowledge from other biological systems improves prediction of a new one with less calibration. Prepared 8 October 2026. This is an execution starting point, not a working brain emulator or trained neural decoder.

## What the idea means

Build a family of small synthetic biological models. Give each model the same input that a real recorded neuron received. Compare its predicted response with the recording, adjust the candidate explanations, and then ask them to predict a different input they did not fit. Keep several explanations when the evidence cannot distinguish them.

The first scientific question is whether learning a prior from other cells makes that process more accurate with fewer recordings of a new cell. Later questions concern populations, recording drift and cognitive grounding. Success on a cell does not establish a path to reconstructing someone's mind; failure can reveal what extra evidence or mechanisms are needed.

## Start here

1. Read `docs/research_brief.md` for the complete scientific and engineering strategy.
2. Read `docs/evidence_audit.md`, `docs/connection_matrix.md` and `docs/model_audit.md` for verified assets and limits.
3. Read `docs/originality_audit.md` before claiming novelty.
4. Use `experiments/E0_cell_prior_transfer/protocol.md` for the concrete first experiment.
5. Read `PROJECT_STATE.md` before continuing work. It identifies completed actions, gates and the next bounded task.

## Run the offline starter

Python 3.12 was used. From this directory, create an isolated environment, install the pinned direct dependencies and run the checks.

On Windows (PowerShell), the working environment is `.venv-win`:

```powershell
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\Activate.ps1
python -m pip install -r environments/requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/requirements.txt
```

Then, in either shell:

```bash
python scripts/validate_registry.py
python -m unittest discover -s tests -v
python scripts/synthetic_smoke.py
python scripts/export_registry.py
```

Dependencies are not bundled. Installation consumes download budget. `environments/executed_environment.json` records the actual tested versions; this is a direct-dependency snapshot, not a cross-platform lockfile. No GPU is required for these checks.

The synthetic example estimates two parameters of a known passive LIF generator and predicts a fresh input. Its near-zero error is expected in a noiseless matched model. It is a wiring check, not scientific evidence for transfer, biological parameter recovery or calibrated uncertainty.

The original development recording is not in this ZIP. Its source, size and SHA256 are recorded. If there is sufficient remaining download budget:

```bash
python scripts/fetch_sample.py
python scripts/inspect_sample.py
python -m unittest discover -s tests -v
```

This acquires **97,107,384 bytes**, checks its hash and refuses to replace an existing recording. The NWB contract test otherwise reports a skip. The file remains development-only. The full 16-cell cohort would require **1,020,626,196 bytes** before derived data and was outside the original 500 MB phase envelope. The cap was lifted on 15 December 2026 (DECISIONS.md). `scripts/fetch_cohort.py` fetched the 15 eligible cells into the git-ignored `data/cohort/`.

## What has actually run

- Public metadata/API checks and small-file inspections.
- Seven current/voltage sweeps from one Allen development cell.
- Remote FNN ZIP directory and scan/unit metadata, without downloading model weights.
- A small released synaptic event table.
- A deterministic synthetic inverse/forward smoke example and seven meaningful tests in the original workspace.
- E0a on the development cell (`experiments/E0_cell_prior_transfer/e0a_report.md`). This covers stimulus timing, spike detection checked against Allen's counts and times, repeat variability, baselines, simulator cost, a drift test with and without bias current, and a draft comparison of noise processes.
- Frozen QC rule v1.0 with metadata- and raw-stage eligibility locks. The cohort's stimulus inputs (not responses) were checked for layout.
- An E0b evaluation harness (`src/e0b.py`), tested on synthetic data and the development cell only.

No cohort transfer model, pretrained neural network, SBI training, drift decoder, EEG classifier or cognitive decoder has been trained or evaluated. Test logs report software integrity, not a research success.

## Evidence and scripts

`registry/` separates resources, claims and connections with JSON Schema validation. `evidence/` contains selected factual metadata snapshots and source manifests. Full third-party webpages, articles, repository source files and model weights are excluded from the distributable; source URLs and hashes remain in the evidence manifest. An omitted source is not a missing scientific result.

The collection scripts document the historical bounded audit. They include failed queries to preserve what happened, and some use mutable upstream branches. Do not run every collector as a setup step or overwrite the checked snapshot. New audits should write to a new dated directory, log cumulative bytes including failed transfers, check semantic API success, and pin any source actually used for modeling. `scripts/refetch_evidence.py` retrieves one omitted snapshot at a time with a strict size/hash check; it is never required for offline tests.

## Immediate next work

The noise process and drift handling were adopted on 15 December 2026 (`experiments/E0_cell_prior_transfer/noise_process.md`, v1.0). Source cell 395785266's inconsistent NWB scaling was resolved the same day (DECISIONS.md). The E0b fitting specification was adopted the same day (`experiments/E0_cell_prior_transfer/e0b_fitting_spec.md`, v1.0). Its order of work begins with a synthetic known-truth check, then source fits; freeze the E0b protocol in DECISIONS.md, and only then open cohort responses (`src/e0b.load_cell(..., allow_cohort_responses=True)`). Keep source, development and test donors disjoint. Never use historical target-fitted configurations as the source prior.
