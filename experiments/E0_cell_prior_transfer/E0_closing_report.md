# E0 closing report: can other neurons help predict a new one?

**16 December 2026. Status: closed before the real-data test.** No cohort recording was ever opened. This report says what was asked, what was built, what was learned, and what would remain to finish the experiment.

## The question

The project's long-term interest is functional emulation of biological neural systems. Any such effort will record only a fraction of the neurons it needs, so it has to fill gaps from related cells. E0 is the smallest honest test of that idea:

> Given a new neuron and **zero, one or two** recordings of it, does a model whose prior was **learned from other neurons (S)** predict its held-out spiking better than the same model with a **weak, generic prior (W)**? And is it better than simply assuming the population's average firing rate (baseline **B1**)?

**Data.** Allen Cell Types intracellular recordings of mouse visual cortex: noise-current sweeps of about 19 s each, with *Noise 1* sweeps for calibration and *Noise 2* sweeps held out.

**Model.** An adaptive leaky integrate-and-fire neuron with noisy input current.

**Score.** CRPS of predicted spike counts in 20 ms bins, compared against three baselines: always silent (B0), the population rate (B1) and the target cell's own rate (B2).

**Pre-registration.** The protocol, quality-control rule, noise model and every fitting specification were written and hash-locked in `DECISIONS.md` before use. Cohort responses were latched closed in code (`src/e0b.load_cell`) until a specification was adopted.

## What was built

- **A tested NWB-1 adapter, spike detector and scoring harness** (`src/nwb1.py`, `src/spikes.py`, `src/scoring.py`, `src/e0b.py`). The detector matches Allen's own spike times on the development cell, 134 of 134 (`e0a_report.md`).
- **A fast numba simulator, and a fitting method that went through seven synthetic versions** (v1.2–v1.8, `src/e0b_v12.py` … `src/e0b_v18.py`). The likelihood is an exact full-trace Kalman likelihood for the voltage, with observed spikes replayed. It also fits flexible input-noise timescales, recording-noise calibration, threshold jitter and a drift sensitivity. Each version was locked before a single confirmation run (`e0b_v1x_plan.md`, `e0b_v1x_validation.md`).
- **Fitting specification v2.0**, adopted 16 December 2026 (`e0b_fitting_spec_v2_0.md`).
- **Fitting specification v2.1, drafted but not adopted** (`e0b_fitting_spec_v2_1_draft.md`, `src/e0b_v21.py`). It adds wider recording-noise bounds and a tempered SMC fallback sampler.
- **202 unit tests**, all passing.

## What was learned

### 1. On synthetic neurons, the expected pattern holds, and it ends quickly

Across six simulated cell populations (`e0b_v18_validation.md`), the learned prior S beat the weak prior by:

| Calibration evidence | Gain of S over the weak prior |
|---|---|
| 0 sweeps | about +18% to +29% CRPS, and +15% better than the population-rate baseline B1 |
| One sweep with no spikes | about +7% |
| One sweep with even 1–6 spikes | below about 1% |

The last result held even when the synthetic cells were deliberately unlike the model (AdEx with real action potentials, GLIF with a dynamic threshold, soft escape noise). About 19 s of voltage plus a few spikes pins a simple model down. **Where transfer helps is the case with no data on the cell.** That case is also the one that matters for filling unrecorded neurons.

Synthetic work also exposed and fixed three artefacts:
- Part of the apparent gain on silent sweeps came from the flat edge of the uniform weak prior. A non-uniform weak prior, W_weak, removes it.
- A fixed 5 ms noise timescale biased the membrane time constant.
- Linear drift correction (D1) helps when the cell's excitability drifts within a session.

### 2. A method that passed every synthetic test failed on the first real neuron

Step 1b ran the adopted v2.0 pipeline on the already-public development cell 469803127 (`e0b_step1b_dev_report.md`). **Only 1 of 12 fits converged.**
- **Why:** real recordings are extremely clean (about 0.016 mV noise per 1 kHz sample). The model's misfit to a real cell is absorbed as input-current noise. The result is a posterior far narrower and more oddly shaped than any synthetic one, often pressed against parameter bounds.
- **A model-error term in the voltage likelihood was tried, and the data rejected it.**
- **The fix (v2.1):**
  - Wider recording-noise bounds, because the real noise is roughly 1/f rather than the AR(1) form assumed.
  - A tempered SMC fallback sampler.

  With these, **12 of 12 fits converged**. On synthetic data v2.1 reproduces v1.8 wherever v1.8 worked (192 fits). Forced SMC matches importance sampling to within 0.06 posterior SD (84 fits).
- **The real cell's own numbers:**
  - With two calibration sweeps, forecasts beat the cell's own-rate baseline B2 by 19–32%.
  - With one sweep, they did not, because the one sweep was the cell's most excitable and the cell drifted.
  - Spike-count forecasts are **overconfident**: the observed count fell inside the 90% interval in 5 of 18 cases. Neither threshold jitter nor sweep-level offsets fixed it. That is a limitation of the compact model.

### 3. The main lessons

- **Synthetic validation was necessary and not sufficient.** Seven rounds on cells drawn from the model's own family could not reveal how a real cell's posterior behaves.
- **A free, already-inspected cell is the right place to find that out.** It cost no blind cohort data.
- **Expect a modest real result.** The comparison that can show transfer is the zero-sweep case, and the pre-registered pilot test has only three cells.

## What was not done, and how to finish

The real-data answer to the question above was never obtained. To finish E0 from here:
1. Adopt v2.1 (§A7 of the draft lists four choices with recommendations).
2. **Step 2:** fit the 8 source cells. This is the first cohort exposure, logged in `DECISIONS.md` first. It learns S.
3. **Step 3:** run the development cells, tune only the settings the spec allows, and freeze.
4. **Step 5:** run the 3 pilot-test cells once.

Estimated compute: a few hours on a 16–24 core machine.

## Reproducing

See `README.md` for environment setup and `HANDOFF.md` for conventions. Raw Allen recordings are not in the repository. They are fetched by hash-checked scripts and are subject to the Allen Institute's terms (`NOTICE.md`). Key commands:

```bash
python -B -m unittest discover -s tests                          # 202 tests
python -B scripts/e0b_step1b_dev.py full v18                     # Step 1b, adopted v2.0 (fails the gate)
python -B scripts/e0b_step1b_dev.py full v21                     # Step 1b, v2.1 candidate (passes)
python -B scripts/e0b_v21_noharm.py full                         # v2.1 vs v1.8 on synthetic cells
python -B scripts/e0b_v21_noharm.py smccheck                     # forced SMC vs importance sampling
```

Every decision, with its reason and what would reverse it, is in `DECISIONS.md`.

## Credits

Data: Allen Institute for Brain Science, Allen Cell Types Database (© 2015 Allen Institute for Brain Science; available from celltypes.brain-map.org). Work by the project owner, with coding agents Claude (Anthropic), Codex (OpenAI) and Antigravity/Gemini (Google), as recorded in `HANDOFF.md` and `DECISIONS.md`.
