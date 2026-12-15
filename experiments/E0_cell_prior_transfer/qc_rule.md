# E0 quality-control and drift rule: v1.0 (FROZEN)

**Frozen 15 December 2026** by the project owner, after draft v0.1 and a metadata-only dry run. Code: `src/qc.py` (`RULE_VERSION = "1.0"`). Metadata-stage eligibility: `eligibility_lock.json`, produced by `python scripts/qc_eligibility.py`. Changing anything below needs a new version recorded in `DECISIONS.md` and a deliberate `--relock`.

## Purpose

E0a showed that the development cell is not stationary: with identical stimulus current, spike counts fell from 38 to 9 across seven repeats (`e0a_report.md`, section 3). E0b calibrates on early sweeps and predicts later ones. This rule fixes, in advance, which sweeps are usable, which targets are reported separately, and how both enter the analysis. It does not use predictive performance or held-out responses. It uses acquisition metadata and, in Part C, the calibration sweeps' own responses.

## Part 0: model input is stimulus + bias current

Each Allen sweep has a constant amplifier bias (holding) current, stored as the NWB `acquisition/timeseries/Sweep_N/bias_current` and as Allen metadata `leak_pa`. It is **not** in the stimulus trace. Every model and baseline in E0b receives

    I_total(t) = stimulus(t) + bias_current

(`src/nwb1.Sweep.total_current_a`), including on held-out sweeps. The bias is a recorded experimental input set before the response, so it falls under "prediction consumes known test current" and is not target evidence.

On the development cell the bias fell from +0.8 to −8.0 pA while spike counts fell (Spearman 0.75 over seven sweeps). Both also trend with time, so the data cannot yet say how much of the drift the bias explains.

## Part A: sweep acquisition QC (the only exclusion)

Allen "Ephys QC Criteria v1.1" (IPFX defaults; values, URL and hash in `evidence/ipfx_qc_criteria_v1_1.json`). Bounds are inclusive.

| Criterion | Pass if |
|---|---|
| Pre-stimulus noise RMS | ≤ 0.07 mV |
| Post-stimulus noise RMS | ≤ 0.07 mV |
| Slow noise RMS | ≤ 0.5 mV |
| \|vm_delta\| (baseline change across the sweep) | ≤ 1.0 mV |
| Bias current | between −100 and +100 pA |

- Any missing value fails, with one exception: a missing `leak_pa` is replaced by the NWB `bias_current`, read when the file is downloaded. Until then that sweep is `pending_nwb_bias`.
- Allen's cell-level criteria are applied to each cohort cell from its NWB file before any response is examined: access resistance 1–20 MΩ, input/access ratio ≤ 0.15, seal ≥ 1 GΩ. A failing cell is ineligible for every budget.

## Eligibility

- Calibration sweeps are the first k passing Noise 1 sweeps in recording order.
- A cell is eligible for budget k (0, 1 or 2) if it has at least k passing calibration sweeps and at least one passing Noise 2 prediction sweep.
- Ineligible cells are reported and never replaced. The pilot test proceeds with however many cells remain.

## Part B: state flag (reported separately, never excludes)

A target sweep is flagged when its pre-stimulus Vm differs from the mean of its calibration sweeps by more than **2 mV**. That threshold was set from the development cell, which spans 1.7 mV, before the cohort dry run. A missing Vm also flags. The bias-current shift is recorded for every target but does not flag, because the bias is part of the model input.

## Part C: calibration consistency (budget 2; flag only)

For each noise epoch in which the two calibration sweeps have at least one spike between them, an exact two-sided binomial test asks whether the counts are compatible with one Poisson rate. The flag is raised if any p < 0.01 / m, where m is the number of epochs tested (Bonferroni). An epoch with no spikes in either sweep is not a test. Part C uses calibration responses only, so it runs after the lock, alongside fitting.

**Development cell:** sweeps 55 and 57 give per-epoch counts [0, 12, 26] and [0, 1, 17]. The silent 30 pA epoch is not tested, so m = 2 and the threshold is 0.005. The 60 pA epoch (12 vs 1, p = 0.0034) flags. Note that p = 0.0034 lies between 0.01/3 and 0.01/2. The cell flags because silent epochs are not counted as tests, which is the standard reading of Bonferroni (correct for the tests performed). If all three epochs were counted, it would not flag. This was noticed while implementing the frozen rule and is disclosed here. It concerns the development cell only.

## How flags enter the analysis

- **Primary analysis:** all data passing Part A and eligibility, with `I_total` as input. Flags never remove data, because excluding unstable targets would select cells that are easier to predict.
- **Sensitivity analysis:** repeat with Part B and Part C flagged targets removed. Report both. A conclusion that holds only without flagged targets must say so.
- **Reporting:** for every target, list its flags, its Vm and bias shifts, and the time between calibration and target sweeps.

## Metadata-stage result (15 December 2026)

Response fields (`num_spikes`, `peak_deflection`) are stripped as each record loads, and no cohort spike count or waveform has been read. See `eligibility_lock.json` for per-cell detail.

- **395785266 (source):** loses calibration sweep 71 (bias −105 pA); still eligible.
- **314900022 (source):** loses prediction sweep 46 (\|vm_delta\| 1.56 mV); still eligible.
- **313861828 (development):** calibration sweeps 38 and 40 lack `leak_pa`. Eligible for budgets 0 and 1; budget 2 is pending the NWB bias fallback.
- **320207387 (pilot test):** all three prediction sweeps fail \|vm_delta\| (1.28–1.78 mV); **ineligible**. The pilot test continues with 3 cells.

## History

- v0.1 (draft, 15 December 2026): Part B also flagged bias shifts over 10 pA, and Part C was one whole-interval test. A metadata dry run then flagged 20 of 53 cohort targets, nearly all on routine bias adjustments.
- v1.0 (frozen, same day), with the owner's five decisions:
  1. Bias current is part of the model input.
  2. The bias flag is dropped; the Vm flag is kept.
  3. Missing `leak_pa` falls back to the NWB `bias_current`.
  4. Part C uses per-epoch tests with Bonferroni.
  5. The pilot test proceeds with 3 cells, without replacement.

  The Part A thresholds and the 2 mV Vm threshold are unchanged from the draft written before the dry run.
