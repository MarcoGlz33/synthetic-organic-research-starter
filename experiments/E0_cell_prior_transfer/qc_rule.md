# E0 quality-control and drift rule: DRAFT v0.1

**Status:** draft for the project owner's approval, 15 December 2026. Nothing is frozen, excluded or locked. Code: `src/qc.py`. Dry run: `python scripts/qc_dry_run.py` writes `results/qc_dry_run.json`.

## What this rule is for

E0a showed that the development cell is not stationary: with identical stimulus current, spike counts fell from 38 to 9 across seven repeats (`e0a_report.md`, section 3). E0b calibrates on early sweeps and predicts later ones, so it needs a rule, declared in advance, that decides:

1. which sweeps are usable at all;
2. when a target sweep's state differs enough from its calibration sweeps to be reported separately;
3. what happens to the analysis in each case.

The rule must not use predictive performance or held-out responses (`protocol.md`). Only acquisition metadata and, for Part C, the calibration sweeps' own responses are allowed.

## Part 0: the model input includes the bias current

Each Allen sweep has a constant amplifier bias (holding) current. It is stored in the NWB file as `acquisition/timeseries/Sweep_N/bias_current` and in Allen sweep metadata as `leak_pa`. It is **not** included in the stimulus trace. The current the cell received is

    I_total(t) = stimulus(t) + bias_current

On the development cell the bias fell from +0.8 pA (sweep 55) to −8.0 pA (sweep 61) while spike counts fell. Bias and spike count have a Spearman correlation of 0.75 across the seven noise sweeps, but both also trend with time, so seven sweeps cannot separate the two causes.

**Rule:** every model and baseline in E0b receives `I_total` (`src/nwb1.Sweep.total_current_a`). The bias of a held-out sweep is a recorded experimental input set before the response, like the stimulus, so it is allowed under "prediction consumes known test current". It is not target evidence. *This is a protocol clarification for the owner to confirm.*

## Part A: sweep acquisition QC (can exclude a sweep)

Allen "Ephys QC Criteria v1.1" (IPFX defaults; values, URL and hash in `evidence/ipfx_qc_criteria_v1_1.json`), using the subset in sweep metadata:

| Criterion | Pass if |
|---|---|
| Pre-stimulus noise RMS | ≤ 0.07 mV |
| Post-stimulus noise RMS | ≤ 0.07 mV |
| Slow noise RMS | ≤ 0.5 mV |
| Baseline change across the sweep, \|vm_delta\| | ≤ 1.0 mV |
| Bias current (`leak_pa`) | between −100 and +100 pA |

A missing value fails. A failing sweep is removed before calibration sweeps are chosen.

The same criteria set has cell-level limits: access resistance 1–20 MΩ, input/access ratio ≤ 0.15, seal ≥ 1 GΩ, and others. They need the raw NWB files and are checked when each cohort file is downloaded, before any response is examined.

## Eligibility after Part A

- Calibration sweeps are the first k passing Noise 1 sweeps in recording order.
- A cell is eligible for budget k if it has at least k passing calibration sweeps and at least one passing Noise 2 prediction sweep.
- An ineligible cell is dropped for that budget and reported. It is never replaced by searching for another cell (`protocol.md`).

## Part B: state flags (report separately, do not exclude)

For each target sweep, compare with the mean of its calibration sweeps:

| Quantity | Flag if the shift exceeds | Provisional reason |
|---|---|---|
| Pre-stimulus Vm (`pre_vm_mv`) | 2 mV | Development cell spans 1.7 mV across noise sweeps |
| Bias current (`leak_pa`) | 10 pA | Development cell spans 8.8 pA |

Both thresholds are **placeholders**, set from the development cell before the cohort dry run. They would not flag the development cell, even though its counts fell four-fold. So they detect only larger shifts than the one already seen to matter.

## Part C: calibration consistency (budget of 2 sweeps; flag only)

An exact binomial test asks whether the two calibration sweeps' spike counts are compatible with one Poisson rate. It flags at p < 0.01. It uses calibration responses only.

**Known weakness:** on the development cell, sweeps 55 and 57 (38 vs 18 spikes) give p = 0.0105 and **do not** flag. The total count over the whole interval is too small for this test to be sensitive. A per-epoch test would be more sensitive: the 60 pA epoch alone gives 12 vs 1, p = 0.003. It needs a correction for multiple epochs, and it has not been adopted. The alpha was not changed after seeing this result.

## How flags enter the analysis

- **Primary analysis:** all data that pass Part A, with `I_total` as input. Flags do not remove data, because excluding unstable targets would select cells that are easier to predict and bias the transfer estimate.
- **Sensitivity analysis:** repeat with Part B and Part C flagged targets removed. Report both. A conclusion that holds only without the flagged targets must say so.
- **Reporting:** for every target, list its flags, its bias and Vm shifts, and the time between calibration and target sweeps.

## Dry run (15 December 2026)

**Development cell 469803127:** all 7 noise sweeps pass Part A. No Part B flags. Part C does not flag (p = 0.0105).

**Cohort, 16 cells, from Allen sweep metadata only.** Response fields (`num_spikes`, `peak_deflection`) are stripped as each record loads, and no cohort spike count or waveform was read.

| | Result |
|---|---|
| Part A | 9 of 103 calibration and prediction sweeps fail, in 4 cells |
| 395785266 (source) | Loses calibration sweep 71 (bias −105 pA); 3 left, still eligible |
| 314900022 (source) | Loses prediction sweep 46 (\|vm_delta\| 1.56 mV); still eligible |
| 313861828 (development) | Calibration sweeps 38 and 40 have no `leak_pa` value; one calibration sweep left, so eligible for budgets 0 and 1 only |
| 320207387 (pilot test) | All 3 prediction sweeps fail \|vm_delta\| (1.28–1.78 mV); **ineligible**, so the pilot test set drops to 3 cells |
| Part B, 1 calibration sweep | 20 of 53 target sweeps flagged |
| Part B, 2 calibration sweeps | 12 of 53 flagged |

Nearly all Part B flags are bias shifts of 10–34 pA. Experimenters evidently adjust bias routinely between sweeps.

**Disclosure:** the dry run looked at cohort QC metadata, including the pilot-test cells, before the thresholds are frozen. The thresholds above were written before the run and have not been changed. If the owner changes any threshold now, record that it was changed after this dry run.

## Decisions for the owner before freezing

1. **Bias in the input (Part 0).** Confirm that every model and baseline receives stimulus + bias, including the held-out sweep's bias.
2. **Bias flag.** Once bias is part of the input, should a bias shift still raise a flag? It fires on 20 of 53 targets. Options: keep it at 10 pA, raise it, or drop it and keep only the Vm flag.
3. **Missing `leak_pa`.** For sweeps like 38 and 40 of 313861828, allow the NWB `bias_current` as a fallback after download, or keep "missing fails".
4. **Part C.** Keep the whole-interval test (weak), or adopt a per-epoch test with a declared multiple-comparison correction.
5. **Pilot test at 3 cells.** Accept it, as the protocol requires (no replacement), knowing that 3 targets give an even more exploratory result.
