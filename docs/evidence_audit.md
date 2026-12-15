# Completed resource audit — 8 October 2026

This audit moves selected resources from citations to concrete, checkable assets. Verification levels are not interchangeable: documentation, metadata, sample inspection and executed example each support different claims. No biological transfer result is reported.

| Resource and exact subset | What was checked | What it supplies and how it helps | Remaining constraint |
|---|---|---|---|
| [Allen specimen 469803127](https://api.brain-map.org/api/v2/well_known_file_download/491201641), file 491201641 | 97,107,384-byte NWB fetched, hashed and read. Seven Noise 1/2 sweeps inspected. | Known injected current and membrane voltage at 200 kHz; development test of synthetic predictions against actual measurements. | Mouse VISpm5, not the proposed VISp4 transfer population. All inspected outcomes are exposed development evidence. |
| Allen Scnn1a-Tg3 VISp4 cohort | 16 distinct donors; actual specimen, donor, file and noise-sweep IDs; individual HTTP size checks. | A restricted population for learning source priors and testing cross-donor prediction. | Raw waveforms not inspected. Total 1,020,626,196 bytes; provisional 8/4/4 source/development/pilot-test split. Four test donors give an exploratory result only. |
| Allen model 566302806 | Live API mapping and 1,185-byte GLIF configuration. | A specific historical model and conventions against which to check the reader/simulator interface. | Fitted target parameters are exposed evidence. Do not use as an uncalibrated target prior. |
| [FNN MICrONS model](https://github.com/cajal/fnn) | Remote ZIP directory, scans.csv and units.csv; 496,347 bytes transferred from a 222,243,698-byte archive. | Concrete population-prediction asset and readout correspondence: 13 scans; `(4,7)` has 7,493 readouts. | No weights executed, no full ZIP digest verified, no EM registration table queried. |
| [NoMAD-related macaque archive](https://doi.org/10.5061/dryad.cvdncjt7n), Dryad version 257783 | Current file manifest and original archive title checked. | Candidate longitudinal intracortical data for future drift experiments. | Chewie_CO_2016.7z is 587,693,180 bytes; Jango_ISO_2015.7z is 4,013,619,753 bytes. Neither acquired. Current archives are not interchangeable with old version-level individual files. |
| [Narratives ds002345 v1.1.4](https://doi.org/10.18112/openneuro.ds002345.v1.1.4), sub-001 task-pieman run-1 | Dataset descriptor, example BOLD JSON, event table and git-annex pointer inspected. | Story-grounded human fMRI; example TR 1.5 s, story onset 15 s/duration 422 s. | NIfTI not downloaded: the 142-byte GitHub response is a pointer advertising a 37,451,725-byte image. Word-level alignment and HRF modeling are still needed. The inspected moving-branch tree must be checked against release v1.1.4 before execution. |
| [ESB-BAL Fig6 cell01](https://github.com/camillegontier/data_analysis_ESBBAL), `Fig6/Data/epscs_deltas_cell01.txt` | 7,956-byte released table parsed as 156 rows × 2 finite columns. | Tiny biological example for synaptic-model inference and experimental-design study. | Derived event data, not raw voltage. Confirm the author's column transformations and train/test use before fitting. |
| CBraMod, LaBraM, REVE-base | Actual public checkpoint metadata, bytes, revisions and licensing distinctions. | Ready-made EEG representation candidates for a later, explicitly grounded decoding task. | Checkpoints not executed. Pretraining overlap and target-specific heads prevent treating them as universal zero-calibration mind decoders. |

## Findings that change the plan

1. **A documented example ID was misleading.** Allen GLIF example model 566302806 maps in live metadata to specimen 469803127. The example filename 472423251 did not resolve to a live specimen in the inspected query. Follow identifiers returned by the authoritative model record.
2. **Repeated input does not guarantee repeated output.** Within each inspected noise family, converted input arrays are identical. QC 0 V upcrossing counts are 38/18/16/9 for Noise 1 and 23/16/14 for Noise 2. This calls for recording-quality and state checks. It does not establish plasticity or long-term drift.
3. **Measurement conventions matter.** Raw arrays specify A and V at 5 µs; the historical model uses relative voltage plus an offset, coefficient multipliers and a 50 µs step. The experiment epoch also contains baseline beyond the nominal noise interval. Misaligned units/time windows can dominate an apparent algorithmic gain.
4. **Known prior exposure changes the test set.** Specimen 464212183 appears in the GBI author's extraction code. Keep it out of final confirmation. None of the 16 proposed IDs occurs in that inspected list, but that is not a complete pretraining exclusion certificate.
5. **Pretrained EEG benchmarks need an overlap audit.** REVE's author pretraining list names PhysionetMI and BNCI2014_001. That establishes a dataset-level overlap risk; exact subject inclusion remains unresolved.
6. **The visual-model correction is now reviewed.** Use the corrected Methods and pinned code. The correction does not by itself invalidate the published results; the authors state those conclusions are unchanged.
7. **A small file on GitHub may be a pointer.** Narratives' BOLD symlink is not an inspected image. Validate transport, container and content separately.

## Access, verification and download accounting

Public endpoints were used; no account creation, gated-access acceptance, spending or external publication occurred. Logs preserve unsuccessful queries, including a malformed Allen relation query later corrected. HTTP 200 is not enough: Allen can return `success: false` inside JSON.

`evidence/download_budget.json` separates recorded payload bytes, known aborted reads and dependency wheels. It is a lower bound on network traffic, not packet-level metering; a conservative planning allowance is included. Full articles and omitted source files remain represented by URL/hash entries in `evidence/source_manifest.json`, not republished copies.

For research claims, cite the primary resource and the exact evidence record. If a mutable upstream response changes, preserve the old snapshot, record the difference and reassess the claim instead of silently refreshing it.

The inspected Fig6 `main1.jl` negates column 1, normalizes it by its maximum, and reads column 2 as inter-event timing, but names `100Hz_long_cell1.txt`, not the inspected `epscs_deltas_cell01.txt`. That filename relationship remains unresolved; do not call this a reproduced synaptic analysis.
