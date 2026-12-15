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

Continuity: read README, research brief, E0 protocol and this file; run offline tests; log each new scientific decision in DECISIONS. Treat the supplied test outcomes as prior execution records and label new reruns separately.
