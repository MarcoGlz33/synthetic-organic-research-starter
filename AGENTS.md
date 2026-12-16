# Instructions for coding agents

Read `HANDOFF.md` before doing anything. It has the project's goal, current state, how to run the tests, and next steps.

Non-negotiable rules (details in `HANDOFF.md` §2):

- **Cohort responses stay closed.** Open them only as `experiments/E0_cell_prior_transfer/e0b_fitting_spec.md` §7 permits, and log the exposure in `DECISIONS.md` first. The pilot-test cells are run once, at the end.
- **Frozen documents are not edited.** These are `qc_rule.md`, `noise_process.md` and `e0b_fitting_spec.md`; changes need a new version and the owner's approval.
- **Disk.** No files on C:. Use F: for scratch, logs and caches.
- **Memory.** Pooled scripts set single-threaded BLAS before importing numpy and use at most 20 workers.
- **Tests and logging.** All tests must pass before a commit, and every download goes in `evidence/e0a_download_ledger.json`.
- **v1.8 was the last synthetic round; v2.0 is adopted** (owner, 2026-12-16). The fitting spec is now `experiments/E0_cell_prior_transfer/e0b_fitting_spec_v2_0.md`, which supersedes `e0b_fitting_spec.md` v1.1 (§7 order of work applies). Next is Step 1b on development cell `469803127` only; cohort files stay closed until Step 1b is recorded and the Step 2 exposure is logged. See `HANDOFF.md`.
- **E0 is closed** (owner, 2026-12-16) before the real-data test; see `experiments/E0_cell_prior_transfer/E0_closing_report.md`. Do not open cohort files or adopt v2.1 without a new owner instruction.
