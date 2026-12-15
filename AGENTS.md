# Instructions for coding agents

Read `HANDOFF.md` before doing anything. It has the project's goal, current state, how to run the tests, and next steps.

Non-negotiable rules (details in `HANDOFF.md` §2):

- **Cohort responses stay closed.** Open them only as `experiments/E0_cell_prior_transfer/e0b_fitting_spec.md` §7 permits, and log the exposure in `DECISIONS.md` first. The pilot-test cells are run once, at the end.
- **Frozen documents are not edited.** These are `qc_rule.md`, `noise_process.md` and `e0b_fitting_spec.md`; changes need a new version and the owner's approval.
- **Disk.** No files on C:. Use F: for scratch, logs and caches.
- **Memory.** Pooled scripts set single-threaded BLAS before importing numpy and use at most 20 workers.
- **Tests and logging.** All tests must pass before a commit, and every download goes in `evidence/e0a_download_ledger.json`.
