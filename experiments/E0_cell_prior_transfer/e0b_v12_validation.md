# E0b v1.2 synthetic validation, 15 December 2026

**Hold cohort work.** The sampler now converges on these examples. Recovery
and the mismatch control did not meet expectations. These results use synthetic
responses with development-cell stimuli only. No biological inference follows.

## Computation and smoke checks

The original v1.1 smoke ESS was 2.03 and 1.02. Staged conditional tempering
brought the noiseless partial-constraint and voltage-only controls to β = 1
in 8 and 6 rounds, with ESS 491 and 784. The count-only simulator matched the
reference on 128 full-length sweeps (1,928 spikes). In a warm single-process
timing it took 1.40 versus 2.86 ms per sweep. This is a kernel benchmark.

Candidate A stalled below combined ESS 200 on k1 after one extreme batch.
Candidate B kept a broad voltage component and stabilized adaptation. Both
budgets used the original truth and seed. The run took 125 s.

| Sweeps | Rounds | Combined ESS | τm error | R error | E_L error | σ error | Skill vs B2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 208.8 | +2.10 | +0.35 | −0.44 | −0.39 | +7.75% |
| 2 | 16 | 220.9 | +2.52 | −0.10 | −0.55 | −1.27 | +6.82% |

Errors are posterior mean minus truth in posterior SDs in inference coordinates.
The membrane time constant was estimated at about 54.9 ms in both fits,
against 40.7 ms. With resistance and resting voltage fixed at truth, the
voltage-only likelihood peaked at 52.3 and 55.1 ms. Across 12 noise realizations
the two-sweep median peak was 48.1 ms (range 35.1–55.1). Removing adaptation
left the smoke peaks unchanged. This isolates a discrepancy in the available
voltage evidence without establishing its cause.

## Full diagnostic

All 8 synthetic source and 48 calibrated target fits reached β = 1 for both
blocks and combined ESS ≥ 200. Minimum ESS was 200.28. One source required
all 40 rounds. The 24 additional zero-sweep predictions used the priors directly.
Total wall time was 1,800 s. The original smoke recovery failure remains open.

The table averages paired (arm CRPS − W CRPS) / W CRPS over three targets.
Negative values favor the named arm. The final columns report mean spike
counts per held-out sweep. No interval across three targets is implied.

| Generator | Sweeps | S | S− | S×3 | W count | S count | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| In family | 0 | −29.73% | −30.57% | −23.23% | 102.58 | 20.54 | 16.50 |
| In family | 1 | −2.09% | −0.13% | −1.84% | 13.78 | 14.45 | 16.50 |
| In family | 2 | +0.07% | −0.56% | −1.23% | 15.85 | 15.84 | 16.50 |
| Omitted reset | 0 | −29.02% | −29.58% | −21.07% | 81.03 | 20.84 | 17.33 |
| Omitted reset | 1 | −1.63% | −0.55% | −2.51% | 17.82 | 18.86 | 17.33 |
| Omitted reset | 2 | +1.18% | +2.58% | +0.42% | 17.23 | 17.54 | 17.33 |

S beat W for 3/3 in-family cells at zero and one sweep and 1/3 at two.
Its in-family mean skills against B0 were 12.2%, 18.0%, 17.3%, against B1
6.8%, 12.5%, 11.8%, and against B2 9.6% and 8.7% at one and two sweeps.
The zero-sweep contrast is sensitive to overprediction by W. S− predicted
11.01 spikes in family and scored slightly better than S at that budget.
Consequently the contrast does not isolate a benefit specific to matching the
true population. The omitted-reset comparison shows a similar pattern.

All eight source fits had positive B2 skill, but learned population centers
for adaptation increment and decay were 140 pA and 22.3 ms, compared with
generating centers 40 pA and 50 ms. The two quantities can compensate in their
effect on firing. Check joint identifiability, voltage residual dependence and
coverage across independent synthetic populations before changing the model.
Keep these outcomes as development evidence.

## Reproduction

Use the environment and thread limits in HANDOFF.md. Run
`scripts/e0b_synthetic_check.py smoke --v12`, then
`scripts/e0b_synthetic_check.py full --v12` for the diagnostic only.
Run `scripts/e0b_synthetic_summary.py` for paired per-cell and per-sweep
contrasts and `scripts/e0b_synthetic_voltage_check.py` for the conditional
profiles. The JSON files in results/ contain per-round diagnostics, counts
and baseline scores. The suffix v12_a identifies the superseded smoke run.
