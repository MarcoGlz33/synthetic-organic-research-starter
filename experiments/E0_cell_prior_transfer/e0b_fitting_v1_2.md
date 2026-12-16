# E0b fitting v1.2 — synthetic validation candidate

The owner authorized development on 15 December 2026. This document amends §4 for
synthetic validation only. The adopted v1.1 file remains unchanged. Do not use
this candidate on the cohort. The model, likelihood, priors, raw scoring and
order of work remain those in v1.1.

## Why change the sampler?

Both v1.1 smoke fits stopped increasing β after their first round. A proposal can
have ESS below 500 even at the previous β. Requiring the next set of absolute
weights to exceed 500 can then prevent any movement. A noiseless problem
constraining only three coordinates showed the same failure.

## Algorithm

- In each arm use independent standard normal coordinates x. Map x through
  the normal CDF then the inverse truncated prior CDF into the v1.1 inference
  coordinates z. The prior in x is standard normal, including for S− and S×3.
  The change of variables cancels in the ratio of prior to proposal.
- Use N = 1,000, M = 32, 200 forecast draws, and at most 40 rounds total.
  Use the v1.1 seed keys and global round index. The final importance weights
  include both likelihood blocks exactly once. New proposals change trajectories.
- Start from the prior. First temper the passive voltage likelihood only.
  Fit proposals on the first three coordinates, drawing the others from the prior.
  Once voltage β = 1 and current ESS ≥ 200, keep voltage at full weight and
  temper the spike likelihood from zero. Re-evaluate voltage for every new draw.
  Fit all seven coordinates after each spike round.
- With normalized weights w at the previous temperature on the **new** draws,
  and g = exp(Δβ × block log likelihood), take the largest β up to 1 with
  (Σ w g)² / Σ w g² ≥ 0.5 by bisection. Report actual ESS separately.
- Fit a five-component Gaussian mixture using the current tempered weights,
  standardizing by weighted means and SDs, with variance regularization
  0.001 times weighted variance plus 0.000001 in standardized coordinates.
  Mix with 10% standard normal prior. Evaluate the normalized mixture density
  in x without rejection. Every round uses fresh draws.
- At spike β = 1, accumulate only fully tempered batches using unnormalized
  prior × likelihood / generating proposal weights, on a common scale.
  Stop at the first combined ESS ≥ 200. Never include a partially tempered batch.
  Report single-round and combined ESS. Adaptive sampling and stopping can
  affect finite-sample accuracy. ESS alone does not demonstrate recovery.
- The count-only kernel preserves the OU generator draw order, threshold timing,
  refractory rule and right-inclusive last bin. Prediction uses the reference path.

## Checks

Run the synthetic controls in tests/test_e0b_v12.py and then
`python scripts/e0b_synthetic_check.py smoke --v12`. Examine both budgets for
convergence, truth recovery and B2 skill per HANDOFF.md. Only then consider
`python scripts/e0b_synthetic_check.py full --v12`. Check in-family transfer,
mismatch, widened prior and omitted reset. Any failed source blocks learning.
Failed targets receive no predictive scores. A successful process exit certifies
convergence only. Retain failures and do not treat this as a biological result.

## Candidate B amendment before rerunning smoke

Candidate A used only the previous spike batch to fit the proposal. At k1
a single batch with ESS 1.41 dominated the pooled estimate. Candidate B retains
the original 10% prior component. Of the remaining 90%, one sixth uses the
last voltage mixture with independent prior draws in the four remaining
coordinates. The other five sixths use the joint fit, with covariances
multiplied by 1.15. Fit this joint mixture using up to four most recent spike
batches at the current β, correcting each by its own generating proposal.
For adaptation only, cap each normalized weight at 1/√(batch pool size)
and renormalize. No clipping is applied to posterior weights or ESS.
