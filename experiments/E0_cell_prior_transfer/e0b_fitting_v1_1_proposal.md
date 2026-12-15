# E0b fitting specification: v1.1 amendments (adopted 2026-12-15)

Status: adopted by the project owner on 2026-12-15 and written into `e0b_fitting_spec.md` (section 10). This file keeps the evidence. It was written as a proposal the same day. Section 7 step 1 (synthetic known-truth check) is doing its job: it shows that sections 3 and 4 of `e0b_fitting_spec.md` v1.0 cannot produce valid fits as written. Evidence comes from synthetic cells only, driven by development-cell stimuli; no cohort data was used. The scratch scripts that produced these numbers are `scratch/llnoise.py` and `scratch/llvariants.py`, outside the repository; the code under test is `src/e0b_fit.py`.

## Findings

**1. Spec v1.0 as written fails.**
- With the v1.0 sampler (untempered, N = 300), budget 1 ends with ESS 8.6 and budget 2 with ESS 1.6, against the required 200.
- With adaptive tempering, budget 1 still ends with ESS 1.0 after 40 rounds. The budget-2 tempered fit was stopped unfinished once the cause below was found.
- Under the spec's ESS rule, every fit would be reported as failed.

**2. The cause is Monte Carlo noise in the spike likelihood, not the proposal.**

The test cell is synthetic, with one calibration sweep and 16 observed spikes. These are 30 repeated evaluations at the true parameters:

| Spike-rate estimate | M | Noise SD of log-likelihood | Change in log-likelihood: gap +2 mV / A +20 pA / σ +10 pA / R +10% |
|---|---|---|---|
| v1.0: per bin, κ = 1 | 8 | 3.58 | +2.2 / +3.9 / +2.2 / −0.2 |
| v1.0: per bin, κ = 1 | 32 | 2.39 | +1.6 / +1.3 / +1.3 / +0.9 |
| Gaussian smoothing, SD 20 ms | 32 | 0.86 | −0.2 / +0.5 / +1.7 / +2.3 |
| **Gaussian smoothing, SD 40 ms** | **32** | **0.29** | −0.3 / +0.2 / +1.8 / +2.8 |
| Gaussian smoothing, SD 100 ms | 32 | 0.12 | −0.2 / +0.1 / +1.5 / +2.6 |

- **Why it fails.** Importance weights tolerate log-likelihood noise well below about 1. At 3.6, the expected ESS is around N·e^(−13), which is effectively one particle.
- **Shared seeds don't fix it.** Using common random numbers across particles reduces the noise only for very small parameter steps (from 7.5 to 3.8). For realistic steps it barely helps (4.7 to 4.5), because a threshold model's spike times shift abruptly with the noise path.
- **The toy check confirms the sampler is sound.** On a noise-free 7-D Gaussian target, the tempered sampler recovers posterior means and SDs to within a few percent, even for a posterior 1/200 of the support wide (`tests/test_e0b_fit.py`).

**3. One calibration sweep says little about threshold gap and adaptation increment.**
- Their log-likelihood changes by 0–2 units under large moves, whichever rate estimate is used.
- σ and R stay identifiable.
- So at budgets 1–2 the posterior for gap and A will be close to the prior. That is not a defect: it is where a source prior could matter most.

**4. Compute is larger than v1.0 estimated.**
- This machine (Ryzen 9 9900X) has 12 physical cores. Measured throughput is about 70 simulations per second with 20 workers, against the 180 assumed.
- With M = 32 and tempering, the v1.0 programme would take on the order of 100 hours or more.
- The pure-Python simulator loop is the bottleneck.

**5. A memory fault was found and fixed on the way** (engineering; no protocol change).
- Each Python process committed about 1.6 GB because OpenBLAS reserves buffers for all 24 threads, so a 24-worker pool committed about 40 GB on a 31 GB machine.
- Single-threaded BLAS in every pooled script brings this to about 0.1 GB per worker at the same speed.
- Workers are now capped at 20.

## Proposed amendments (each needs owner approval)

| # | v1.0 | Proposed v1.1 | Why |
|---|---|---|---|
| A1 | λ_b from per-bin counts of M = 8 simulations, κ = 1 | Smooth the simulated counts with a Gaussian kernel, SD 40 ms (2 bins), before the κ shrinkage; M = 32 | Cuts likelihood noise from 3.6 to 0.3. Scoring is unchanged: CRPS on raw 20 ms bins. |
| A2 | Plain PMC, 4 + 4 rounds | Adaptive tempering: each round's mixture is fitted to prior × L^β / q, with β raised as far as keeps ESS ≥ N/2. The posterior is the first round with β = 1 and ESS ≥ 200, up to 40 rounds | Plain PMC fails even on noise-free narrow targets (toy test). Final weights stay prior × likelihood / proposal. |
| A3 | N = 2,000 | N = 1,000 | A1 and finding 3 make posteriors broad and the weights stable, so fewer particles suffice. To be confirmed in the synthetic check. |
| A4 | — | Compile the simulator loop with numba, a new dependency (about 40 MB download, logged in the download ledger). A unit test requires it to match `simulate_stochastic_lif` exactly | Without it, the programme takes on the order of 100 hours. Typically 50–100× faster. |
| A5 | Seeds `crc32(specimen, arm, budget, round, draw index)`, with the claim that arms share noise draw for draw | Leave the arm out of the seed, so arms do share noise, as the v1.0 text intends | v1.0's formula and its stated purpose contradict each other. |

Everything else in v1.0 is unchanged: model, parameters, voltage block, priors, arms, budgets, order of work and outcomes.

## Next step if approved

Implement A1–A5, then rerun the synthetic smoke test with the true parameters known. Pass condition: ESS ≥ 200 at budgets 1 and 2, posterior means within the posterior SD of the truth for σ, R, τm and E_L, and held-out skill against B2 reported. Then run the full synthetic check (section 7, step 1) before any source fit.
