# E0b v1.5 synthetic robustness protocol

15 December 2026. Separate v15-dev from the single v15-confirm-01 confirmation. The prior [v1.4 protocol](e0b_v14_plan.md) supplies population laws, stimulus design, recording noise, label errors, scoring and convergence criteria. No external recordings or cohort data. Retain all failures without retries or substitutions. No tuning on confirmation.

## Paired design

Draw six fresh independent groups (two each of base, fast and slow adaptation), eight sources and three targets per group, two new waveforms and two independent sweeps per waveform. Check identities and waveform hashes against previous generated studies. The 18 targets recur across seven conditions. Count them once. Retain continuous, mixture, switching and correlated from v1.4. Sources use continuous. Add three challenges.

- Gradual. Replace the observed instantaneous voltage fall with a linear ramp lasting a uniform 6–18 samples at 10 kHz, with the same raw recording error. The latent dynamics and event times stay unchanged.
- Quiet. Scale only the first calibration input to 25% before bias subtraction. Measure how many such sweeps are silent. Preserve the ordinary second sweep.
- Off-grid. Combine independent OU currents at 1.6 and 18 ms in a 40/60 variance split. No candidate matches it exactly.

Continuous, correlated, gradual and quiet share prediction events. True events are available only to generation, scoring and measurement diagnostics. Keep the source gate of eight valid source fits per group and method.

## Comparisons

The free reference is v1.4 with local OU time and hard-edge detector. Adaptive is the new primary method. Both use separate learned priors, identical seed keys, and arms W, S, S−, S+, S×3 at 0, 1 and 2 calibration sweeps. Run additional adaptive W controls without label correction at 1 and 2 sweeps for gradual and correlated conditions.

Adaptive detects drops between adjacent 1 ms windows and fits short linear ramps to localize onset. As in v1.4, measurement variance is estimated, with no explicit inter-block measurement covariance. For a fully silent sweep add a single soft lower bound on threshold at the maximum usable block voltage, with SD combining block noise and 0.25 mV in quadrature. This approximates censoring and omits full first-passage survival. When all available sweeps are silent, draw gap, adaptation and reset from an equal mixture of arm priors and evaluate the corresponding proposal density. Regularize proposal eigenvalues at the larger of 1e-12 or 1e-9 times the largest eigenvalue.

At each positive budget, compare optimized calibration log likelihoods for a single OU with free 2–12 ms time, the 60/40 1 and 24 ms pair, and alternating 2 and 16 ms every half second. Require at least 8 log units over single to switch. Use the winner for all arms and forecasts. Switching uses Gaussian innovations for inference and prediction against heavy-tailed generated innovations. These are fixed covariance templates with known timing. Selection uncertainty is omitted. At zero evidence both methods use 5 ms. No held-out scores or generator labels enter selection.

## Analysis

Use 16,384 independent final importance draws and ESS ≥ 200 per fit. Score 200 simulations per held-out sweep with 20 ms count CRPS and B0, B1, applicable B2 and rate-only controls. Average scores over two prediction sweeps before averaging paired percentage differences across identities. Withhold complete contrasts when any score is absent or denominator zero. Report predicted and observed counts, S versus W, prior perturbations, adaptive versus free, detection timing and errors, family selections, silent failures and physical parameter recovery including empirical central 90% inclusion. Compare common physical coordinates only. For mixtures and switching there is no single true noise time. Treat this as exploratory. Keep cohort access closed while calibration, convergence, detector or transfer concerns remain.
