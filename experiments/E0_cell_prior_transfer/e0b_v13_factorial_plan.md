# Independent v1.3 noise diagnostic

This generated-only follow-up uses v13-factorial-01. It does not replace
v13-confirm-01. The production noise specification remains unchanged.

Use three new independently drawn populations and three new pairs of generated
waveforms. Each group has eight source identities and three target identities.
Use the same base, fast, slow population centers and input generation as in
v1.3 B. For a given identity, reuse its model parameters and random innovations
across the crossed conditions. Do not count paired conditions as new cells.

| Factor | Reference | Perturbed |
|---|---:|---:|
| Target OU time | 5 ms | 8 ms |
| Voltage recording SD, supplied to both filters | 0.10 mV | 0.15 mV |
| SD of added calibration event jitter | 0 | 0.20 ms |

Sources stay at reference settings. Fit both models on source calibration
sweeps and learn separate population priors. The fixed model uses 5 ms for
inference and prediction. The free model uses a local log-uniform prior from
2 to 12 ms. Do not transfer the extra coordinate. At zero sweeps use 5 ms
for both. Reuse zero-sweep results when only recording quality changes.
Predictive inputs, count outcomes and the zero-budget priors are then identical.
Calibration event jitter affects the recorded event train and B2. The held-out
response uses the true unjittered count.

Apply the same v1.3 B proposals, 16,384 independent final draws, ESS floor
200, 200 prediction draws, matched evidence and common seed keys. Compare
W, S, S−, S+ and S×3 at every budget. Keep failed fits visible. Block each
prior learned from an incomplete set of sources. Compute per-cell mean held-out
CRPS across two sweeps before comparing paired percentage changes. Report
coverage and absolute errors alongside prediction, and examine factor contrasts
on paired cells. Comparisons conditional on fixed factor levels separate
mechanisms better than a single joint stress test. Nine identities do not
support a population-level conclusion.

Results are written to results/e0b_v13_factorial.json. The script refuses to
overwrite the first completed or partial artifact. No cohort input is used.
