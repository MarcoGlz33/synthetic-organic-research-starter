# Originality audit — 8 October 2026

This is a targeted primary-source comparison, not an exhaustive novelty certification. We searched combinations of Allen Cell Types, hierarchical priors, empirical Bayes, cross-cell transfer, simulator mismatch and adaptive physiological characterization; then inspected original publications and author code. Secondary search listings supplied leads only.

| Closest predecessor | What is already established in that work | Consequence for this project |
|---|---|---|
| [Teeter et al. 2018](https://www.nature.com/articles/s41467-017-02717-4) | GLIF fitting and fresh-noise prediction on Allen cells. | Calling a fitted neuron a synthetic counterpart is not a contribution. Preserve its protocol as a reproduction baseline. |
| [Gonçalves et al. 2020](https://elifesciences.org/articles/56261) | Simulation-trained inverse inference for mechanistic neural models. | The two-way simulation/inference loop is established. Our implementation must add a measurable question. |
| [Gao, Deistler & Macke 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/fdd565f63f49776bef620e0ce368a492-Abstract-Conference.html) | Generalized Bayesian inference under simulator mismatch, including Allen intracellular data and a Hodgkin–Huxley example. | This is the closest mismatch baseline. Its cost/temperature-defined target is not automatically a calibrated biological posterior. |
| [Zdeblick et al. 2023](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011509) | Shared functional cell-type models improve single-cell predictions using hierarchical GLMs. | Sharing information across cells is also established. Include a hierarchical GLM, not just isolated fits, when testing transfer. |
| [Vandegar et al. 2021](https://proceedings.mlr.press/v130/vandegar21a.html) | Neural empirical Bayes/source-distribution estimation for SBI. | Learning a useful prior is not by itself novel. Compare the source-estimation assumptions and target evidence. |
| [Gontier et al. 2023](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011342) | Bayesian stimulus selection for synaptic characterization with biological recordings. | Uncertainty-guided measurement is an established component; online utility must be evaluated, not assumed. |
| [Tolley et al. 2024](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) | SBI and diagnostics for biophysical generators of MEG/EEG. | A cell/circuit-to-macroscopic observation model already has precedent. This is a later architecture comparison, not a reason to begin with all modalities. |
| [Wang et al. 2025](https://www.nature.com/articles/s41586-025-08829-y) | Visual-population foundation modeling and transfer. | Reuse its released model to establish what population prediction already achieves. Separate learned readouts from strict zero-shot claims. |
| [Sun et al. 2026](https://proceedings.mlr.press/v306/sun26ae.html) | Observation- and temperature-conditioned approximation of a tempered posterior family. | Inspect as a current inference alternative; do not equate powered likelihoods with arbitrary discrepancy posteriors. |

## Candidate contribution, now narrowed

**Under donor-disjoint, low-calibration input–output prediction, when do source-derived biological priors help, when do they induce negative transfer, and can a calibrated predictive check detect that failure before a decoder becomes unreliable?**

The potentially useful result is the combination of a clean benchmark, meaningful existing baselines, calibration curves, source–target mismatch controls and an evidence-based fallback rule. Do not claim the combination is new until the closest methods have been compared at the experiment level. A rigorous negative result can be useful.

A factorial experiment should vary prior informativeness, source–target population match, allowed target evidence and simulator family. Hold the observation model, final stimuli and compute accounting fixed. A “better prior” that wins only because it used extra target recordings is not a gain in transfer.

## Concrete exposure finding

The author repository [neuralgbi](https://github.com/mackelab/neuralgbi) includes `gbi/hh/support_files/extract_AllenDB_python2.py`, listing specimen 464212183/sweep 33 among extraction examples. This proves code-level exposure, not every checkpoint's training history. It is sufficient to keep that specimen out of our final confirmatory cohort. The 16 proposed Scnn1a VISp4 candidates contain none of the specimen IDs in that inspected list; other published exposure remains unresolved.

The same repository's HH instructions show substantially larger simulation counts than the initial brief's laptop pilot. Therefore the pilot is an engineering feasibility exercise; it is not presented as a matched-budget reproduction of the published result.

## What would strengthen or defeat originality

Strengthen: a previously untested, clearly specified transfer/mismatch regime; reproducible gains over both hierarchical and mismatch-aware baselines; dependable warning of negative transfer; independent biological replication.

Defeat: a predecessor already evaluates the same regime with the same safeguards; gains vanish against hierarchical GLMs; apparent improvement comes from exposed target fits or wider uninformative intervals. Redirect toward reproduction, benchmark quality or a more focused failure analysis rather than renaming existing techniques.
