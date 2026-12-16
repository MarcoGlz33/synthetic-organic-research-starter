# Sources and redistribution

This package contains newly authored analysis/code plus selected public factual metadata. Upstream data and software retain their own terms; availability does not imply a universal license. Do not infer a checkpoint license from its repository's software license.

Primary source URLs, dates, file hashes and download outcomes are retained in `evidence/source_manifest.json`, the resource registry and research brief. Full third-party articles, webpages, README/source snapshots, weights and raw Allen recordings are not included. Refer to the original sources for those materials. Narrative metadata identify a CC0 dataset; Allen metadata and recordings are subject to Allen Institute terms. The FNN release's checkpoint-specific permission remains an audit item.

No third-party code was executed for scientific inference. `src/` and the audit scripts are authored for this handoff; they are deliberately limited implementations, not endorsed replacements for AllenSDK or the cited methods. No global license is imposed here on upstream materials or on the user's project.

## Allen Institute data (public release, 16 December 2026)

This repository is shared publicly for **non-commercial research only**. Files in `evidence/` (Allen Cell Types Database API metadata and model configurations) and analysis results in `results/` derived from Allen recordings are Allen Institute Content, used under the Allen Institute Terms of Use (https://alleninstitute.org/terms-of-use/), which permit use and distribution for research or other noncommercial purposes. Do not redistribute that content for commercial purposes without the Allen Institute's written permission. Allen Institute names and logos are not licensed.

Data citation: Allen Institute for Brain Science (2015). Allen Cell Types Database [dataset]. Available from celltypes.brain-map.org. © 2015 Allen Institute for Brain Science. Primary data come from specimens listed in `evidence/` and `experiments/E0_cell_prior_transfer/eligibility_lock_raw.json`. See the Allen Brain Map Knowledge Base (knowledge.brain-map.org) for dataset-specific citations.

No raw Allen recordings (NWB files) are included; `scripts/fetch_sample.py` and `scripts/fetch_cohort.py` download them from the Allen Institute and check their hashes. The project's own code and text carry no open-source license unless one is added by the owner.
