# Synthetic–Organic System Identification
## Research strategy and complete Devin execution brief

Prepared and extended 8 October 2026. This replaces the original brief and is self-contained: give the entire document and the companion starter ZIP to Devin. The completed audit in Section 10 and executable E0 v2 protocol in Section 11 refine the earlier proposal.

**Verification status:** the original brief was read in full. Primary documentation, papers, author code and public release metadata were checked. One 97,107,384-byte Allen NWB recording was downloaded, hashed and seven noise sweeps inspected; a small synaptic event table and FNN archive manifests were also inspected. A deterministic synthetic inverse/forward smoke example and seven software tests ran successfully. No pretrained neural network, organic transfer experiment, SBI training or published scientific result was reproduced. The companion package records exact evidence and remaining verification limits.

## 1. Assessment: what the idea can become

The strongest idea is a **closed loop between candidate biological mechanisms and independently measured consequences**. Biological constraints define candidate models. Simulations predict measurements. Recordings update competing explanations. Withheld inputs, observations, and interventions test those explanations. Missing information should produce explicit uncertainty and, where feasible, a proposed discriminating observation.

The central uncertainty is whether available measurements constrain these models enough to improve prediction and adaptation beyond simpler alternatives. A model can fit recordings while assigning the wrong mechanism, importing assumptions from its prior, or exploiting stimulus and recording artifacts. Connecting more resources helps only when their relationship supplies a defensible constraint.

Initially seek **useful, uncertainty-aware functional models at specified scales**. “Synthetic counterpart” means a model of declared observables, inputs, and experimental conditions. Whole-brain functional emulation remains a motivation. None of the early experiments would establish recovery of an individual mind, personal memories, consciousness, or identity continuity.

### 1.1 Critique of the original proposal

| Idea | Assessment | Research consequence |
|---|---|---|
| Bidirectional simulation and inference | Strong framing, with substantial precedent. Simulation-based inference (SBI) has already been used to infer mechanistic neural models. [S3] | Novelty must lie in a demonstrated improvement in transfer, uncertainty, model criticism, efficiency, or experimental design. |
| Biological knowledge before individual fitting | Useful when encoded as explicit constraints or source-derived priors. | Compare against weak priors with the same model family, target evidence and computational budget. |
| Multiple explanations for missing data | Scientifically appropriate. | Preserve posterior diversity and prior sensitivity; test whether the candidate families omit the generating mechanism. |
| Stable decoding under drift | Existing methods address parts of it. NoMAD uses an initially supervised decoder and later adaptation. [S9] | Define the change being handled and exactly which target-session information adaptation consumes. |
| Pretrained models as building blocks | More relevant resources exist than the original list makes clear. A released mouse visual-cortex foundation model includes a MICrONS-specific model. [S5] | Audit it as a major population-level comparison. A newly trained readout is adaptation, not strict zero-shot transfer. |
| Inventory before architecture | Correct, but collecting links alone will not settle the science. | Replace the arbitrary 60–100-resource target with evidence-coverage and dataset-feasibility gates. |
| Unlabeled recordings become psychological concepts | Needs external grounding and assumptions absent from raw signals alone. | Use measured stimuli, behavior, reports or tasks, and state exactly what those labels establish. |

**Established or documented:** paired input–output cell recordings, released neural models, some structure–function correspondences, stimulus-grounded population models and restricted adaptation methods exist. Their existence does not establish universal decoding or interchangeable measurements.

**Our inference:** a tractable contribution could be an open benchmark and method for biological-prior transfer under simulator misspecification, with explicit target-calibration budgets and uncertainty checks. This is a promising direction, not a verified novelty claim. Search close prior work before claiming originality.

**Speculative:** a universal synthetic model that reconstructs individual cognitive organization across modalities or species. Public population evidence can constrain priors; it cannot supply an unobserved person's particular memories or synaptic state.

### 1.2 Formal model and information limits

Separate the biological mechanism from the recording process:

\[
z_{t+1}=F_m(z_t,u_t;\theta)+\eta_t,\qquad
x_t=H_q(z_{0:t};\phi)+\epsilon_t,\qquad
y_t\sim B(z_{0:t},u_{0:t};\beta).
\]

- `m`: mechanism family; `z`: hidden dynamical state; `theta`: mechanism parameters.
- `u`: known inputs, such as injected current or visual stimuli. Unmeasured inputs must be acknowledged or modeled.
- `q`, `H`, `phi`: modality, observation process and measurement parameters. Filtering, calcium kinetics, head geometry, reference and hemodynamics belong here when relevant.
- `x`: recordings; `y`: independently measured behavioral or stimulus-related targets. Behavior can instead be an input; declare its role to prevent circular prediction.

Infer a distribution over mechanisms, states and observation parameters given fitting evidence and documented priors. Predict locked test evidence by integrating over that uncertainty. A posterior over a finite set of families does not cover all possible biology.

**Functional identification is not unique mechanism recovery.** Under an invertible state transformation, transformed dynamics and observations may generate identical recordings. Mechanistic parameters can also compensate for each other. Excellent prediction therefore need not identify a unique embedding, parameter set or wiring diagram. Auxiliary variables can support identifiability under specific assumptions, as in nonlinear ICA; they do not make arbitrary unlabeled brain signals uniquely interpretable. [S12]

This is more central here than “backpropagation versus spikes.” Differentiable optimization, spiking simulation and local plasticity are modeling choices. None eliminates missing observations, confounded inputs or many-to-one measurement maps.

| Limitation | What algorithms can and cannot do | Evidence that would change the assessment |
|---|---|---|
| Different mechanisms have identical observable consequences | Cannot resolve equivalence using the same evidence alone. | A new input, modality or intervention separates predictions, and measured outcomes discriminate between them. |
| No semantic anchor for a latent coordinate | Can discover structure; cannot warrant a unique psychological interpretation. | Independent behavior/stimulus correspondence generalizes to held-out conditions and people. |
| Limited target labels | Transfer, self-supervision and hierarchical priors may reduce requirements. | Calibration curves beat strong baselines on disjoint targets. |
| Sensor instability mixed with biological change | Partly tractable when reference measurements distinguish causes. | Synthetic factor separation plus real tracking or sensor evidence supports attribution. |
| Simulator omits important mechanisms | More training on the same simulator does not repair the omission. | Model criticism detects failure and a justified alternative improves independent prediction. |
| Large heterogeneous archives | Subsetting and observation-specific interfaces can make work practical. | A small, reproducible access and prediction path works without hidden manual curation. |

## 2. Definitions and falsifiable research questions

### 2.1 Definitions required in every experiment

**Strict target zero-shot:** parameters, normalization, readouts and calibration choices are fixed before seeing target-subject/session recordings. Processing a test input window is inference. Updating a model using a target calibration set is not strict zero-shot. Declare permitted source supervision and auxiliary inputs.

**Unlabeled target adaptation:** target recordings update parameters, normalization, alignment or a posterior without target behavioral labels. This still consumes person-specific evidence; it is not “no calibration.”

**Few-shot calibration:** count target seconds, independent trials/sweeps, labels and sessions, not just optimization steps. Amortized inference from a target current–voltage trace conditions on target evidence even if no gradient step occurs.

**Biologically informed:** name the equation, range, distribution, topology, time constant or measurement constraint, its source, and whether it is hard or soft. A biological metaphor or SNN label is insufficient. Remove the constraint in an ablation.

**Validation:** evidence not used to fit parameters, select priors, tune hyperparameters, choose checkpoints or design the final metric. Distinguish numerical checks, synthetic parameter recovery, organic prediction and intervention prediction. Success at one level does not imply the others.

**Drift:** distinguish observation drift (gain, reference, electrode position, missing channels), latent dynamics change, behavior/task-distribution change and altered experimental conditions. Signal change alone does not establish synaptic remodeling.

### 2.2 Questions and tests

These are proposed experiments, not claims of capability. Freeze thresholds after development-only pilots and before inspecting final test outcomes.

| Question and hypothesis | Evidence and experiment | Baselines | Success metrics | Failure condition |
|---|---|---|---|---|
| **Q1: Do biological priors reduce calibration?** Source-derived priors improve unseen-cell prediction at fixed target evidence. | Disjoint source/target Allen cells with known current and voltage. Fit one stimulus family, predict another; compare biological and weak priors under identical budgets. | Population predictor; local basic/adaptive GLIF fits; current/history GLM; weak-prior inference. | Held-out spike-count CRPS, target-calibration curves; secondary timing and subthreshold-voltage errors; uncertainty across cells/donors. | No useful gain over the best simple baseline, or gain disappears under grouped splits or removal of leaked target fits. |
| **Q2: Can the system recognize a wrong or insufficient model?** Probabilistic inference plus model criticism is more trustworthy than one best fit. | Known synthetic generators within and outside the fitted family; then withheld organic stimuli. Omit a mechanism deliberately and vary measurement nuisance parameters. | Point fit; fixed-variance predictor; posterior without model criticism. | Synthetic calibration; real predictive coverage/sharpness and proper scores; OOD error detection and risk–coverage curves. | High confidence during systematic prediction failure, or intervals cover everything without useful precision. |
| **Q3: Which changes can adaptation absorb safely?** Restricted observation adapters handle sensor drift while flagging changes requiring dynamics updates. | Independently vary observation, dynamics and task distribution synthetically; later use longitudinal recordings. Compare frozen, observation-only and joint adapters. | No adaptation; affine alignment; recent-window refit. | Future-block prediction, recovery time, calibration and false attribution on synthetic data with known change causes. | Adapter hides real dynamics changes, forgets earlier performance, or requires future-session data unavailable online. |
| **Q4: Can uncertainty select useful evidence?** Model disagreement improves prediction per acquired trial. | Synthetic stimulus bank, then replay selection among recorded conditions. Keep a distinct final test bank. | Random selection and repeated-measurement selection at equal cost. | Held-out error versus acquired trials; model-dependent information gain as a secondary metric. | Posterior narrows without prediction gain, or selected observations leak final test information. Offline replay cannot validate an unrecorded intervention. |
| **Q5: Can representations transfer grounded information?** Shared representations reduce calibration for a defined stimulus/behavior task. | Later visual population data, Narratives or NSD. Separate subject, session and stimulus holdouts. | Ridge maps on frozen features; linear latent models; nuisance controls. Include stimulus-only controls only where stimulus is a permitted input. | Held-out prediction/retrieval with fixed candidate sets; calibration curves; repeat-based ceilings where feasible. | Effects disappear for new stimuli or after low-level sensory/behavior controls. No arbitrary thought-reading claim follows. |

For Q1–Q2, zero target sweeps means a population-prior predictive baseline; conditioning on a sweep is adaptation. For Q3, no-target-label adaptation is separate from strict zero-shot. For Q5, new subject and new stimulus are different generalization axes.

## 3. Resource connection matrix

Classify particular connections, not entire resources:

- **D — Directly supported:** documented correspondence at the stated scope.
- **P — Plausible, requiring validation:** a defensible modeling operation whose usefulness or transportability remains unproven.
- **S — Speculative:** no adequate measured correspondence currently supports the inference.

An **evidence link** joins documented records; **prior transfer** constrains a target using other specimens; **representation alignment** estimates feature correspondence; **joint training** shares parameters/objectives; **validation** tests independent predictions. Standardized NWB/BIDS files enable none of these automatically.

Scales below are qualitative. Record exact sample rates, durations and preprocessing from the chosen files.

| Connection / operation | Supplies and same-entity status | Species, scale, time and correspondence | Mapping required; information missing | Classification and test |
|---|---|---|---|---|
| **Allen current clamp ↔ GLIF**; evidence link, inference, prediction [S1–S2] | Injected current, voltage, and published configurations linked to corresponding cells where available. | Mouse or human cells; fast electrophysiology. Specimen ID, sweep ID, waveform, time index and model metadata. Start mouse-only. | Preserve units, sampling and stimulus intervals. GLIF spikes/resets differ from measured waveforms. No intact-network connectivity is recovered. | **D** for documented association; **P** for prior-transfer gain. Verify IDs and alignment, then predict a held-out protocol. |
| **Allen morphology ↔ biophysical models**; constraints [S1] | Morphology and physiology overlap for some specimens; detailed models cover a subset. | Cell/dendritic geometry versus fast voltage. Specimen/model IDs and SWC geometry. | Compartment mapping, reconstruction QC and channel assumptions. Geometry does not uniquely determine conductances; processes can be truncated. | **D** only for confirmed overlap; **P** for added physiological inference. Compare fresh-stimulus prediction to point neurons. |
| **Cell classes / ABC Atlas / NeuroMorpho → priors**; prior transfer | Population taxonomy/morphology, usually different cells, animals or assays. | Molecular/morphological features versus voltage; taxonomies and ontology crosswalks, not shared traces. | Explicit probabilistic mapping, species/region restrictions and uncertain classifications. Individual conductances and state remain unknown. | **P**; detailed pairing still to audit. Compare broad versus class-conditioned priors on held-out donors/classes. |
| **MICrONS EM ↔ calcium**; evidence link, possible joint modeling [S4] | Structure and activity from the same mouse cortical specimen, for a matched subset. | Nanometer anatomy versus cellular calcium time series. Versioned session/scan/field/unit-to-structural-target mapping. | Pin registration/materialization and QC; model calcium kinetics and deconvolution uncertainty. Synapse counts lack complete effective weights and external inputs. | **D** for documented matches; **P** for predictive constraints. Compare matched versus shuffled structure with equal capacity. |
| **Visual foundation model ↔ MICrONS**; model application, transfer [S5] | Released specimen-specific model predicts activity from video and behavioral covariates. Same specimen only for its corresponding model/readout. | Stimulus-driven populations; stimulus timing, unit metadata and checkpoint association. | Match preprocessing, temporal alignment and covariates. Derived model properties are predictions, not independent measurements. | **D** for released application; **P** for new inference or transfer. Audit exposure and test truly held-out stimuli; new readout training counts as adaptation. |
| **Allen Visual Behavior ophys ↔ days**; evidence link, adaptation [S6] | Repeated imaging can follow populations across days; verify actual tracked subsets. | Mouse cortex, calcium, trials and longitudinal sessions; animal/session/tracked-cell/event metadata. | Registration, missing cells, calcium kinetics and changing behavior. Neuropixels is a separate cohort/modality, not automatically the same cells. | **D** at documented repeated-imaging scope; **P** for drift attribution. Use future-session tests and matching-quality sensitivity. |
| **IBL Brain-Wide Map ↔ shared dynamics**; pooled training/prior transfer [S7] | Standardized task, spike and behavior data across mice/sessions; pooled brain-wide coverage. | Spikes and task events; session/probe/unit IDs, atlas coordinates and synchronized trials. | Observation masks and animal/session/region effects. Atlas labels do not establish same neurons or simultaneous unrecorded interactions. | **D** within sessions; **P** across animals. Compare hierarchical and independent fits on new mice/sessions. |
| **NoMAD ↔ longitudinal releases**; reproduction/adaptation [S9] | Published motor recordings and behavior, including Jango_ISO_2015 and Chewie_CO_2016 release groups. | Macaque spikes, movement and multiple sessions; release-specific chronology and identifiers. Same animal does not imply tracked units. | Reproduce initial supervision and later adaptation separately. Audit full-session versus past-only access. | **D** for paper/data association; **P** for other domains. Use matched budgets and chronological holdouts. |
| **C. elegans perturbations ↔ connectome/atlases**; evidence pooling [S8] | Optogenetic responses and named-neuron resources; often pooled across different worms. | Identified neurons, optical perturbations and calcium; named-neuron rather than universal same-specimen joins. | Worm-appropriate dynamics and optical observation model; do not assume vertebrate-like spiking. Responses include indirect paths and state dependence. | **D** for documented atlas links; **P** for mechanism inference. Hold out perturbation targets/responses and compare effective-connectivity baselines. |
| **HCP ↔ TVB / MNE**; within-person links and simulation [S10] | Human anatomical/diffusion and other modalities, participant availability to verify; regional and forward-model software. | Millimeter/regional anatomy, slow BOLD, fast electrophysiology; participant, parcellation and coordinate mappings. | Tractography uncertainty, aggregation, head geometry or hemodynamics. Tracts are not synaptic weights; no cell-scale reconstruction. | **P** until specific participant/modality compatibility is verified. Predict withheld modalities/conditions against simpler regional models. |
| **Narratives / NSD ↔ semantic encoders**; grounding/alignment [S11] | Stories or images paired with human fMRI; generally different cohorts between resources. | Voxel/ROI BOLD over seconds versus language/image features; stimulus IDs/timestamps and participant IDs. | Hemodynamic lag, feature pooling and nuisance control. Stimulus meaning is not the total content of subjective experience. | **D** for within-resource stimulus links; **P** for our semantic mapping. Test new subjects and stimuli independently and jointly. |
| **LaBraM / CBraMod / REVE ↔ EEG tasks**; encoder transfer [S13] | Pretrained representations and task datasets; no shared individual implied. | Scalp channels, windows and montage; dataset/subject/session provenance determines overlap. | Units, references, channel locations, filters and model-specific preprocessing; task heads may need fitting. No missing circuit mechanisms or semantic labels are supplied. | **P** pending checkpoint/input/exposure audit. Compare linear features with held-out subjects and count calibration. |
| **All resources → an individual human brain emulation** | Partial evidence across organisms and scales; no complete individual join. | No shared complete measurement target. | Requires justified multiscale models, richer individual evidence and new validation criteria. | **S**. Earlier successes do not establish this connection. |

The first actionable chain is cell recordings → constrained simulator → inference → held-out current-response prediction. The visual foundation-model/MICrONS chain is a parallel audit priority, not an assumed plug-in to that cell model.

```mermaid
flowchart TD
  K["Documented priors"] --> C["Candidate mechanisms"]
  F["Fitting recordings"] --> I["Inverse inference"]
  C --> I
  I --> P["Posterior candidates"]
  P --> O["Simulated measurements"]
  U["Known test inputs"] --> O
  O --> V["Independent prediction test"]
  H["Locked biological outcomes"] --> V
  V --> R["Reject or revise family"]
  R --> C
```

After revision based on a test outcome, that outcome is development evidence. A new confirmatory claim needs untouched evidence; repeatedly optimizing against a test set does not constitute independent validation.

## 4. Competing architectures

Compare architectures at the same scale and task with matched information access. A cell simulator and an EEG encoder are not competing solutions merely because both involve neural data.

### A. Mechanistic simulator with probabilistic inference

Begin with a low-dimensional GLIF or related cell model. Source cells define hierarchical parameter priors. The simulator predicts states given current; the observation model produces voltage/spikes with declared noise and masking. Start with ordinary fitting or sampling; amortized SBI is justified if repeated inverse problems warrant its simulation cost. [S1–S3]

**Strength:** explicit mechanisms, parameter alternatives and input/intervention predictions. **Failure:** wrong model families or recording assumptions can produce plausible, confident, incorrect posteriors. **Selection experiment:** Q1–Q2, including held-out generator families and fresh organic stimuli.

### B. Learned conditional latent dynamics

Use an encoder, latent transition model and modality-specific observation heads. Start with a driven linear state-space model. Add a compact recurrent/nonlinear model only if it improves locked predictions. LFADS/CEBRA are relevant but have different objectives; an embedding is not by itself a simulator. The released visual model is a concrete stimulus-to-population comparison. [S5, S14]

**Strength:** flexible functional prediction where detailed mechanisms are unavailable. **Failure:** coordinates lack guaranteed biological meaning; hidden inputs masquerade as dynamics; alignment suppresses genuine change. **Selection experiment:** new-input/new-subject prediction with fixed calibration and nuisance controls.

Use predictive likelihoods or proper scores appropriate to voltage, counts, calcium or BOLD. Masked prediction and multistep forecasting can supplement them. Contrastive learning needs justified positives and careful negatives; adjacent correlated windows can create misleading tasks. Behavioral conditioning supplies supervision even without manually labeling every time sample.

### C. Mechanistic model plus restricted learned discrepancy

Add a small residual or learned observation component to A—for example, a bounded measurement correction or slow latent input. Select the least flexible correction supported by residual structure. Compare against A, B and a residual-only ablation.

**Strength:** accommodates omissions while retaining useful constraints. **Failure:** an unrestricted residual can explain away every mechanism error and destroy interpretability. **Selection experiment:** omit a known mechanism, test new inputs, and vary residual capacity. If prediction improves but parameters become unstable, report functional prediction with discrepancy, not recovered biology.

### 4.1 Component responsibilities

| Component | Interface or artifact | Simplest baseline | Failure check |
|---|---|---|---|
| Biological priors | Named parameters, units, constraint distributions and source provenance | Broad bounded prior and source mean | Remove constraints; test source–target mismatch and prior sensitivity. |
| Dynamics | `simulate(params, inputs, initial_state, rng) -> states` | GLIF for cells; driven linear state model for populations | Integration-step convergence, stability and declared initial state. |
| Observation | `observe(states, geometry, nuisance, rng) -> measurements` | Identity plus measured noise for voltage; appropriate linear/count model for populations | Unit/filter/time alignment checks. MNE/TVB are scale-specific tools, not universal conversions. [S10] |
| Inverse inference | `infer(fit_data, prior, budget) -> samples` | Regularized fit with uncertainty baseline; conventional sampling when feasible | Separate optimization error, unidentifiability and family mismatch. |
| Grounding | External target definition, timing and provenance | Linear/ridge map from frozen features | No psychological labels assigned solely by inspecting clusters. |
| Drift adaptation | Past target data plus frozen core → declared adapter | Frozen model, affine observation alignment, recent-window refit | Chronology, forgetting and observation-versus-dynamics ablations. |
| Uncertainty | Predictive samples/intervals, proper scores and sensitivity analysis | Repeat variability and simple probabilistic predictor | SBI calibration concerns its assumed generator, not biological truth. [S3] Ensembles are not automatically calibrated posteriors. |
| Validation | Locked split, scorer and audit log | Strong simple model with identical inputs | Withheld outputs/interventions; targeted nulls and shuffle controls. |

A state-space sequence architecture, including a Mamba-style candidate, may efficiently retain history. It does not automatically identify drift causes, stabilize decoding or eliminate calibration. First compare a small state model with session-specific observation parameters against an equal-budget longer-context alternative. Synthetic tests should vary gain/mixing, channel loss, actual transitions and task occupancy separately and together. Report full-session transductive adaptation separately from online adaptation using only past information. [S9]

## 5. First experiment: source-informed cell inference

**E0 question:** Can biological priors from other cells, combined with synthetic-trained inference, explain a new cell from limited input–output recordings and predict its response to a different current waveform better than conventional fitting?

Synthetic → organic generates candidate voltage/spike responses. Organic → synthetic updates candidate distributions using measured inputs and responses. This tests transfer and uncertainty with directly observable consequences. It does not test psychological decoding, and single-cell success does not demonstrate population or whole-brain scalability.

### 5.1 Dataset and splits

Use **Allen Cell Types mouse intracellular current-clamp recordings and corresponding GLIF metadata**. Published GLIF work used separate training and test noise stimuli. Verify the selected files' actual `Noise 1`/`Noise 2` labels, waveforms and sweep roles; do not assume every cell has them. Published GLIF configurations are precedents and historical baselines, not biological ground-truth parameters. [S1–S2]

The completed audit selected development specimen **469803127** (donor 418778114, VISpm5), raw file **491201641**, Noise 1 sweeps **55/57/59/61** and Noise 2 **56/58/60**. All are exposed development evidence. Sixteen metadata-verified Scnn1a-Tg3 VISp4 candidates from distinct donors support a provisional **8 source / 4 development / 4 pilot-test** split. This replaces the earlier rough sample-count proposal: four test cells permit feasibility findings, not a powered generalization claim. Raw cohort QC and a larger download envelope remain gates. Section 11 and the companion manifests specify the actual IDs.

Source cells alone supply learned priors and amortized training choices. For each target, expose only allowed calibration sweeps. Group all repeats of a waveform family in their declared role; nearby windows from one trace are not independent samples. Lock another waveform/family for final prediction. Test responses, target fitted parameters and full-record normalization cannot enter inference or tuning.

Published target models may have seen relevant sweeps. Quarantine them as exposure-labeled historical references unless compatible fitting exposure is demonstrated. Never silently use them to initialize target priors or call them clean held-out comparators.

### 5.2 Implementation sequence

1. Reuse or implement a documented basic GLIF and one adaptive variant. Select approximately 6–10 inferable parameters after sensitivity checks; fix the rest transparently. NumPy/SciPy suffice for initial work. Add PyTorch/`sbi` for the inference comparison. Keep Allen access tooling in an isolated compatible environment; inspect NWB versions before choosing an alternative reader.
2. Check numerical stability and synthetic recovery. Include a generator outside the inference family, such as an omitted adaptation mechanism, plus nuisance variation. Do not validate exclusively with the same equations and preprocessing used for inference.
3. Fit a regularized source-derived prior and compare a weak prior over the same admissible support. Test widened priors and source-class mismatch. Do not exclude targets merely because a source subgroup lacks their properties.
4. Benchmark ordinary local optimization and probabilistic inference. About 1,000 short simulations can profile runtime and information content. Scale toward roughly 10,000–50,000 only if measured cost and diagnostics justify it. These planning ranges do not guarantee adequate inference. Store seeds/parameters and necessary summaries instead of every full trace where reproducibility permits.
5. Condition on zero, one and several target sweeps where available. Predict locked responses without feeding observed test spikes back into the model. Known test current is a legitimate input.
6. If justified, compare uncertainty-guided selection from recorded stimulus banks against random selection. Keep final evaluation stimuli separate. Offline replay is not a newly performed physical intervention.

### 5.3 Baselines, metrics and continuation gate

Required baselines: population-prior prediction; locally fitted basic/adaptive GLIF; regularized current-filter/spike-history model with autonomous held-out prediction; **hierarchical GLM**; weak-prior inference with identical simulator and simulation budgets. Add a reduced, explicitly budgeted **GBI/ACE mismatch-aware comparison**, because closely related Allen inference work already exists. A compact learned dynamical comparator comes after these work. See the originality audit in Section 10.

**Proposed primary outcome:** CRPS of predictive spike counts in fixed 20 ms bins on withheld protocols, aggregated within cell and then across cells. Change the metric on development data if the firing regime makes it inappropriate, then freeze it. Report firing rates and a mean-rate predictor to expose trivial sparse-spike success. Proper probabilistic scoring requires predictive variability from a declared noise/process model, not arbitrary ensemble spread.

**Secondary outcomes:** spike-timing distance at a preregistered timescale; subthreshold-voltage RMSE; predictive coverage and sharpness; error versus target evidence; runtime. Consistently mask documented spike/reset intervals for subthreshold voltage because GLIF does not reproduce full action-potential waveforms and may mark spike-cut intervals missing. Report the excluded fraction. [S1]

Use repeat recordings to estimate variability and useful performance bounds where available. Bootstrap independent cells/donors, not correlated time bins. Report all targets and failure cases, not only representative good traces. Do not use locked outcomes to select the method.

Synthetic evaluation includes simulation-based calibration under the assumed generator, coverage of identifiable parameter combinations and held-out-family stress tests. On organic recordings, assess predictive calibration; true parameters are unknown, so do not claim parameter recovery.

**Provisional gate:** useful low-calibration improvement over the strongest simple baseline, no material loss of calibration, and a reproducible runtime/access path. Define a practical effect threshold after the development pilot—for example, a 5% relative CRPS reduction if meaningful given its scale and repeat variability—and freeze it before testing. Uncertain pilot effects warrant replication, not universal claims. If priors fail, investigate source mismatch, insufficient input excitation, inference error and simulator omissions before enlarging the model.

## 6. Staged program

Planning estimates assume CPU-first work on a roughly 16 GB laptop and no paid services. The owner previously reported a desktop with 32 GB RAM and an NVIDIA GPU; confirm available hardware and VRAM before using it as a dependency. No hardware was inspected here. Time estimates are focused effort, not commitments. Only Phase 0 is immediately authorized; later phases require a selected experiment and agreed resource envelope.

| Phase | Work and deliverables | Dependency and gate | Estimated resources; stop/redirection criteria |
|---|---|---|---|
| **0: Evidence audit** | Registry, connection graph, actual E0 specimen/sweep candidates, visual-model exposure audit, gaps and execution protocol. | Finish when each E0 dependency has provenance, access status, observation assumptions, split feasibility and a next action. Cover later roles with representative evidence or explicit gaps. | Several days to ~2 weeks; metadata/small samples, **500 MB cumulative download cap**. If E0 access fails, assess another public known-input cell dataset before changing the question. |
| **1: Controlled synthetic tests** | Numerical checks, known-truth inference, mismatch benchmark, runtime profile and simple baselines. | Fixed family, units and task; advance if inference works on identifiable quantities and exposes important failure. | ~1–3 weeks; CPU-first and several GB working space. Scale simulations only after profiling. Reduce scope if needed, without silently changing the hypothesis. |
| **2: Organic transfer** | E0 with grouped splits, calibration curves, uncertainty and controls. | Synthetic checks pass; usable sample and frozen evaluation manifest exist. | ~2–4 weeks; potentially a few GB, subject to measured sizes and a new envelope. No automatic archive download. Retain informative negative findings. |
| **3: Independent predictions / interventions** | Replicate across new current protocols/cells; select a population visual-model comparison or public perturbation study. | Earlier results justify a particular next-scale hypothesis; withhold inputs/perturbations. | ~3–6 weeks for a bounded study. Subsets may fit a laptop; pretrained models may benefit from a GPU. Large MICrONS assets require subset/query planning. [S4] |
| **4: Longitudinal adaptation** | Synthetic change-factor separation plus longitudinal motor or tracked ophys work; online/full-session distinction and forgetting tests. | Fixed-session predictive baseline works; chronology/tracking sufficient for the claim. | ~3–6 weeks; session selection determines disk/compute. If change causes cannot be separated, report adaptation performance without biological attribution. |
| **5: Broader grounded cognition** | One defined stimulus/behavior/semantic task; subject × stimulus holdouts; nuisance controls. | Stable predictive representations, complete calibration accounting and an agreed grounded target. | ~1–3 months for a modest study. Prefer documented ROI/features to whole imaging archives. Stop broadening if gains rely on leakage or uncontrolled confounds. |

Cell success does not prove population transfer. Phase 3 introduces a new hypothesis and validation problem. Longitudinal and cognitive branches may proceed after a suitable population baseline; do not force every scale through one universal architecture.

## 7. Devin execution specification

### 7.1 Role and scope

Act as research engineering lead. The owner has psychology, Python and ML foundations, no wet lab and bounded compute. Explain unfamiliar biology concretely. Preserve the larger ambition while treating proposed architectures as hypotheses.

**Continue from the completed Phase 0 starter:** inspect repository instructions and continuity files, preserve unrelated work, validate the supplied registry/code, and resolve E0a development-only observation/QC details. Do not repeat the entire audit or reacquire every source. Use the verified manifests and E0 v2 protocol to propose the next bounded experiment. Cohort training and large downloads remain deferred to their decision gates.

Read-only research, local documentation/code, isolated environments and small permitted public downloads are authorized. Small-sample inspection does not authorize the later training program. Do not train large models, buy compute, accept account agreements, apply for restricted access, contact researchers, change external accounts or publish externally without specific authorization. Record blockers and continue independent audit work.

The **500 MB cumulative cap** applies to acquired datasets, checkpoints and installation/download payloads during this phase. Prefer existing tools and remote manifests. Track transfer sizes and projected uncompressed storage separately. If an essential file exceeds the cap, complete the rest of the audit and present its exact access plan with a scoped expansion request. Do not split acquisitions to evade the cap.

### 7.2 Priorities and stopping rule

1. Resolve Allen/GLIF to actual specimens, protocols and sweep availability; audit target-model exposure and establish a minimal access path.
2. Audit the released visual foundation model/MICrONS connection, distinguishing measured outputs, derived predictions and checkpoint training data. The 2026 correction has now been read; use corrected Methods and the pinned implementation before quoting results or rebuilding the model. [S5]
3. Audit neural SBI precedents and a minimal inference environment. Search close work on hierarchical priors, simulator mismatch, active cell characterization and cross-cell transfer, including negative results.
4. Resolve one concrete longitudinal option and one perturbation option. Verify actual release manifests; a paper does not guarantee an accessible download.
5. Assess human grounding and EEG encoders as later branches. Include targeted searches for intracranial/MEG, plasticity, neuromodulation and observation-model validation; document gaps rather than padding the list.

Phase 0 ends when E0 has a pinned feasible manifest/protocol or sufficiently precise blockers to select an alternative. Every major role—prior, observation, inference, grounding, longitudinal change, perturbation and validation—needs a useful representative or an explicit gap. Do not claim to inventory every neuroscience resource.

### 7.3 Repository layout

```text
README.md
PROJECT_STATE.md
DECISIONS.md
docs/
  research_brief.md
  evidence_audit.md
  connection_matrix.md
  verification_log.md
  next_phase_options.md
registry/
  resources.json
  claims.json
  connections.json
  schema.json
  resources.csv                  # generated, never canonical
experiments/
  E0_cell_prior_transfer/
    protocol.md
    data_manifest.json           # actual verified identifiers only
    split_manifest.json          # frozen before evaluation
src/                            # adapters/simulation/evaluation as needed
scripts/
  validate_registry.py
  export_registry.py
tests/                          # meaningful integrity/numerical tests
environments/                   # pinned environments actually used
```

Do not build a database server, universal ontology, orchestration platform or dashboard without a demonstrated need. Keep large data, credentials and personal neural data out of git. Use paths relative to a configured data root.

### 7.4 Machine-readable contracts

Implement versioned JSON Schema with resource-type-specific requirements. Null means unknown, not absent. Verification belongs to claims as well as resources; a well-documented dataset can still have a speculative proposed use.

**Resource:** `id`, `name`, `type`, `official_url`, `paper_urls`, `repository_url`, `version_or_snapshot`, `accessed_at`, `license`, `access_requirements`, `verification_depth`, `contribution`, `limitations`, `claim_ids`, `next_check`. Types: dataset, atlas, model, simulator, method, benchmark, standard, tutorial. Separate code, data and checkpoint licenses where necessary.

**Dataset extension:** accession; specimen/subject/session identifiers; species/regions; measured quantity/units; raw versus derived status; sampling/timebase; geometry/reference; stimulus/behavior files; repeated measures; tracking evidence; perturbations; preprocessing/QC/missingness; correspondence tables; file sizes and their source; smallest subset; published splits; source grouping; overlap risks.

**Model extension:** code revision; checkpoint URI/hash; checkpoint license; pretraining datasets/known IDs; input/output shapes and units; preprocessing; inference example; demonstrated transfer setting; required target calibration; official test exposure; overlap status; compute estimate and its basis. Unknown exposure remains unknown.

**Simulator extension:** equations/implementation reference; state/parameter names and units; inputs; biological scale; integration assumptions; randomness; observation model; prior provenance; measured cost if available; omissions.

**Claim:** `id`, `statement`, `status`, `source_url`, `source_section`, `source_version`, `checked_at`, `verification_action`, `limitations`. Status: `documented_fact`, `published_result`, `inference`, `proposal`, `speculation`, `unverified`. Published results retain task, split, supervision and calibration conditions.

**Connection:** `id`, `source_resource_ids`, `target_resource_ids`, `operation`, `support`, `same_entity`, `join_keys`, `species_scale_timebase`, `mapping_required`, `information_missing`, `evidence_claim_ids`, `validation_test`, `failure_criterion`. Support: `direct`, `plausible`, `speculative`. Same entity: true/false/null plus scope note. Use separate edges when a direct record linkage underlies only a speculative inference.

**Experiment:** hypothesis; estimand/target; allowed information; dataset/checkpoint versions; independent sampling unit; source/development/test groups; calibration budgets; preprocessing fit scope; baselines; primary/secondary metrics; uncertainty protocol; effect threshold; runtime cap; stopping criterion; outputs; immutable split hash.

**Verification depth:** discovered → primary documentation checked → manifest inspected → sample inspected → example executed. Record action, result, date and environment. These are completed actions, not automatic confidence scores. An unsuccessful download does not count as a sample inspection.

### 7.4.1 Executable schema starter

Use the following as `registry/schema.json`. Validate each element of the three registry arrays against the corresponding `$defs` entry using a Draft 2020-12 validator and a format checker. This is a core integrity schema; extend it with the type-specific fields above as the audit identifies actual metadata. Unknown fields must remain explicit nulls rather than fabricated values. Add semantic checks for unique IDs, resolved cross-references, and evidence for every `direct` edge; JSON Schema alone cannot establish scientific validity.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$defs": {
    "resource": {
      "type": "object",
      "required": [
        "id",
        "name",
        "type",
        "official_url",
        "verification_depth",
        "claim_ids"
      ],
      "properties": {
        "id": {
          "type": "string",
          "minLength": 1
        },
        "name": {
          "type": "string"
        },
        "type": {
          "enum": [
            "dataset",
            "atlas",
            "model",
            "simulator",
            "method",
            "benchmark",
            "standard",
            "tutorial"
          ]
        },
        "official_url": {
          "type": "string",
          "format": "uri"
        },
        "verification_depth": {
          "enum": [
            "discovered",
            "documentation",
            "manifest",
            "sample",
            "executed"
          ]
        },
        "claim_ids": {
          "type": "array",
          "items": {
            "type": "string"
          }
        }
      }
    },
    "claim": {
      "type": "object",
      "required": [
        "id",
        "statement",
        "status",
        "source_url",
        "checked_at",
        "verification_action"
      ],
      "properties": {
        "id": {
          "type": "string",
          "minLength": 1
        },
        "statement": {
          "type": "string"
        },
        "status": {
          "enum": [
            "documented_fact",
            "published_result",
            "inference",
            "proposal",
            "speculation",
            "unverified"
          ]
        },
        "source_url": {
          "type": [
            "string",
            "null"
          ],
          "format": "uri"
        },
        "checked_at": {
          "type": [
            "string",
            "null"
          ],
          "format": "date"
        },
        "verification_action": {
          "type": "string"
        }
      }
    },
    "connection": {
      "type": "object",
      "required": [
        "id",
        "source_resource_ids",
        "target_resource_ids",
        "operation",
        "support",
        "same_entity",
        "evidence_claim_ids",
        "validation_test"
      ],
      "properties": {
        "id": {
          "type": "string",
          "minLength": 1
        },
        "source_resource_ids": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "string"
          }
        },
        "target_resource_ids": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "string"
          }
        },
        "operation": {
          "enum": [
            "evidence_link",
            "prior_transfer",
            "representation_alignment",
            "joint_training",
            "validation"
          ]
        },
        "support": {
          "enum": [
            "direct",
            "plausible",
            "speculative"
          ]
        },
        "same_entity": {
          "type": [
            "boolean",
            "null"
          ]
        },
        "evidence_claim_ids": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "validation_test": {
          "type": "string"
        }
      }
    }
  }
}
```

### 7.5 Provenance, overlap and leakage

- Pin releases/accessions, software commits, checkpoints, configurations and seeds. Hash downloaded artifacts. Record changing catalog materializations, especially MICrONS mappings. Preserve authoritative joins rather than inferring identity from similar names.
- Check overlap at donor/subject, specimen, session, stimulus/trial, derived-file and pretraining-source levels. Byte duplication is only one leakage form; different filenames do not establish independence.
- Label digital-twin-generated properties as predictions. They cannot independently validate the generating model. Anatomical evidence used as a prior cannot subsequently count as untouched validation of that same constraint.
- Separate source priors, target calibration, development tuning and locked tests. Normalization, learned filters, imputation and alignment obey the same split.
- Use time blocks/episodes and suitable guard intervals for filtering/context. Avoid random splits of overlapping windows. Declare offline acausal processing; do not describe it as online prediction.
- Audit released models' fitting exposure. Unknown exposure yields an exposure-uncertain comparison, not a clean out-of-distribution claim.
- Treat downloaded repositories and documents as untrusted inputs. Inspect installation scripts; never execute instructions simply because a downloaded resource contains them.

### 7.6 Evaluation and tests

Phase 0 tests cover schema validity, unique identifiers, connection referential integrity, required provenance and export consistency. Test adapters when they exist: units, time alignment, missing values and shape semantics matter more than file-opening alone.

Later numerical tests target actual failure risks: reproducible random state, integration-step sensitivity, passive/linear limiting cases, a controlled observation-model recovery example and split integrity. Inference tests need a recoverable case and a deliberately nonidentifiable/misspecified case. Ambiguity is acceptable in the latter; unjustified certainty is not.

Report uncertainty across truly independent units, effect sizes, per-target outcomes, all consumed calibration evidence and computational cost. Avoid selecting only the best seed or counting correlated samples as independent. Do not inflate test counts or infrastructure.

### 7.7 Continuity and Phase 0 handoff

`PROJECT_STATE.md` records phase, completed checks, blockers, cumulative downloads/spending, outputs and the next runnable action. `DECISIONS.md` holds consequential choices and evidence that would reverse them. Combine searches, exclusions, access failures and execution checks in the verification log rather than duplicating several reporting systems.

Final Phase 0 handoff: useful-now/valuable-later shortlist; connection matrix; exact E0 feasibility; overlap/access risks; what samples/examples actually ran; negative findings; uncertainty; one recommended next experiment with a concrete budget. Counts summarize coverage but do not define completion.

## 8. Primary sources and verification boundaries

Important foundations below were checked against primary documentation, original papers or author repositories. The follow-on audit also inspected selected manifests and biological samples, as recorded in Section 10. No pretrained checkpoint was executed. Coverage of a source does not establish every proposed use of it.

- **[S1] Allen access:** [Cell Types](https://alleninstitute.github.io/AllenSDK/cell_types.html), [GLIF](https://alleninstitute.github.io/AllenSDK/glif_models.html), [biophysical models](https://alleninstitute.github.io/AllenSDK/biophysical_models.html), [AllenSDK repository](https://github.com/AllenInstitute/AllenSDK). The repository describes selective maintenance; legacy documentation has environment assumptions. Pin compatible dependencies rather than assuming all examples run unchanged.
- **[S2] GLIF precedent:** Teeter et al., *Generalized leaky integrate-and-fire models classify multiple neuron types*, Nature Communications (2018), [paper](https://www.nature.com/articles/s41467-017-02717-4), [analysis code](https://github.com/AllenInstitute/GLIF_Teeter_et_al_2018). Fresh-noise prediction already exists in this literature; refitting these cells alone is not novelty.
- **[S3] SBI:** Gonçalves et al., *Training deep neural density estimators to identify mechanistic models of neural dynamics* (2020), [paper](https://elifesciences.org/articles/56261), [author repository](https://github.com/mackelab/IdentifyMechanisticModels_2020); [sbi calibration documentation](https://sbi.readthedocs.io/en/latest/how_to_guide/16_sbc.html). Abstract and author code repository were accessible; full-paper access was limited. Verify implementation details before reproduction.
- **[S4] MICrONS:** [Cortical mm3 release](https://www.microns-explorer.org/cortical-mm3). Use versioned registration tables; distinguish recorded activity from model-derived properties and inspect subset/query access before large downloads.
- **[S5] Visual foundation model:** Wang et al., *Foundation model of neural activity predicts response to new stimulus types*, Nature (2025), [paper](https://www.nature.com/articles/s41586-025-08829-y), [official repository](https://github.com/cajal/fnn). Released MICrONS model and new-readout examples are documented. The [April 2026 correction](https://www.nature.com/articles/s41586-026-10457-z) was reviewed; it corrects implementation/Methods details and equations, with the authors stating conclusions are unchanged. Pinned code and corrected documentation must govern reproduction.
- **[S6] Allen Visual Behavior:** [project](https://brain-map.org/our-research/circuits-behavior/visual-behavior), [ophys access example](https://allensdk.readthedocs.io/en/latest/_static/examples/nb/visual_behavior_ophys_data_access.html). Repeated imaging and active/passive Neuropixels serve different purposes. Passive replay is not an isolated causal test of a synaptic mechanism.
- **[S7] IBL:** [2025 Brain-Wide Map release](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html). Inspect session availability and synchronization in release metadata.
- **[S8] Perturbations:** Randi et al., *Neural signal propagation atlas of Caenorhabditis elegans*, Nature (2023), [paper record](https://pubmed.ncbi.nlm.nih.gov/37914938/), [Worm Neuro Atlas author repository](https://github.com/francescorandi/wormneuroatlas). Experiment-level manifests/access remain to audit.
- **[S9] Drift:** [NoMAD paper](https://www.nature.com/articles/s41467-025-59652-y), [code](https://github.com/snel-repo/nomad), paper-listed [macaque release](https://doi.org/10.5061/dryad.cvdncjt7n) and [human release](https://doi.org/10.5061/dryad.q83bk3jtp). The macaque archive version 257783 manifest was inspected; the human release remains a separate audit item. No longitudinal raw recordings were downloaded. Retain initial decoder supervision in calibration accounting.
- **[S10] Observation/regional models:** [MNE forward tutorials](https://mne.tools/stable/auto_tutorials/forward/index.html), [The Virtual Brain](https://docs.thevirtualbrain.org/). Specific HCP participant/modality connections are proposals needing verification.
- **[S11] Grounding:** [Narratives](https://github.com/snastase/narratives), [Natural Scenes Dataset](https://naturalscenesdataset.org/). Audit access, licenses and derived subsets before downloading.
- **[S12] Identifiability:** Hyvärinen et al., *Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning*, [PMLR](https://proceedings.mlr.press/v89/hyvarinen19a.html). Assumptions require case-specific assessment.
- **[S13] EEG encoders:** [LaBraM](https://github.com/935963004/LaBraM), [CBraMod](https://github.com/wjq-learning/CBraMod), [REVE](https://brain-bzh.github.io/reve/). Project/code documentation was reviewed at a high level; execution and complete training overlap remain unverified.
- **[S14] Representations/benchmarks:** [CEBRA usage](https://cebra.ai/docs/usage.html), [Neural Latents Benchmark](https://neurallatents.github.io/datasets.html). A representation method, dynamical generator and benchmark are different resource types. Do not assume tracked longitudinal identities.

### 8.1 Original seed coverage retained for the audit

These remain discovery seeds; do not inflate their verification depth. De-duplicate references already listed above.

| Role | Seeds and purpose |
|---|---|
| Biological constraints | [Allen Cell Types](https://celltypes.brain-map.org/); [ABC Atlas](https://alleninstitute.github.io/abc_atlas_access/); [NeuroMorpho](https://www.neuromorpho.org/); [EBRAINS human atlas](https://ebrains.eu/data-tools-services/brain-atlases/human-brain); [Allen connectivity/SDK](https://alleninstitute.github.io/AllenSDK/); [HCP](https://www.humanconnectome.org/study/hcp-young-adult/documentation). Audit measured variables, same-specimen overlap and transfer assumptions. |
| Recordings/catalogs | [Allen Visual Coding](https://brain-map.org/our-research/circuits-behavior/behavioral-circuits-sensory-project); [DANDI](https://dandiarchive.org/); [OpenNeuro](https://openneuro.org/); [PhysioNet EEG v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/); [BNCI2014_001](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html). Resolve catalogs to accessions. EEG classification is a secondary engineering benchmark. |
| Simulators | [ModelDB](https://modeldb.science/); [Brian2](https://brian2.readthedocs.io/en/stable/); [NEST](https://nest-simulator.readthedocs.io/en/stable/); NEURON—locate current official docs from the original [legacy seed](https://neuron.yale.edu/neuron/static/docs/neuronpython/index.html). Select tools by experimental need. |
| Methods/evaluation | [LFADS paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6380887/); [sbi](https://sbi.readthedocs.io/en/latest/index.html); [MOABB](https://moabb.neurotechx.com/docs/index.html); [Brain-Score](https://www.brain-score.org/). Audit tasks, objectives, exposure and calibration. |
| Standards/foundations | [BIDS](https://bids.neuroimaging.io/); [NWB](https://nwb.org/); [MNE](https://mne.tools/stable/index.html); [Neuronal Dynamics](https://neuronaldynamics.epfl.ch/online/). Standards support reproducibility, not biological interchangeability. |

Substantive additions to the original seeds are the GLIF evaluation precedent, neural SBI reference implementation, released visual foundation model, worm perturbation/atlas route and exact longitudinal release leads. Expand further only to close concrete evidence gaps, particularly intracranial language/memory, learning/plasticity, neuromodulation and observation validation.

## 9. Remaining questions and provisional choices

Phase 0 can proceed without blocking on these:

1. **Hardware and future spending:** confirm actual available RAM, GPU/VRAM and disk. Default to laptop-compatible CPU work and no paid services; use the previously reported desktop only after confirming availability.
2. **First scientific priority:** assume reduced calibration through biological priors, with uncertainty under model mismatch equally important. If visual population prediction is preferred, elevate the foundation-model/MICrONS route without weakening evidence requirements.
3. **Species and scale:** assume mouse and cell-level work are acceptable initial methodological tests. Human-only requirements change access and measurement tradeoffs.
4. **Time and publication ambition:** assume several months of staged independent work. Publishable novelty requires deeper comparison, adequate independent biological sampling and replication beyond a small pilot.
5. **Eventual psychological target:** leave open until evidence supports a choice. Attention, task state, remembered content and semantic features require different operational definitions; do not invent a generic mind-decoding score.

The bounded audit now supplies a real development sample, a provisional cohort, model assets and close-predecessor comparisons. The next action is E0a observation-model validation and repeat-variability assessment, followed by an explicit cohort/compute decision for E0b. Architecture selection remains conditional on these results.


## 10. Completed audit and revised research position

### 10.1 Exact resources and practical findings

This audit moves selected resources from citations to concrete, checkable assets. Verification levels are not interchangeable: documentation, metadata, sample inspection and executed example each support different claims. No biological transfer result is reported.

| Resource and exact subset | What was checked | What it supplies and how it helps | Remaining constraint |
|---|---|---|---|
| [Allen specimen 469803127](https://api.brain-map.org/api/v2/well_known_file_download/491201641), file 491201641 | 97,107,384-byte NWB fetched, hashed and read. Seven Noise 1/2 sweeps inspected. | Known injected current and membrane voltage at 200 kHz; development test of synthetic predictions against actual measurements. | Mouse VISpm5, not the proposed VISp4 transfer population. All inspected outcomes are exposed development evidence. |
| Allen Scnn1a-Tg3 VISp4 cohort | 16 distinct donors; actual specimen, donor, file and noise-sweep IDs; individual HTTP size checks. | A restricted population for learning source priors and testing cross-donor prediction. | Raw waveforms not inspected. Total 1,020,626,196 bytes; provisional 8/4/4 source/development/pilot-test split. Four test donors give an exploratory result only. |
| Allen model 566302806 | Live API mapping and 1,185-byte GLIF configuration. | A specific historical model and conventions against which to check the reader/simulator interface. | Fitted target parameters are exposed evidence. Do not use as an uncalibrated target prior. |
| [FNN MICrONS model](https://github.com/cajal/fnn) | Remote ZIP directory, scans.csv and units.csv; 496,347 bytes transferred from a 222,243,698-byte archive. | Concrete population-prediction asset and readout correspondence: 13 scans; `(4,7)` has 7,493 readouts. | No weights executed, no full ZIP digest verified, no EM registration table queried. |
| [NoMAD-related macaque archive](https://doi.org/10.5061/dryad.cvdncjt7n), Dryad version 257783 | Current file manifest and original archive title checked. | Candidate longitudinal intracortical data for future drift experiments. | Chewie_CO_2016.7z is 587,693,180 bytes; Jango_ISO_2015.7z is 4,013,619,753 bytes. Neither acquired. Current archives are not interchangeable with old version-level individual files. |
| [Narratives ds002345 v1.1.4](https://doi.org/10.18112/openneuro.ds002345.v1.1.4), sub-001 task-pieman run-1 | Dataset descriptor, example BOLD JSON, event table and git-annex pointer inspected. | Story-grounded human fMRI; example TR 1.5 s, story onset 15 s/duration 422 s. | NIfTI not downloaded: the 142-byte GitHub response is a pointer advertising a 37,451,725-byte image. Word-level alignment and HRF modeling are still needed. The inspected moving-branch tree must be checked against release v1.1.4 before execution. |
| [ESB-BAL Fig6 cell01](https://github.com/camillegontier/data_analysis_ESBBAL), `Fig6/Data/epscs_deltas_cell01.txt` | 7,956-byte released table parsed as 156 rows × 2 finite columns. | Tiny biological example for synaptic-model inference and experimental-design study. | Derived event data, not raw voltage. Confirm the author's column transformations and train/test use before fitting. |
| CBraMod, LaBraM, REVE-base | Actual public checkpoint metadata, bytes, revisions and licensing distinctions. | Ready-made EEG representation candidates for a later, explicitly grounded decoding task. | Checkpoints not executed. Pretraining overlap and target-specific heads prevent treating them as universal zero-calibration mind decoders. |

#### Findings that change the plan

1. **A documented example ID was misleading.** Allen GLIF example model 566302806 maps in live metadata to specimen 469803127. The example filename 472423251 did not resolve to a live specimen in the inspected query. Follow identifiers returned by the authoritative model record.
2. **Repeated input does not guarantee repeated output.** Within each inspected noise family, converted input arrays are identical. QC 0 V upcrossing counts are 38/18/16/9 for Noise 1 and 23/16/14 for Noise 2. This calls for recording-quality and state checks. It does not establish plasticity or long-term drift.
3. **Measurement conventions matter.** Raw arrays specify A and V at 5 µs; the historical model uses relative voltage plus an offset, coefficient multipliers and a 50 µs step. The experiment epoch also contains baseline beyond the nominal noise interval. Misaligned units/time windows can dominate an apparent algorithmic gain.
4. **Known prior exposure changes the test set.** Specimen 464212183 appears in the GBI author's extraction code. Keep it out of final confirmation. None of the 16 proposed IDs occurs in that inspected list, but that is not a complete pretraining exclusion certificate.
5. **Pretrained EEG benchmarks need an overlap audit.** REVE's author pretraining list names PhysionetMI and BNCI2014_001. That establishes a dataset-level overlap risk; exact subject inclusion remains unresolved.
6. **The visual-model correction is now reviewed.** Use the corrected Methods and pinned code. The correction does not by itself invalidate the published results; the authors state those conclusions are unchanged.
7. **A small file on GitHub may be a pointer.** Narratives' BOLD symlink is not an inspected image. Validate transport, container and content separately.

#### Access, verification and download accounting

Public endpoints were used; no account creation, gated-access acceptance, spending or external publication occurred. Logs preserve unsuccessful queries, including a malformed Allen relation query later corrected. HTTP 200 is not enough: Allen can return `success: false` inside JSON.

`evidence/download_budget.json` separates recorded payload bytes, known aborted reads and dependency wheels. It is a lower bound on network traffic, not packet-level metering; a conservative planning allowance is included. Full articles and omitted source files remain represented by URL/hash entries in `evidence/source_manifest.json`, not republished copies.

For research claims, cite the primary resource and the exact evidence record. If a mutable upstream response changes, preserve the old snapshot, record the difference and reassess the claim instead of silently refreshing it.

The inspected ESB-BAL `Fig6/main1.jl` negates column 1, normalizes it by its maximum and reads column 2 as timing, but names a different file (`100Hz_long_cell1.txt`) from the inspected event table. That file relationship remains unresolved; no synaptic reproduction is claimed.

### 10.2 Model assets and exposure

Status as checked 8 October 2026. Sizes are artifact sizes, not RAM/VRAM requirements. No pretrained network was loaded or executed. Metadata verification establishes available assets, not that a checkpoint runs in this environment.

| Asset | Pinned metadata and size | Input/output and required adaptation | Access, licensing and overlap finding |
|---|---|---|---|
| Allen GLIF 566302806 | Configuration 1,185 bytes; associated specimen **469803127**, donor 418778114. | Known current → simulated voltage/spikes; already fitted to a particular cell. | JSON fetched and inspected. Historical fit exposure disqualifies it as an uncalibrated target baseline. Allen data terms apply separately from software terms. |
| [FNN MICrONS](https://github.com/cajal/fnn) | Code `8f34c6753bd818c8fcd1daa91499a057252bea7e`; ZIP **222,243,698 bytes**. Remote archive metadata inspected using 496,347 transferred bytes. | Video + eye/behavior covariates → neural response; combine shared core with scan-specific parameters. | Archive has 13 scan entries. Scan `(4,7)` maps 7,493 readouts to units. Code MIT; checkpoint-specific licensing not independently established. Full ZIP hash and inference remain unverified. |
| [CBraMod](https://huggingface.co/weighting666/CBraMod) | Revision `500543c7e30bda1b22bfd51a49301b238dee21fd`; `pretrained_weights.pth` **19,775,842 bytes**; LFS digest in registry. | EEG patches; documented example shape `[batch, channels, 4, 200]`. Attach/train an appropriate task head. | API reports public/ungated. Repository MIT; checkpoint card Apache-2.0. TUH-based pretraining requires task/subset overlap checks; no clean target exclusion was established. |
| [LaBraM](https://github.com/935963004/LaBraM) | `checkpoints/labram-base.pth` **96,612,769 bytes**; git tree/blob in registry. Tokenizer checkpoint separately listed. | Model-specific 200 Hz EEG preprocessing/patching; downstream head/fine-tuning required. | Repository MIT. Weight existence checked through repository tree; no weight execution. A capped raw request stopped after 5 MB and did not acquire a usable checkpoint. |
| [REVE-base](https://huggingface.co/brain-bzh/reve-base) | Revision `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`; `model.safetensors` **276,773,456 bytes**; LFS SHA256 in registry. | 200 Hz EEG plus electrode coordinates → features; downstream task grounding still required. | Current API reports ungated; the custom Responsible Use License still applies. Pretraining list includes `PhysionetMI` and `BNCI2014_001`; individual inclusion/exclusion is unresolved. |

#### Crucial correspondence and preprocessing details

FNN's inspected loader combines `params_core.pt` with `params_{session}_{scan_idx}.pt`. `readout_id` and `unit_id` are only unique within a scan; join using `(session, scan_idx, unit_id)` and the appropriate registration table/version. Do not join on unit number alone. The alternate orientation-trained archive has additional task exposure; treat it as a different checkpoint.

The [April 2026 correction](https://www.nature.com/articles/s41586-026-10457-z) was read. It clarifies a four-head ensemble, 16-dimensional CvT perspective representation, two modulation inputs (velocity and pupil radius), variant-specific LSTM dimensions/nonlinearities, and some equations. The authors state results/conclusions are unchanged. Follow corrected documentation and pinned code rather than rebuilding from the original prose.

Allen's live model-to-specimen mapping supersedes the example filename `472423251` in the GLIF documentation. The live API returned no specimen for that example ID. Its published configuration uses a relative voltage frame (`El=0`, `El_reference` stored separately), a 50 µs integration step and fitted coefficient multipliers; the inspected recording is sampled at 5 µs. Treat units, voltage origin, filtering and spike-cut duration explicitly before comparing outputs. This package does not claim an AllenSDK reproduction.

#### Overlap decision table

| Proposed comparison | Status | Allowed interpretation |
|---|---|---|
| REVE → PhysioNet MI or BCI-IV-2a | Dataset-level overlap risk confirmed from author's pretraining listing; exact subject exposure unresolved. | Exposure-aware downstream performance; **not** a clean unseen-dataset transfer result. |
| CBraMod/LaBraM → TUH-derived tasks | Corpus relationship requires exact checkpoint/split audit. | Unknown overlap until documented; do not assume clean because labels were unavailable in pretraining. |
| FNN → its MICrONS training scans | Target-fitted readouts are part of the released model. | Test genuinely held-out stimuli under documented exposure, not zero-person calibration. |
| FNN-derived properties → FNN validation | Circular evidence if generated by the evaluated model. | Hypothesis generation or internal consistency only. |
| Released GLIF target fit → our target prior | Target-specific evidence leakage. | Historical reference only, quarantined from the transfer arm. |

Review model-specific licenses and remote-code loading before execution. No agreement-gated access or account creation was performed. Website availability alone does not settle permitted uses or checkpoint provenance.

### 10.3 Closest predecessors and defensible contribution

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

#### Candidate contribution, now narrowed

**Under donor-disjoint, low-calibration input–output prediction, when do source-derived biological priors help, when do they induce negative transfer, and can a calibrated predictive check detect that failure before a decoder becomes unreliable?**

The potentially useful result is the combination of a clean benchmark, meaningful existing baselines, calibration curves, source–target mismatch controls and an evidence-based fallback rule. Do not claim the combination is new until the closest methods have been compared at the experiment level. A rigorous negative result can be useful.

A factorial experiment should vary prior informativeness, source–target population match, allowed target evidence and simulator family. Hold the observation model, final stimuli and compute accounting fixed. A “better prior” that wins only because it used extra target recordings is not a gain in transfer.

#### Concrete exposure finding

The author repository [neuralgbi](https://github.com/mackelab/neuralgbi) includes `gbi/hh/support_files/extract_AllenDB_python2.py`, listing specimen 464212183/sweep 33 among extraction examples. This proves code-level exposure, not every checkpoint's training history. It is sufficient to keep that specimen out of our final confirmatory cohort. The 16 proposed Scnn1a VISp4 candidates contain none of the specimen IDs in that inspected list; other published exposure remains unresolved.

The same repository's HH instructions show substantially larger simulation counts than the initial brief's laptop pilot. Therefore the pilot is an engineering feasibility exercise; it is not presented as a matched-budget reproduction of the published result.

#### What would strengthen or defeat originality

Strengthen: a previously untested, clearly specified transfer/mismatch regime; reproducible gains over both hierarchical and mismatch-aware baselines; dependable warning of negative transfer; independent biological replication.

Defeat: a predecessor already evaluates the same regime with the same safeguards; gains vanish against hierarchical GLMs; apparent improvement comes from exposed target fits or wider uninformative intervals. Redirect toward reproduction, benchmark quality or a more focused failure analysis rather than renaming existing techniques.

### 10.4 Concrete resource correspondence

“Directly supported” means a specific evidence relationship is documented or inspected. It does not mean the resulting model has been validated. Prior transfer, representation alignment and joint training require distinct tests.

| Connection / operation | Identity, scale and correspondence | Required bridge | Missing information | Status and decisive test |
|---|---|---|---|---|
| Allen raw current/voltage ↔ GLIF configuration: **evidence link** | Same mouse cell 469803127 via model/specimen/file IDs. Recording 200 kHz; model dt 20 kHz equivalent. | SI units, voltage offset, integration/spike-cut convention, explicit stimulus interval. | True conductances; independent fit exposure. | **Directly supported identity**. Reproduce development prediction, then use only exposure-compatible withheld inputs. |
| Source Allen cells → target prior: **prior transfer** | Different cells/donors in mouse VISp4/Scnn1a group; no cell-level identity join. | Hierarchical distribution with source-only fitting and uncertainty; target evidence budget. | Individual channel composition, hidden state, representativeness beyond the subgroup. | **Plausible**. Donor-disjoint calibration curves against weak prior and hierarchical GLM; mismatch arm must expose negative transfer. |
| FNN readout → recorded MICrONS unit: **evidence link** | Same scan-specific units; `(session, scan_idx, readout_id)` maps to `unit_id` through the inspected CSV. Video and calcium-response timebases. | Model input normalization and frame/timestamp contract; composite keys. | Full training exposure and raw fluorescence processing checked only through documentation. | **Directly supported CSV join**, execution pending. Reject ambiguous mappings and reproduce a release example before a transfer claim. |
| Recorded MICrONS unit → EM neuron: **evidence link** | Same specimen where versioned structural/functional registration exists; cellular calcium vs static nanometer-scale EM. | Versioned matching table, coordinate transforms, registration quality/coverage. | Unmatched cells, synaptic efficacy, unobserved inputs, dynamic state. | **Plausible implementation; documented pairing**. Query a pinned mapping and test unique matches before any joint analysis. |
| MICrONS structure → population prediction: **prior transfer / joint training** | Matched subset only; connectivity snapshot constrains a dynamical candidate. | Explicit connectivity prior and calcium observation model, structure ablations, same-data controls. | EM contact count is not a synaptic weight or a complete dynamical model. | **Plausible research hypothesis**. Withheld-stimulus improvement over equal-capacity structure-free model and shuffled-structure control. |
| Neuralgbi / hierarchical GLM → E0: **method comparison** | Related Allen measurements; algorithms can share input protocols, not automatically clean specimen exposure. | Reproduce/reimplement matched evidence and compute budgets; isolate historical target fits. | Complete checkpoint history and cross-paper overlap. | **Plausible**. Synthetic correctness, explicit exposure ledger and donor-disjoint scoring. |
| ESB-BAL experiment → synaptic simulator: **evidence link / inference** | Released named-cell event table from the paper; EPSC events and interstimulus timing. | Author's sign/unit transformation and likelihood conventions. | Full raw trace and unmeasured synaptic mechanisms. | **Directly supported release association**. Reproduce preprocessing, then hold out an input sequence; no claim of newly performed intervention. |
| Narratives story → human BOLD: **behavioral/semantic grounding** | Same acquisition's event timings; human voxel BOLD at TR 1.5 s in the inspected metadata example. | Audio/transcript timing, language features, HRF/lag model, within-training normalization. | Fast neural dynamics, exact psychological meaning and subject-specific understanding. | **Direct event timing; plausible semantic encoding**. Hold out subjects/stories; compare acoustic and timing controls before attributing semantic information. |
| Narratives ↔ mouse FNN: **representation alignment** | Different species, subjects, modalities and sensory tasks; no shared neuron or stimulus key established. | A newly justified common task/representation and observation model. | Identity, task equivalence and cross-species semantic correspondence. | **Speculative**. Do not implement a direct data join. First specify an independently testable common variable. |
| EEG pretrained encoder → a new person's EEG: **representation transfer** | Human scalp channels; montage/timebase must be reconciled, subjects generally different. | Model-specific resampling, referencing, electrodes, patching and calibrated task head. | Cellular causes and clean unseen-subject evidence where pretraining is opaque. | **Plausible**, with explicit exposure status. Leave-person/session/dataset-out evaluation where actual training histories support that label. |
| Longitudinal macaque recordings → drift adapter: **representation alignment** | Same animal over sessions, but unit identities may not persist. Millisecond spikes vs session/day changes. | Session-aware observation map; chronological split; initial decoder supervision counted. | Cause of change, stable biological neuron correspondence, human generalization. | **Plausible, raw audit pending**. Causal online adaptation using past data, compared with frozen and recalibrated baselines. |

#### Scope of the loop

```mermaid
flowchart TD
  P["Source evidence and priors"] --> G["Candidate dynamics"]
  G --> O["Measurement model"]
  O --> Y["Predicted observations"]
  R["Calibration recordings"] --> I["Inverse inference"]
  I --> G
  Y --> V["Independent prediction test"]
  T["Withheld input and response"] --> V
  V --> D["Retain, revise or reject"]
  D --> G
```

The validation response does not feed inverse inference during evaluation. Revision after looking at it makes that set development evidence and requires new confirmation. Missing biological measurements are hypotheses in the synthetic model, not observations created by AI.

## 11. Execution protocol: E0 v2

## Research target

Estimate the change in new-waveform predictive error at a fixed amount of target evidence when a source-only hierarchical prior replaces a weak prior. Examine negative transfer under source mismatch. Prediction, not unique biological mechanism recovery, is the primary claim.

### Data and development exposure

The adapter-development specimen is **469803127**, donor **418778114**, mouse **VISpm5**. File ID **491201641**, SHA256 `c366e6450723018e09e457f70d85bae10f7751140c91ad29b1d801d9b40e2eb8`, NWB-1.0.5, 200 kHz, current in A and voltage in V. Noise 1 sweeps: **55, 57, 59, 61**; Noise 2: **56, 58, 60**. All seven have now been inspected and are development evidence. None can support a new confirmatory claim.

Within each noise family, the inspected input arrays are byte-identical after conversion. A simple 0 V crossing count yields 38/18/16/9 events across Noise 1 repeats and 23/16/14 for Noise 2. These are QC observations, not a validated spike detector or proof of biological drift. The variability forbids assuming exchangeable stationary repeats without checking acquisition quality, baseline state and response stability.

For the pilot transfer cohort, `cohort_candidates.json` contains **16 Scnn1a-Tg3, VISp4 cells from 16 donors**, with actual sweep IDs. `split_manifest.json` assigns 8 source, 4 development and 4 pilot test donors by a fixed hash of donor ID. This restricts the biological claim to that population; it does not establish all-cell transfer. Four target donors give only an exploratory result.

The cohort's raw waveforms are untouched. Its file metadata and sizes are in `evidence/cohort_file_sizes.json` (total 1,020,626,196 bytes). Splits remain provisional until protocol/QC eligibility and the download envelope are resolved. Exclusion rules must be declared without predictive performance; lock the resulting IDs and hash before fitting. Do not fill an excluded slot by looking for a cell that produces a larger effect.

Specimen **464212183** is an exposure-aware reference only: it occurs in the neuralgbi author extraction script. Quarantine historical target model configurations and all existing target-fitted parameters.

### Two steps, two distinct claims

**E0a: engineering replication.** Run a basic LIF/GLIF against development-only stimuli with explicit observation conventions. Validate the adapter, units, stimulus alignment, reset/spike-cut behavior and numerical convergence. The included synthetic smoke example checks forward/inverse wiring only; it is not a successful organic decoder.

**E0b: scientific transfer pilot.** After locking eligibility/splits, fit source hyperparameters and compare target-calibration curves. Do not reuse development-cell predictions as the final result.

### Proposed equations and parameterization

For a compact adaptive candidate:

\[
\tau_m\dot V=E_L-V+R(I-a),\qquad \tau_a\dot a=-a.
\]

When V crosses threshold, record a spike, reset V and increment a by A. Specify refractory behavior and any process noise separately. This is a deliberately simplified candidate; it is not an undocumented reimplementation of all five Allen GLIF classes.

Initial broad *engineering* search support, to be narrowed only using source/development evidence:

| Parameter | Provisional support | Handling |
|---|---|---|
| Membrane time constant | 3–80 ms | Log scale |
| Resistance | 20–1,000 MΩ | Log scale; capacitance derived as tau/R |
| Resting voltage | −90 to −45 mV | Source/development constraints |
| Threshold above rest | 5–45 mV | Enforce positive gap |
| Reset relative to rest | −10 to +10 mV | Require reset below threshold |
| Adaptation time constant | 10–500 ms | Log scale; absent in basic model |
| Adaptation increment | 0–300 pA | Nonnegative outward adaptation current |
| Noise parameter | Specify units and stochastic process before fitting | Do not transplant a voltage-noise range into a diffusion coefficient |

These ranges are proposals, not validated biological population distributions. Published target configurations cannot determine them. Begin with fewer varying parameters if sensitivity analysis shows an uninformative direction.

The initial weak prior and source-derived prior must share admissible support. Learn source hyperparameters with shrinkage/uncertainty; do not mistake dispersion of noisy point fits for the true population distribution or double-count target evidence. Add a deliberately mismatched source-prior condition and a widened-prior fallback.

### Observation and preprocessing contract

Read full sweeps in SI units, retain the original timebase, and use documented epoch indices to separate the test pulse and experimental interval. In the inspected file, the experiment epoch begins at sample 150,000 but includes more than the nominal 19-second noise protocol. Score the declared stimulus interval, not the entire baseline-padded sweep. Keep time origins explicit.

If downsampling, apply a declared anti-alias filter and validate its effect on development spike timing. Detect spikes at original resolution before binning; validate the detector against documented features or another trusted extractor. The included 0 V count is QC only. Use matched masking around observed and model spike/reset intervals for subthreshold metrics, and report how much data is masked.

A model's integration step is not automatically the acquisition sampling rate. Preserve the physical meaning of spike-cut/refractory durations when changing resolution. Compare half-step and base-step solutions before attributing an error to biology.

Default prediction consumes known test current, not test voltage/spikes. If a method uses a prestimulus target voltage to initialize state, count that as additional target evidence and report a separate initialized condition. The zero-calibration arm gets no target-voltage initialization.

### Baselines and allowed evidence

Required: population-prior predictor; local basic and adaptive mechanistic fits; regularized current/history GLM with autonomous prediction; hierarchical GLM; weak-prior inference matched to the source-prior method. Add a reduced GBI/ACE comparison once computationally feasible. If its task, simulator or simulation budget differs, label that limitation instead of presenting it as a reproduction.

Target budgets: zero, one and two Noise 1 sweeps initially, selected chronologically without observing held-out performance. Additional repeats are optional development sensitivity work, not extra evidence silently given to one arm. Noise 2 outcomes remain withheld for each evaluation target. Fit preprocessing only within the allowed evidence.

### Outcomes and decision rules

Primary proposed metric: predictive spike-count CRPS in 20 ms bins within the fixed stimulus interval, averaged within each cell and then across independent target cells. Report firing-rate and constant-rate controls. Preserve this choice unless a development-only pilot establishes a clear problem; record any change before final evaluation.

Secondary: timing distance at a fixed tolerance, masked subthreshold RMSE, predictive coverage/sharpness, error versus calibration seconds/trials, compute, and failure rates. Use repeat-aware or state-aware prediction if stationarity is unsupported. A broad interval does not compensate for poor proper scores.

Evaluate ambiguity and calibration under synthetic known truth, plus an intentionally omitted mechanism. On organic data, parameters are unknown: evaluate predictions and prior sensitivity, not “true parameter recovery.”

Freeze a practical improvement threshold after development. A suggested starting value is 5% relative CRPS improvement, subject to observed score scale and repeat variability. Report paired per-cell effects and donor-level uncertainty. An exploratory four-target result does not establish generalization; expand replication only if its effect and failure analysis justify the cost.

Stop/redirection: input/response alignment fails; prior gains require leaked target fits; hierarchical/simple baselines match the proposed method; confidence does not warn of serious mismatch; or response instability defeats the fixed-state model. Each yields a specific engineering fix or negative scientific finding, rather than an automatic larger network.

## 12. What Devin receives and does next

The companion ZIP contains the complete brief, a plain-language README, machine-readable registry/schema, exact cohort and split manifests, selected evidence snapshots, download/provenance records, a strict NWB-1 reader, a minimal LIF simulator, empirical CRPS, a synthetic inverse/forward example and integrity tests. It also contains PROJECT_STATE and DECISIONS for continuity. Full third-party webpages, raw recordings and pretrained weights are excluded; source/hash records and bounded acquisition helpers preserve reproducibility.

**Completed execution:** seven tests passed with the original sample available: analytic passive dynamics; spiking/refractory/step-size behavior; CRPS; registry/split integrity; deliberate donor-leakage rejection; rejection of unsupported direct connections; actual NWB identity/timebase contract. A fresh extracted package runs six tests and skips the NWB test until the recording is acquired. The synthetic two-parameter fit predicts a fresh known-family input essentially exactly, as expected; it does not establish biological validity or uncertainty calibration.

**Budget:** approximately 119.83 MB of explicitly recorded payloads, dependency wheels and known aborted reads; use a conservative 150 MB planning allowance because this was not packet-level metering. Spending was $0. The 500 MB phase cap remains in effect. The proposed cohort alone would add 1,020,626,196 bytes. A next-phase envelope could allow roughly 1.1 GB of raw data and 3–5 GB free working storage, subject to approval and measured runtime. No full-cohort download was performed.

**Next runnable action:** use the README's offline commands and existing evidence to continue E0a. Verify stimulus windows and spike extraction on development-only data, check stationarity/recording quality, profile a simple fit, and document whether the model can represent the observed repeat variability. Before E0b, freeze raw-QC eligibility, group splits, target-evidence budgets, metrics and comparison methods. If the larger budget is not approved, continue the bounded synthetic/mismatch and observation-model work; do not silently change the scientific question.

**What remains materially undecided:** actual available CPU/GPU/RAM and preferred runtime; whether E0's single-cell validation is accepted as the first test before population work; affordable cohort/compute envelope; complete historical/pretraining overlap; suitable independent perturbation or longitudinal data; and the later psychological construct with a defensible external measurement. None blocks the delivered audit or offline starter.
