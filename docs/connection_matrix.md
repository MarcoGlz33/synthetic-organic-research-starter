# Connection matrix: what can actually be joined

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

## Scope of the loop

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
