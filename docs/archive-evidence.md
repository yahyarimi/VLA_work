# Thesis evidence index and RQ2 archive trace (T052)

Source: [yahyarimi/causal-vla-thesis, revision e17c01c](https://github.com/yahyarimi/causal-vla-thesis/tree/e17c01cdd275531b9d2161afd8f8a28f7285a43c). The [trace report](archive.json) lists every input, its introduction commit and its SHA-256 at that revision. Changed files also have their original digest and last change. These checks use existing records. No experiment was rerun.

## Reproduce the checks

From the root of VLA_work with a full sibling clone of causal-vla-thesis, run

```sh
python3 -m unittest discover -s tests
python3 scripts/run.py python3 -m vla.archive ../causal-vla-thesis
```

The second command reads committed Git objects directly, leaving both source files and uncommitted edits untouched. Compare the generated `archive.json` beside `run.json` with the report linked above. For a byte comparison on the same Python runtime, run

```sh
python3 -m vla.archive ../causal-vla-thesis | diff -u docs/archive.json -
```

## RQ1 — Which labels have support?

The Day 21 manifest has ten tasks, each with 40 training, five validation and five test episodes. The 500 task-file and episode pairs are distinct. Matching by global episode ID matters because `task06` corresponds to file index 3. These checks cannot establish visual content uniqueness.

| Annotation record | Observations | Demonstrations | Approved positions / total | What was checked |
| --- | ---: | ---: | ---: | --- |
| Day 42 training export | 48 | 6 | 181 / 384 | Original rows retained in Day 45 |
| Day 45 expanded training export | 84 | 12 | 382 / 672 | Per-class support for Day 46 |
| Day 46 frozen validation | 80 | 10 | 320 / 640 | Review provenance, split, masks and class coverage |

Each row has eight component positions within five reasoning fields. Day 46 contains researcher-approved, AI-assisted labels for entity and the three relation components. All 80 relation triples are complete. **61** have all three classes present in the training annotations. The other 19 use the unsupported predicate `separated`. Its class ID 0 is valid. The archive uses explicit masks and ignore index −100. No training mask was active in these exports.

**Keep the later review separate.** Day 53 reports 31 complete provisional triples, two with training support, and no independently accepted labels. We cross-checked two aggregate records. The private adjudication inputs were unavailable for a fresh row-level reconstruction. The counts do not measure accuracy. Neither set is cleared for new prediction scoring. See `outputs/day53/06_validation_acceptance_decision.json`.

## RQ2 — How sensitive were the archived actions?

The pretrained SmolVLA policy received an instruction and reasoning compiled into one text prompt. For each state and noise seed, compare each candidate first action with the factual first action using the Euclidean norm over all seven postprocessed components. Five semantic edits, five wording candidates and one original paraphrase give 11 comparisons per group. Five states from **one task** reused at three seeds yield 15 groups and 165 comparisons. They are repeated measurements, not independent episodes.

The verifier recomputes signed differences and both full and translation-only distances. It checks every comparison against the archived aggregate, and compares reported means with absolute tolerance 1e-9. The semantic set edits entity, relation, arm, gripper and expected state. The five wording candidates cover subtask, intention and three expected-state phrasings. These groups differ in field composition. Token matching here means the wording candidates have the factual prompt's length. Three semantic edits add one token.

| Noise seed | Mean seven-component distance for semantic edits minus mean for wording candidates |
| --- | ---: |
| 20260924 | −0.009554 |
| 20260925 | +0.017444 |
| 20260926 | +0.004667 |
| Combined | **+0.004186** |

The pooled means are 0.045996 for semantic edits, 0.041810 for wording candidates and 0.120183 for the original unmatched paraphrase. The original paraphrase is reported separately. The contrast changes sign across seeds. A seven-component distance mixes translation, rotation and gripper values and has no direct interpretation in metres.

**Why control choice matters.** For the expected-state edit alone, take the distance over the first three action components and subtract the average distance for the three expected-state phrasings. The mean contrast is −0.012643. Excluding “ready gripping” gives +0.005333. That phrase may imply gripping has already begun. This is the archived sensitivity analysis and both results matter. The registry approved zero meaning-preserving controls. Even the semantic edit can conflict with the rest of the instruction. No movement was executed in this comparison. The evidence supports prompt sensitivity only.

### Primary trace

Script names below are relative to `experiments/dayNN/`. The corresponding records are under `outputs/dayNN/`. Full paths, hashes and full commit IDs are in [archive.json](archive.json).

| Source commit | Producer | Evidence |
| --- | --- | --- |
| c4b99ac | Day 11 `03_reasoning_conditioned_smolvla_inference.py` | Nine state-0 actions agree with the subsequent run |
| 5ba9103 | Day 11 `04_multistate_reasoning_sensitivity.py` | `multistate_reasoning_sensitivity.json`, five states at seed 20260924 |
| bff3ff5 | Day 11 `06_multistate_matched_surface_controls.py` | `multistate_matched_surface_controls.json`, 25 wording actions |
| ae2f2e0 | Day 12 `02_multiseed_reasoning_inference.py` and `03_verify_and_aggregate_multiseed.py` | Ten `multiseed_seed*_state*.json` files and `03_multiseed_verified_aggregate.json` |
| f096cd5 | Day 12 `04_field_component_diagnostics.py` and `05_field_control_sensitivity.py` | `04_field_component_diagnostics.json` and `06_field_control_sensitivity.json` |
| 32dbf02 | Day 13 `01_build_protocol_v2_registry.py` | Classifies the controls and records semantic limitations |
| 0500841 | Day 15 `07_results_source_manifest.json` | Verifies the three Day 12 summary digests |

The Day 12 field scripts later changed CSV line endings in 9247a4f. The Day 11 surface run retains repeat flags but lacks separate factual repeat vectors. The original seed has a recorded noise fingerprint without a matching standalone noise array in this checkout. Day 12 has noise files for both additional seeds. We hash the files and check the reported sampling metadata. We did not reopen camera observations, regenerate noise or rerun the policy. Historical provenance and byte consistency do not independently establish the meaning of an edit.

## RQ3 — What did the adapter tests demonstrate?

- The Day 14 archive compares an unmodified policy, a zero-output adapter and the restored policy at one observation and noise seed. The saved normalized and postprocessed first actions equal the separately archived baseline. This is a single-case check.
- Day 23 used diagnostic reasoning IDs and reported unchanged backbone fingerprints. Day 40 used an offline reference label in a native-loss backward pass. Only the final projection weight and bias have recorded nonzero gradients. Backbone and adapter fingerprints remain unchanged with zero optimizer steps in that check. These records establish a gradient path under the tested conditions. They cannot establish learned behavior or deployment-time grounding.

## RQ4 — What is still missing?

The learned-policy improvement hypothesis remains open. The source records three unresolved prerequisites: independent historical image-content verification, acceptance of independent validation labels and separate training authorization. The independent custodian procedure stays outside this developer workflow. No held-out observations, model predictions, labeling decisions or optimization steps were needed here.

The historical environment is documented in `outputs/day39/02_environment_compatibility_audit.json`. The CPU bridge is in `experiments/day10/04_smolvla_seeded_cpu_server.py` and the live bridge is in `experiments/day41/02_live_observation_bridge.py`. The checkpoint manifest identifies `HuggingFaceVLA/smolvla_libero` at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`. Full HDF5 demonstrations and model weights are excluded from Git. This archive audit requires neither.

## Decision for supervisor review

Do we retain the learned-improvement objective with time and resources for independent review, authorized training and matched held-out comparisons, or approve a narrower methodological study of prompt sensitivity, adapter feasibility and label limitations? The second route would require revising the claim and potentially the title. Neither decision is assumed. A scope decision alone does not authorize a model run.
