# Research plan and handover

**Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation**

The researcher's *MSc Thesis Research Context* defines the objectives. [Archive evidence and reproduction steps](archive-evidence.md) reconcile this plan with the later recovery notes and primary records in `yahyarimi/causal-vla-thesis` at `e17c01c`. SmolVLA is the experimental policy. The older archive README still names OpenVLA.

## Where to resume

1. Review the [claim and evidence index](archive-evidence.md) with the supervisor. The T052 archive trace is recorded here. The source tracker has not been edited. Keep the improvement hypothesis open until a scope decision is documented.
2. Preserve the Day 46 frozen labels and the subsequent provisional review separately. Resolve reviewer provenance, first-pass blinding, semantic validity, class support and coverage before accepting independent labels. An eligible independent custodian must handle the restricted historical image check.
3. The original split and annotation records are available. The archive omits the full raw demonstrations and model weights. Preserve the original memberships. Do not run new validation predictions, access reserved observations or begin training on the basis of this archive check. Any future experiment needs the applicable data, protocol and approvals.

## Research questions and evidence

| Question | Proposed comparison or check | What it can establish |
| --- | --- | --- |
| RQ1. Which reasoning components are necessary at decision time? | Review grounding and coverage, compare modalities and later ablate individual components | Which labels are supportable and useful under the tested conditions |
| RQ2. How do semantic changes compare with meaning-preserving controls? | Matched semantic edits, legitimate paraphrases and unchanged repeats | Action sensitivity under controlled inputs. Direction and appropriateness need separate evaluation |
| RQ3. Can reasoning condition a frozen SmolVLA through its native objective? | Compare unmodified and zero-output adapter predictions, verify gradients and parameter updates | Integration and preservation of baseline behavior under tested conditions |
| RQ4. Does learning improve consistency and manipulation? | Compare pretrained, zero-adapter and learned-adapter policies on matched held-out trials | Independent geometric consistency and closed-loop success, with uncertainty and failures |

## Design fixed by the brief

**Reasoning at time t.** Predict (q, e, ρ, u, g) from the current two RGB views, instruction and eight-dimensional robot state. The five fields are subtask, target, spatial relationship, intended action and expected outcome. Gripper intention belongs inside the action field. Use neither future frames, expert actions nor privileged simulator state to construct deployment inputs. Mask unsupported supervision. An expected outcome is a prediction, never a label copied from a later frame.

**Data.** LIBERO-Spatial has ten tasks, with 40 training, five validation and five test demonstrations per task in the specified partition. Episode separation, historical membership and content uniqueness each require their own evidence. The partial validation set covers 80 observations from ten demonstrations across two tasks. Its scope cannot support claims about all ten tasks.

**Reasoning predictor.** R0 uses the instruction alone. R1 adds robot state, R2 adds both cameras instead of state, and R3 uses all three modalities. R4 evaluates R3 with shuffled observations. Freeze the shuffle rule, seed and matching unit before comparison. Report variable-component macro balanced accuracy for the wider protocol, with component accuracies, recalls, confusion matrices and masked exact match. The smaller partial-validation protocol uses relational macro balanced accuracy. The local scorer covers the primary relational calculation and complete-triple exact match. The frozen protocol also calls for supported-only diagnostics, per-demonstration reports and unsupported-class recall before a future authorized evaluation.

**Action policy.** Use LeRobot and pretrained SmolVLA. Compare the original policy, a zero-output conditioning adapter and a learned adapter. The adapter should supply categorical reasoning through the state-conditioning pathway. Prompt edits diagnose language sensitivity. They cannot establish the effect of a dedicated reasoning adapter. OpenVLA is an architectural reference. Direct evaluation of OpenVLA-7B is optional.

**Interventions.** Change one component per comparison. Hold observations, state, unrelated inputs, checkpoint, preprocessing, sampling noise, chunk index and postprocessing fixed. Log the changed field and independent justification for the expected response. Reject incoherent edits from semantic comparisons. Separately measure seven-dimensional first-action Euclidean distance, translation change, individual components and lexical-control contrasts. Define action units, ordering and coordinate frames before geometric interpretation. A large distance can arise from a movement in the wrong direction.

**Training remains pending.** The workstation has about 4 GB of GPU memory. Plan for CPU inference, cached features where valid and small bounded adapter runs. Verify zero-adapter parity under matched noise, freeze the backbone and inspect the trainable parameters. Before any training, establish data readiness, specify native flow-matching and any auxiliary terms, weights, optimizer scope, budget, seeds and evaluation rules, and obtain authorization. The checks in this repository do not train models.

**Reporting.** Separate label prediction, sensitivity, task-relative semantic appropriateness and closed-loop manipulation. Prespecify success, grasp and placement rules, failure handling, trials and independent units. Report by episode, task and seed. Frames from one demonstration are correlated. Retain individual outcomes, uncertainty, failed attempts, configuration, revisions and analysis commands. No composite faithfulness score is approved. A reduced methodological thesis scope would require supervisor approval.

## Session log

| Milestone | Evidence | Open item |
| --- | --- | --- |
| Repository foundation | Command recorder and regression tests | Record model-specific runtime details with future runs |
| First implementation | Five-field state, single-component edits, split checks and partial-validation scorer tested on synthetic fixtures | Reconcile source manifests, approval evidence and masks before scoring study data |
| Archive reconciliation and T052 | [Pinned source trace](archive.json), 500 assignments, 80 frozen validation rows and 165 archived comparisons | Supervisor scope decision and independent evidence requirements remain open |
