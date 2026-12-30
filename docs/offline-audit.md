# First exercise — from a reasoning label to a score

Use the repository root, Git and Python 3.10 or newer. All examples here are synthetic. No model or simulator is needed.

## 1. Make one controlled edit

Run this in a terminal.

```sh
python3 - <<'PY'
from vla.reasoning import Intention, ReasoningState, Relation

before = ReasoningState(
    subtask="approach",
    target="cup",
    spatial=Relation("cup", "left_of", "plate"),
    intent=Intention(arm="reach", gripper="open"),
    expected_state=None,
)
after = before.intervene("spatial.relation", "right_of")
print(before)
print(after)
assert before.spatial.relation == "left_of"
assert after.spatial.relation == "right_of"
assert before.intent == after.intent
PY
```

Read the first relation as “the cup is left of the plate.” We changed the stated relationship while preserving the subject and reference. The scene has not moved. An independent reviewer must decide whether this edit represents a meaningful alternative, a contradiction or an unsuitable trial. The code checks only which label changed.

Use `intent.gripper` for a gripper-only edit. A masked field such as `expected_state=None` cannot be edited. Editing `target` does not automatically rewrite `spatial.subject`. Check the resulting state for semantic conflicts before running a policy.

## 2. Check the arithmetic by hand

In [the four-row metric test](../tests/test_metrics.py), three cups are recognized correctly and one bowl is mistaken for a mug. Raw subject accuracy is 3/4. Balanced accuracy gives the two true classes equal weight, producing (1 + 0)/2 = 1/2.

| Component | Recall of each observed true class | Balanced accuracy |
| --- | --- | --- |
| Subject | cup 3/3, bowl 0/1 | 1/2 |
| Relation | left 2/3, right 1/1 | 5/6 |
| Reference | plate 1/2, tray 2/2 | 3/4 |

The mean of these three values is **25/36**. Only the first row gets the whole triple right, so joint exact match is **1/4**. Verify it with the following command.

```sh
python3 -m unittest discover -s tests -p test_metrics.py -v
```

### Scoring conventions to confirm against the original protocol

- Only independently approved gold components receive a string. A JSON `null` masks that component. Missing keys are errors. Never encode an unavailable label as the literal string `"unknown"`.
- For each component, average recall over classes present in unmasked gold. Count a prediction of an unseen label as an error. Report single-class cases explicitly. An empty component has undefined balanced accuracy and makes relational MBA undefined.
- Joint exact match uses complete gold triples only. An empty denominator gives JSON `null`. Missing predictions on a scored component invalidate the comparison.
- Optional training support describes the submitted training annotations. A false flag means absent from that export. Check completeness before claiming a class was unseen during training. The flag never filters validation classes. Confusion matrices have gold rows and predicted columns, with zero counts omitted. Scores range from zero to one.
- These are pooled descriptive scores. The code does not estimate uncertainty or treat frames as independent trials.

## 3. Understand the optional interchange format

For the actual thesis archive use [the read-only trace](archive-evidence.md). The historical labels have no approval for new prediction scoring. The command examples below describe synthetic exercises or a future separately authorized protocol.

The following JSONL format is a proposed local interchange format. Keep original files, masks and review evidence unchanged. Map stable IDs to canonical strings consistently, including case and leading zeros. Do not infer labels or membership. Use one UTF-8 JSON object per line and keep files under the ignored `data/` directory.

**Episode manifest** — one row per demonstration. Optional `content_sha256` must be present on every row if used. Derive it from a consistently defined episode representation, never from an ID.

```json
{"task_id":"toy-task","episode_id":"demo-4","split":"validation"}
```

**Validation labels** — one row per observation. Each `approval_ref` must identify external review evidence for every non-null component in that row. Apply masks during export. Only the fields shown are accepted for observations. The optional training labels file follows the same schema for training episodes.

```json
{"task_id":"toy-task","episode_id":"demo-4","frame_id":"17","approval_ref":"example-only","spatial":{"subject":"cup","relation":"left_of","reference":null}}
```

**Predictions** — separately exported for the exact same observation IDs, without approval metadata. Each file should come from one predictor configuration and run. Keep the model revision, seed, preprocessing and configuration with the prediction file.

```json
{"task_id":"toy-task","episode_id":"demo-4","frame_id":"17","spatial":{"subject":"cup","relation":"right_of","reference":"plate"}}
```

The examples illustrate format only. A single row cannot pass the frozen protocol checks. After mapping the actual files, run each applicable stage.

```sh
python3 scripts/run.py python3 -m vla.audit data/split.jsonl
python3 scripts/run.py python3 -m vla.audit data/split.jsonl --labels data/validation.jsonl
python3 scripts/run.py python3 -m vla.audit data/split.jsonl --labels data/validation.jsonl --predictions data/predictions.jsonl
```

Add `--train-labels data/train.jsonl` to the last command for training-class support. The recorder saves `run.json` and, on success, `audit.json` together under `runs/`. Compare the input file digests across runs. The command checks the following conditions.

- Ten tasks, each with 40 `train`, five `validation` and five `test` rows. The pair of task and episode IDs must be unique. Optional episode digests must be distinct.
- Exactly 80 unique task, episode and frame triples drawn from ten validation episodes in two tasks. No per-episode frame count is assumed.
- Unique predictions matched by the full triple, regardless of file order. No extra or missing rows. Training support can only use training episodes.

**Limits.** Passing these checks cannot authenticate an approval reference, recover historical membership, establish that files match the original freeze, verify the images or detect all forms of leakage. Compare the source manifests and annotations independently. The software does not decide which labels are scientifically supported. An audit can succeed even with no usable labels. Check `relational_mba_computable` and the unmasked counts before interpreting any score.
