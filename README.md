# VLA_work

**Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation**

We are investigating whether changing a reasoning component leads to an appropriate change in a robot's action. The current milestone traces the original SmolVLA evidence and checks archived action distances and annotation coverage. This checkout has not run a new model experiment.

- Start with the [archive evidence and reproduction steps](docs/archive-evidence.md) for the real records and claim limits.
- Read the [study design and handover](docs/research-plan.md) for the SmolVLA and LIBERO-Spatial plan.
- Follow the [first exercise](docs/offline-audit.md) to edit one label, check a metric by hand and understand the data audit.

## Run the checks

From the repository root, use Python 3.10+ and Git. This exercise uses only the Python standard library.

```sh
python3 scripts/run.py python3 -m unittest discover -s tests -v
```

The first `python3` starts the recorder. Everything after `scripts/run.py` is the command it runs from the repository root. The tests use synthetic records to check reasoning edits, split counts, masked scoring, prediction alignment and error handling.

Open `run.json` in the printed directory. Compare `command`, `commit`, `dirty` and `exit_code` with what you ran. A zero exit code means the command succeeded. It says nothing about model performance.

## Working with runs

- The recorder creates a fresh folder under `runs/` and passes its absolute path to the command in `VLA_RUN_DIR`. Future experiment code can write its configuration, metrics and logs there. Terminal output stays on screen.
- A true `dirty` flag means there were local changes when the run started. Commit relevant code and repeat before using results in the thesis. Git ignores local data and artifacts, so record their versions separately.
- The Python version describes the recorder. Record the actual training environment, dependencies and hardware with the experiment. The recorder alone cannot reproduce a run.
- Keep secrets out of command arguments because the recorder saves them verbatim. Keep datasets under `data/` and weights under `checkpoints/`. These directories and `runs/` stay local. Back up important artifacts separately and commit only reviewed summaries and reproducible configurations.

## Project map

| Path | Purpose |
| --- | --- |
| `docs/research-plan.md` | Research decisions, evidence requirements and next step |
| `vla/reasoning.py` | Five-field reasoning state and single-component edits |
| `vla/splits.py` | Episode identity, optional digests and per-task partition checks |
| `vla/metrics.py` | Relational balanced accuracy and joint exact match |
| `vla/archive.py` | Read the pinned source revision and verify evidence digests |
| `vla/coverage.py` | Reconcile training and frozen validation records |
| `vla/interventions.py` | Recompute archived prompt sensitivity from action vectors |
| `vla/audit.py` | Validate JSONL inputs and record aligned scores |
| `scripts/run.py` | Launch a command and record its provenance and outcome |
| `tests/` | Automated checks |
