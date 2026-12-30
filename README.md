# VLA_work

MSc research workspace. Start with the [research plan and handover](docs/research-plan.md) to see what has been agreed and what to do next.

## First exercise

From the repository root, use Python 3.10+ and Git. This exercise uses only the Python standard library.

```sh
python3 scripts/run.py python3 -m unittest discover -s tests -v
```

The first `python3` starts the recorder. Everything after `scripts/run.py` is the command it runs from the repository root. The tests check that separate runs keep separate records and that a failed command stays visible as a failure.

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
| `scripts/run.py` | Launch a command and record its provenance and outcome |
| `tests/` | Automated checks |

Add model code, dataset adapters and experiment configurations with the first baseline once the research plan is confirmed.
