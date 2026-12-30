"""Audit normalized manifests and optionally score aligned partial-validation predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .metrics import COMPONENTS, score_relations
from .reasoning import Relation
from .splits import validate_split


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def _read(path: Path, hashes: dict, role: str) -> list[dict]:
    data = path.read_bytes()
    hashes[role] = hashlib.sha256(data).hexdigest()
    rows = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if not isinstance(row, dict):
                raise ValueError("Expected one JSON object per line")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        rows.append(row)
    return rows


def _required(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Expected a nonblank, trimmed string for {field}")
    return value


def _index(rows, *, predictions=False):
    """Pair by observation identity, never file order."""
    indexed = {}
    for number, row in enumerate(rows, 1):
        key = tuple(_required(row, field) for field in ("task_id", "episode_id", "frame_id"))
        if key in indexed:
            raise ValueError(f"Repeated observation {key!r}")
        if predictions:
            if "approval_ref" in row:
                raise ValueError("Predictions must be separate from approved labels")
        else:
            _required(row, "approval_ref")
        allowed = {"task_id", "episode_id", "frame_id", "spatial", "approval_ref"}
        if row.keys() - allowed:
            raise ValueError(f"Unexpected fields on row {number}. Apply masks before export")
        spatial = row.get("spatial")
        if not isinstance(spatial, dict) or set(spatial) != set(COMPONENTS):
            raise ValueError(f"Row {number} needs all three spatial keys, using null for masks")
        indexed[key] = Relation(**spatial)
    return indexed


def audit(split: Path, labels: Path | None = None, predictions: Path | None = None,
          train_labels: Path | None = None) -> dict:
    """Check file structure and declared membership. Label validity needs human review."""
    if predictions and not labels:
        raise ValueError("Predictions require validation labels")
    if train_labels and not predictions:
        raise ValueError("Training support diagnostics require predictions")

    hashes = {}
    episodes = _read(split, hashes, "split")
    report = {
        "scope": "Structural checks only. Frozen membership and label approvals are unverified.",
        "input_sha256": hashes,
        "partition": validate_split(episodes),
    }
    if not labels:
        return report

    membership = {(row["task_id"], row["episode_id"]): row["split"] for row in episodes}
    gold = _index(_read(labels, hashes, "labels"))
    if any(membership.get(key[:2]) != "validation" for key in gold):
        raise ValueError("Every labeled observation must belong to a validation episode")
    tasks = {key[0] for key in gold}
    demos = {key[:2] for key in gold}
    if (len(gold), len(demos), len(tasks)) != (80, 10, 2):
        raise ValueError("Expected 80 distinct observations from 10 demonstrations in 2 tasks")
    unmasked = {
        name: sum(getattr(row, name) is not None for row in gold.values())
        for name in COMPONENTS
    }
    report["partial_validation"] = {
        "observations": len(gold),
        "demonstrations": len(demos),
        "tasks": len(tasks),
        "unmasked": unmasked,
        "relational_mba_computable": all(unmasked.values()),
    }
    if not predictions:
        return report

    predicted = _index(_read(predictions, hashes, "predictions"), predictions=True)
    if predicted.keys() != gold.keys():
        missing = len(gold.keys() - predicted.keys())
        extra = len(predicted.keys() - gold.keys())
        raise ValueError(f"Prediction IDs differ: {missing} missing, {extra} extra")

    train_classes = None
    if train_labels:
        training = _index(_read(train_labels, hashes, "train_labels"))
        if not training or any(membership.get(key[:2]) != "train" for key in training):
            raise ValueError("Training labels must be nonempty and belong to training episodes")
        report["training_observations_supplied"] = len(training)
        train_classes = {
            name: {getattr(row, name) for row in training.values()} - {None}
            for name in COMPONENTS
        }

    report["scores"] = score_relations(
        ((gold[key], predicted[key]) for key in gold), train_classes=train_classes
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path, help="Frozen episode manifest (JSONL)")
    parser.add_argument("--labels", type=Path, help="Approved partial-validation labels (JSONL)")
    parser.add_argument("--predictions", type=Path, help="Predictions keyed by observation (JSONL)")
    parser.add_argument("--train-labels", type=Path, help="Optional training labels for class support")
    args = parser.parse_args()
    try:
        report = audit(args.split, args.labels, args.predictions, args.train_labels)
        output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if "VLA_RUN_DIR" in os.environ:
            path = Path(os.environ["VLA_RUN_DIR"]) / "audit.json"
            with path.open("x", encoding="utf-8") as file:
                file.write(output + "\n")
        print(output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
