"""Relational metrics for the partial-validation protocol."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from statistics import mean

from .reasoning import Relation

COMPONENTS = ("subject", "relation", "reference")


def _summarize(counts: dict[str, Counter[str]], trained: set[str] | None) -> dict:
    """Each observed gold class contributes one recall, regardless of frequency."""
    support = {label: row.total() for label, row in counts.items()}
    recall = {label: counts[label][label] / n for label, n in support.items()}
    return {
        "n": sum(support.values()),
        "balanced_accuracy": mean(recall.values()) if recall else None,
        "single_class": len(support) == 1,
        "support": support,
        "recall": recall,
        "confusion": {label: dict(row) for label, row in counts.items()},
        "train_supported": (
            None if trained is None else {label: label in trained for label in support}
        ),
    }


def score_relations(
    rows: Iterable[tuple[Relation, Relation]],
    *,
    train_classes: dict[str, set[str]] | None = None,
) -> dict:
    """Score aligned (approved gold, prediction) pairs on a 0–1 scale.

    A None gold component is masked. Only complete gold triples enter joint
    exact match. Missing predictions cannot remove a scored label. Confusion
    counts use gold rows and predicted columns, omitting zero entries.
    Training support is diagnostic only. Undefined scores are None.
    """
    if train_classes is not None:
        if set(train_classes) != set(COMPONENTS):
            raise ValueError(f"train_classes must cover exactly {COMPONENTS}")
        for labels in train_classes.values():
            if not isinstance(labels, (set, frozenset)) or any(
                not isinstance(x, str) or not x or x.strip() != x for x in labels
            ):
                raise ValueError("Training classes must be sets of nonblank trimmed labels")

    counts = {key: defaultdict(Counter) for key in COMPONENTS}
    n_rows = joint_n = joint_correct = 0
    for n_rows, (gold, prediction) in enumerate(rows, start=1):
        complete = True
        for key in COMPONENTS:
            label = getattr(gold, key)
            if label is None:
                complete = False
                continue
            predicted = getattr(prediction, key)
            if predicted is None:
                raise ValueError(f"Row {n_rows} is missing a prediction for {key}")
            counts[key][label][predicted] += 1
        if complete:
            joint_n += 1
            joint_correct += gold == prediction

    components = {
        key: _summarize(counts[key], None if train_classes is None else train_classes[key])
        for key in COMPONENTS
    }
    scores = [component["balanced_accuracy"] for component in components.values()]
    return {
        "n_rows": n_rows,
        "relational_mba": mean(scores) if None not in scores else None,
        "joint_exact_match": joint_correct / joint_n if joint_n else None,
        "joint_n": joint_n,
        "components": components,
    }
