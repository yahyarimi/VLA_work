"""Audit an existing LIBERO-Spatial episode manifest without changing membership."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

TASK_COUNT = 10
PER_TASK = {"train": 40, "validation": 5, "test": 5}


def validate_split(rows: Iterable[dict]) -> dict:
    """Check the 40/5/5 partition and uniqueness of (task_id, episode_id).

    If supplied, compare all episode content digests. This checks distinctness
    of the submitted hashes only. Confirming historical membership and content
    requires the original manifest and independently hashing the source data.
    """
    counts = defaultdict(Counter)
    seen_episodes = set()
    seen_hashes = set()

    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {number} must be an object")
        for field in ("task_id", "episode_id", "split"):
            value = row.get(field)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"Row {number} requires a nonblank trimmed string for {field}")

        split = row["split"]
        if split not in PER_TASK:
            raise ValueError(f"Row {number} has unknown split {split!r}")
        key = (row["task_id"], row["episode_id"])
        if key in seen_episodes:
            raise ValueError(f"Row {number} repeats episode {key!r}")
        seen_episodes.add(key)
        counts[row["task_id"]][split] += 1

        if "content_sha256" in row:
            digest = row["content_sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(f"Row {number} requires 64 hex digits for content_sha256")
            if digest.lower() in seen_hashes:
                raise ValueError(f"Row {number} repeats a content_sha256 digest")
            seen_hashes.add(digest.lower())

    if seen_hashes and len(seen_hashes) != len(seen_episodes):
        raise ValueError("Provide content_sha256 for every episode or omit it from all rows")
    if len(counts) != TASK_COUNT:
        raise ValueError(f"Expected {TASK_COUNT} tasks, found {len(counts)}")
    for task_id, task_counts in counts.items():
        if task_counts != PER_TASK:
            raise ValueError(f"Task {task_id!r} expected {PER_TASK}, found {dict(task_counts)}")

    return {
        "tasks": len(counts),
        "episodes": len(seen_episodes),
        "counts": {s: sum(c[s] for c in counts.values()) for s in PER_TASK},
        "content_hashes_checked": bool(seen_hashes),
    }
