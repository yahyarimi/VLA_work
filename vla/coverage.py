"""Reconcile historical annotation coverage without evaluating model predictions."""

from collections import Counter

from .splits import validate_split

SPLIT = "day21/03_episode_level_split_manifest.json"
INITIAL = "day42/09_reviewed_supervision_export.json"
EXPANDED = "day45/02_sparse_supervision_export.json"
REVIEW = "day46/06_approved_partial_validation_annotations.json"
FROZEN = "day46/07_frozen_partial_validation_labels.json"
ORDER = ["q", "e", "rho_subject", "rho_relation", "rho_reference", "u_arm", "u_gripper", "g"]


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _labels(row):
    """Resolve the eight positions in the original five-field representation."""
    t = row["reasoning_targets"]
    rho, u = t["rho"], t["u"]
    values = [t["q"], t["e"], rho["subject"], rho["relation"], rho["reference"],
              u["arm_intention"], u["gripper_intention"], t["g"]]
    masks = row["approved_component_masks"]
    _require(set(masks) == set(ORDER), "Missing or extra mask component")
    effective = row["effective_training_masks"]
    _require(set(effective) == set(ORDER) and all(x is False for x in effective.values()),
             "Expected inactive training masks in historical exports")
    for name, value in zip(ORDER, values):
        _require(isinstance(value, str) and value.strip() and
                 masks[name] is (value != "uncertain"), "Invalid label or explicit mask")
    return values


def _annotations(doc, episodes, split):
    """Join by file-qualified episode and timestep. Task numbering varies by export."""
    rows, frames = {}, set()
    classes = {name: Counter() for name in ORDER}
    for row in doc["records"]:
        key = row["candidate_id" if split == "train" else "review_id"]
        p = row["provenance"]
        gid, t = p["global_episode_id"], p["timestep"]
        _require(gid in episodes and episodes[gid]["split"] == split == p["split"] and
                 episodes[gid]["episode_id"] == p["episode_id"], "Wrong episode partition")
        _require(type(t) is int and 0 <= t < episodes[gid]["timestep_count"], "Invalid frame")
        _require(key not in rows and (gid, t) not in frames, "Duplicate label ID or frame")
        rows[key] = row
        frames.add((gid, t))
        for name, label in zip(ORDER, _labels(row)):
            if row["approved_component_masks"][name]:
                classes[name][label] += 1

    demos = {gid for gid, _ in frames}
    approved = sum(sum(counter.values()) for counter in classes.values())
    summary = {
        "observations": len(rows),
        "demonstrations": len(demos),
        "tasks": len({episodes[gid]["task_file"] for gid in demos}),
        "approved_components": approved,
        "masked_components": len(rows) * len(ORDER) - approved,
    }
    episode_key = "training_episode_count" if split == "train" else "validation_demonstration_count"
    _require(len(rows) == doc["approved_partial_annotation_count"] and
             len(demos) == doc[episode_key] and approved == doc["approved_component_count"] and
             summary["masked_components"] == doc["masked_component_count"],
             "Annotation summary disagrees with records")
    return summary, rows, classes


def _check_freeze(doc, reviewed, training, summary):
    payload = doc["frozen_label_payload"]
    _require(payload["component_order"] == ORDER, "Unexpected frozen component order")
    for name in ORDER:
        _require(dict(training[name]) == doc["class_coverage"][name]["training_class_counts"],
                 "Training class counts differ from frozen reference")
    remaining = reviewed.copy()
    complete = supported = supported_targets = 0
    for row in payload["records"]:
        source = remaining.pop(row["review_id"], None)
        _require(source is not None, "Unknown or repeated frozen review ID")
        _require(row["reasoning_targets"] == source["reasoning_targets"] and
                 all(row[k] == source["provenance"][k] for k in
                     ("global_episode_id", "task_label", "split")), "Frozen review mismatch")
        mask = [source["approved_component_masks"][k] for k in ORDER]
        support = [use and label in training[k]
                   for k, label, use in zip(ORDER, _labels(source), mask)]
        for key, expected in (("approved_component_mask", mask),
                              ("training_supported_component_mask", support),
                              ("effective_training_mask", [False] * len(ORDER))):
            _require(row[key] == expected and all(type(x) is bool for x in row[key]),
                     "Frozen mask mismatch")
        complete += all(mask[2:5])
        supported += all(support[2:5])
        supported_targets += sum(support)

    _require(not remaining, "Missing frozen reviews")
    summary.update(complete_relational_triples=complete,
                   training_supported_relational_triples=supported,
                   training_supported_approved_targets=supported_targets)
    _require(summary["observations"] == doc["approved_validation_observations"] and
             summary["demonstrations"] == doc["validation_demonstrations"] and
             all(doc[k] == summary[k] for k in summary.keys() - {
                 "observations", "demonstrations", "tasks"}), "Frozen coverage mismatch")


def check_coverage(read) -> dict:
    """Read five archived JSON documents and return aggregate counts only."""
    assignments = read(SPLIT)["assignments"]
    try:
        partition = validate_split({"task_id": r["task_file"], "episode_id": r["episode_id"],
                                    "split": r["split"]} for r in assignments)
    except ValueError:
        raise ValueError("Invalid Day 21 episode manifest") from None
    episodes = {r["global_episode_id"]: r for r in assignments}
    _require(len(episodes) == len(assignments) and
             all(gid == r["task_file"] + "::" + r["episode_id"] for gid, r in episodes.items()),
             "Inconsistent global episode IDs")
    day42, initial, _ = _annotations(read(INITIAL), episodes, "train")
    day45, expanded, training = _annotations(read(EXPANDED), episodes, "train")
    _require(all(expanded.get(k) == row for k, row in initial.items()),
             "Original training rows changed during expansion")
    day46, reviewed, _ = _annotations(read(REVIEW), episodes, "validation")
    _check_freeze(read(FROZEN), reviewed, training, day46)
    return {"partition": partition, "day42_train": day42, "day45_train": day45,
            "day46_validation": day46}
