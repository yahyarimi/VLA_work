"""Recheck archived prompt sensitivity from existing seven-component actions."""

from math import dist, isclose, isfinite
from statistics import mean

SEEDS = (20260924, 20260925, 20260926)
SEMANTIC = ("target_entity_swap", "spatial_relation_reversal", "action_intention_reversal",
            "gripper_intention_change", "expected_state_change")
SURFACE = ("surface_q_advance", "surface_u_advance_gripper_open", "surface_g_prepared_grasp",
           "surface_g_ready_gripping", "surface_g_grasp_ready")
PARAPHRASE = "subtask_paraphrase_control"
FACTUAL = "factual_reasoning"
REPEAT = "factual_reasoning_repeat"
CONDITIONS = SEMANTIC + SURFACE + (PARAPHRASE,)


def _check(actual, expected, name):
    if not isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Archive mismatch for {name}: {actual} versus {expected}")


def _index(rows, *fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError(f"Repeated record: {key}")
        indexed[key] = row
    return indexed


def _actions(rows, seed, state, digest):
    """Day 11 surface records inherit noise metadata from their enclosing report."""
    actions = {}
    for row in rows:
        if row["state_id"] != state or row["noise_seed"] != seed or row["noise_sha256"] != digest:
            raise ValueError("Mismatched state or sampling conditions")
        name = row["condition_id"]
        if name in actions:
            raise ValueError(f"Duplicate condition: {name}")
        action = row["action"]
        if len(action) != 7 or not all(type(x) in (float, int) and isfinite(x) for x in action):
            raise ValueError(f"Expected seven finite action values for {name}")
        actions[name] = action
    expected = {FACTUAL, REPEAT, *CONDITIONS}
    if seed == SEEDS[0]:
        expected.add("instruction_only")
    if actions.keys() != expected or actions[FACTUAL] != actions[REPEAT]:
        raise ValueError("Condition inventory or factual repeat mismatch")
    return actions


def _groups(read, hashes):
    # The first seed is split across two runs. Surface repeat flags are
    # available, but those repeat vectors were not saved separately.
    first = read("day11/multistate_reasoning_sensitivity.json")
    surface = read("day11/multistate_matched_surface_controls.json")
    initial = read("day11/reasoning_conditioned_smolvla_inference.json")
    by_state = _index(surface["state_results"], "state_id")
    if len(first["records"]) != 45 or len(by_state) != 5:
        raise ValueError("Unexpected Day 11 record count")
    seed = SEEDS[0]
    digest = hashes[str(seed)]
    if surface["aggregate"]["noise_seed"] != seed or surface["aggregate"]["noise_sha256"] != digest:
        raise ValueError("Day 11 surface noise differs from the reference")
    for state in range(5):
        rows = [r for r in first["records"] if r["state_id"] == state]
        controls = by_state[state,]
        if not (controls["cross_run_factual_exact"] and controls["within_run_factual_repeat_exact"]):
            raise ValueError("Day 11 surface factual repeats were not reported exact")
        if len(controls["surface_controls"]) != 5 or len(rows) != 9:
            raise ValueError("Unexpected Day 11 condition count")
        if state == 0:
            original = _index(initial["records"], "condition_id")
            if len(original) != 9 or any(
                original[r["condition_id"],]["action"] != r["action"] for r in rows
            ):
                raise ValueError("Single-state actions disagree with Day 11 replication")
        rows.extend(dict(r, state_id=state, noise_seed=seed, noise_sha256=digest)
                    for r in controls["surface_controls"])
        yield seed, state, _actions(rows, seed, state, digest)

    fingerprints = {}
    for seed in SEEDS[1:]:
        for state in range(5):
            group = read(f"day12/multiseed_seed{seed}_state{state:02d}.json")
            digest = hashes[str(seed)]
            if (group["state_id"], group["noise_seed"], group["noise_sha256"]) != (state, seed, digest):
                raise ValueError("Inconsistent Day 12 group metadata")
            observed = group["observation_fingerprints"]
            if observed != fingerprints.setdefault(state, observed):
                raise ValueError("Day 12 observation fingerprints differ across seeds")
            yield seed, state, _actions(group["records"], seed, state, digest)


def _contrasts(actions, archived, seed, state):
    """Compare each prompt to its factual reference before averaging."""
    base = actions[FACTUAL]
    full, translation = {}, {}
    for name in CONDITIONS:
        action = actions[name]
        full[name] = dist(action, base)
        translation[name] = dist(action[:3], base[:3])
        row = archived[seed, state, name]
        _check(full[name], row["action_l2"], name)
        _check(translation[name], row["translation_l2"], name)
        if [x - y for x, y in zip(action, base)] != row["action_difference"]:
            raise ValueError(f"Signed difference mismatch for {name}")

    semantic = mean(full[k] for k in SEMANTIC)
    surface = mean(full[k] for k in SURFACE)
    expected = translation["expected_state_change"]
    return {
        "semantic_mean": semantic,
        "matched_surface_mean": surface,
        "original_paraphrase_mean": full[PARAPHRASE],
        "semantic_minus_surface": semantic - surface,
        "semantic_minus_three_controls": expected - mean(translation[k] for k in SURFACE[2:]),
        "semantic_minus_two_controls": expected - mean(
            translation[k] for k in ("surface_g_prepared_grasp", "surface_g_grasp_ready")
        ),
    }


def verify_interventions(read):
    """Reproduce the historical descriptive analysis without calling a policy."""
    report = read("day12/03_multiseed_verified_aggregate.json")
    controls = read("day12/06_field_control_sensitivity.json")
    archived = _index(report["comparison_rows"], "seed", "state_id", "condition_id")
    pairs = _index(controls["paired_rows"], "seed", "state_id")
    if len(archived) != 165 or len(pairs) != 15 or len(set(report["noise_hashes"].values())) != 3:
        raise ValueError("Expected 165 comparisons, 15 pairs and three noise fingerprints")
    values = []
    per_seed = {}
    for seed, state, actions in _groups(read, report["noise_hashes"]):
        row = _contrasts(actions, archived, seed, state)
        for key in ("semantic_minus_three_controls", "semantic_minus_two_controls"):
            _check(row[key], pairs[seed, state][key], key)
        values.append(row)
        per_seed.setdefault(str(seed), []).append(row["semantic_minus_surface"])

    averages = {key: mean(r[key] for r in values) for key in values[0]}
    margins = {key: mean(v) for key, v in per_seed.items()}
    for seed, margin in margins.items():
        _check(margin, report["per_seed"][seed]["semantic_minus_surface"], seed)
    for key, expected in report["overall"].items():
        _check(averages[key], expected, key)
    for n in ("three", "two"):
        _check(averages[f"semantic_minus_{n}_controls"], controls[f"{n}_control_comparison"]["mean"], n)
    return {
        "comparison_rows": len(archived),
        "state_seed_groups": len(values),
        "semantic_minus_surface_by_seed": margins,
        "first_action_l2": {k: averages[k] for k in report["overall"]},
        "expected_state_translation_l2": {
            "minus_three_controls": averages["semantic_minus_three_controls"],
            "minus_two_controls": averages["semantic_minus_two_controls"],
            "excluded": controls["excluded_control"],
        },
    }
