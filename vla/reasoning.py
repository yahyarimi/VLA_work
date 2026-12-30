"""Categorical reasoning at decision time. None means unavailable or masked."""

from dataclasses import dataclass, replace


def _check_labels(*values: str | None) -> None:
    for value in values:
        if value is not None and (
            not isinstance(value, str) or not value or value.strip() != value
        ):
            raise ValueError("Each label must be a nonblank, trimmed string or None")


@dataclass(frozen=True)
class Relation:
    """ρ describes the subject relative to the reference in an agreed frame."""

    subject: str | None
    relation: str | None
    reference: str | None

    def __post_init__(self):
        _check_labels(self.subject, self.relation, self.reference)


@dataclass(frozen=True)
class Intention:
    """u contains both arm and gripper intention."""

    arm: str | None
    gripper: str | None

    def __post_init__(self):
        _check_labels(self.arm, self.gripper)


@dataclass(frozen=True)
class ReasoningState:
    """(q, e, ρ, u, g), with an expected outcome, never an observed future state."""

    subtask: str | None
    target: str | None
    spatial: Relation
    intent: Intention
    expected_state: str | None

    def __post_init__(self):
        _check_labels(self.subtask, self.target, self.expected_state)
        if not isinstance(self.spatial, Relation) or not isinstance(self.intent, Intention):
            raise TypeError("Use Relation and Intention with None for masked components")

    def intervene(self, component: str, value: str) -> "ReasoningState":
        """Replace one known label. Scene-level feasibility needs independent review."""
        if not isinstance(value, str):
            raise ValueError("An intervention requires a replacement label")
        group, _, field = component.rpartition(".")
        if component in ("subtask", "target", "expected_state"):
            owner = self
        elif component in ("spatial.subject", "spatial.relation", "spatial.reference"):
            owner = self.spatial
        elif component in ("intent.arm", "intent.gripper"):
            owner = self.intent
        else:
            raise ValueError(f"Unknown reasoning component: {component}")

        previous = getattr(owner, field)
        if previous is None or previous == value:
            raise ValueError("Change a known label to a different label")
        changed = replace(owner, **{field: value})
        return replace(self, **{group: changed}) if group else changed
