"""Read the published thesis evidence from one Git snapshot, without running it."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .coverage import FROZEN, SPLIT, check_coverage
from .interventions import verify_interventions

REVISION = "e17c01cdd275531b9d2161afd8f8a28f7285a43c"
# Include producers even when their output is also checked by an independent calculation.
PRODUCERS = (
    "day11/03_reasoning_conditioned_smolvla_inference",
    "day11/04_multistate_reasoning_sensitivity",
    "day11/06_multistate_matched_surface_controls",
    "day12/02_multiseed_reasoning_inference",
    "day12/03_verify_and_aggregate_multiseed",
    "day12/04_field_component_diagnostics",
    "day12/05_field_control_sensitivity",
    "day13/01_build_protocol_v2_registry",
    "day14/01_real_checkpoint_baseline",
    "day14/03_zero_adapter_real_integration",
    "day23/06_native_loss_full_weight_integrity",
    "day40/05_real_semantic_native_gradient",
    "day46/07_freeze_partial_validation_labels",
)


class Snapshot:
    """Use committed blobs only. A local change must never silently enter a report."""

    def __init__(self, root):
        self.root = root
        self.files = {}

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.root, *args])

    def blob(self, path):
        data = self.git("cat-file", "blob", f"{REVISION}:{path}")
        if path not in self.files:
            added = self.git("log", "-1", "--diff-filter=A", "--format=%H", REVISION,
                             "--", path).decode().strip()
            if not added:
                raise ValueError(f"Missing introduction commit for {path}")
            self.files[path] = {
                "added": added,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            original = self.git("cat-file", "blob", f"{added}:{path}")
            if original != data:
                self.files[path]["original_sha256"] = hashlib.sha256(original).hexdigest()
                self.files[path]["last_change"] = self.git(
                    "log", "-1", "--format=%H", REVISION, "--", path
                ).decode().strip()
        return data

    def read(self, name):
        return json.loads(self.blob("outputs/" + name))

    def verify(self, path, digest):
        if path not in self.files:
            self.blob(path)
        if self.files[path]["sha256"] != digest:
            raise ValueError(f"Archived SHA-256 mismatch: {path}")


def _verify_manifests(source):
    registry = source.read("day13/02_protocol_v2_historical_registry.json")
    for path, digest in registry["source_fingerprints"].items():
        source.verify(path, digest)
    results = source.read("day15/07_results_source_manifest.json")
    for path, digest in results["source_file_sha256"].items():
        if path.startswith(("outputs/day12/", "outputs/day14/01_", "outputs/day14/03_")):
            source.verify(path, digest)
    controls = source.read("day12/06_field_control_sensitivity.json")
    source.verify("outputs/day12/03_multiseed_verified_aggregate.json", controls["source_sha256"])
    return registry["primary_semantically_validated_lexical_controls"]


def _review(source, original):
    """Compare separate historical records. Never pool labels across reviews."""
    decision = source.read("day53/06_validation_acceptance_decision.json")
    review = "day53/05_observation_level_relational_coverage.json"
    later = source.read(review)
    for name in (FROZEN, SPLIT, review):
        path = "outputs/" + name
        source.verify(path, decision["source_sha256"][path])

    frozen = source.read(FROZEN)
    for key, digest in (("frozen_label_payload", later["frozen_original_labels_sha256"]),
                        ("evaluation_protocol_amendment", frozen["evaluation_protocol_amendment_sha256"])):
        canonical = json.dumps(frozen[key], sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != digest:
            raise ValueError(f"Changed frozen record: {key}")
    historical = decision["metric_decisions"]["original_day46_relational_protocol"]
    if (historical["original_complete_relational_triples"] != original["complete_relational_triples"]
            or historical["original_training_supported_triples"] != original["training_supported_relational_triples"]):
        raise ValueError("Day 53 historical counts differ from Day 46")

    fields = ("exact_complete_provisional_relational_triples",
              "exact_complete_training_supported_relational_triples",
              "independent_validation_labels_available", "new_validation_labels_promoted",
              "generator_training_authorized", "pending_readiness_requirements")
    if any(later[k] != decision[k] for k in fields):
        raise ValueError("Inconsistent Day 53 coverage and decision records")
    return {k: decision[k] for k in fields}


def _adapter_checks(read):
    """Compare saved actions and gradient records. This never loads model weights."""
    baseline = read("day14/01_real_checkpoint_baseline.json")
    zero = read("day14/03_zero_adapter_real_integration.json")
    for key in ("observation_file_sha256", "noise_array_sha256", "checkpoint_weights_sha256"):
        if baseline[key] != zero[key]:
            raise ValueError(f"Day 14 input mismatch: {key}")
    rows = zero["records"]
    if ([row["hook_invocations"] for row in rows] != [0, 1, 0]
            or not zero["zero_adapter_output_verified"] or zero["adapter_training_steps"]):
        raise ValueError("Day 14 zero-adapter insertion or restoration mismatch")
    for key in ("language_token_sha256", "normalized_first_action", "postprocessed_first_action"):
        if any(row[key] != baseline["records"][0][key] for row in baseline["records"] + rows):
            raise ValueError(f"Day 14 zero-adapter mismatch: {key}")

    diagnostic = read("day23/06_native_loss_full_weight_integrity.json")
    semantic = read("day40/05_real_semantic_native_gradient.json")
    if (diagnostic["fingerprint_before"] != diagnostic["fingerprint_after"]
            or diagnostic["optimizer_step_executed"]
            or semantic["backbone_before"] != semantic["backbone_after"]
            or semantic["adapter_before"] != semantic["adapter_after"]
            or not semantic["backbone_gradients_absent"] or semantic["optimizer_steps"]):
        raise ValueError("Archived gradient check is inconsistent with frozen parameters")
    return {
        "zero_adapter_first_action_equal": True,
        "day40_conditioning_source": semantic["conditioning_source"],
        "day40_nonzero_gradients": sorted(
            k for k, v in semantic["adapter_gradients"].items() if v["nonzero_elements"]
        ),
        "day40_optimizer_steps": semantic["optimizer_steps"],
    }


def trace(root):
    source = Snapshot(root)
    if source.git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Use a full clone of causal-vla-thesis to trace original commits")
    for script in PRODUCERS:
        source.blob(f"experiments/{script}.py")
    for seed in (20260925, 20260926):
        source.blob(f"outputs/day12/noise_seed_{seed}.npy")
    coverage = check_coverage(source.read)
    verification = verify_interventions(source.read)
    verification["validated_lexical_controls"] = _verify_manifests(source)
    return {
        "source_repository": "yahyarimi/causal-vla-thesis",
        "source_revision": REVISION,
        "coverage_recomputed": coverage,
        "day53_reported_only": _review(source, coverage["day46_validation"]),
        "prompt_sensitivity_recomputed": verification,
        "adapter_archive_checks": _adapter_checks(source.read),
        "files": source.files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="Full local causal-vla-thesis clone")
    args = parser.parse_args()
    try:
        report = json.dumps(trace(args.repository), indent=2, sort_keys=True, allow_nan=False)
        if "VLA_RUN_DIR" in os.environ:
            with (Path(os.environ["VLA_RUN_DIR"]) / "archive.json").open("x", encoding="utf-8") as f:
                f.write(report + "\n")
        print(report)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
