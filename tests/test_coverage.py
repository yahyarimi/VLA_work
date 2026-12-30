import json
import unittest
from copy import deepcopy

from vla.coverage import EXPANDED, FROZEN, INITIAL, ORDER, REVIEW, SPLIT, check_coverage


class CoverageTests(unittest.TestCase):
    """Synthetic archive with one supported and one unseen spatial predicate."""

    def setUp(self):
        partitions = ["train"] * 40 + ["validation"] * 5 + ["test"] * 5
        episodes = [
            {"task_file": f"file{i}", "episode_id": str(j), "split": split,
             "global_episode_id": f"file{i}::{j}", "timestep_count": 5}
            for i in range(10) for j, split in enumerate(partitions)
        ]
        mask = [False, False, True, True, True, False, False, False]

        def observation(frame, episode, relation):
            p = dict(episodes[episode], task_label="synthetic", timestep=frame)
            return {
                "review_id" if episode == 40 else "candidate_id": f"row-{frame}",
                "provenance": p, "approved_component_masks": dict(zip(ORDER, mask)),
                "effective_training_masks": dict.fromkeys(ORDER, False),
                "reasoning_targets": {
                    "q": "uncertain", "e": "uncertain", "g": "uncertain",
                    "u": {"arm_intention": "uncertain", "gripper_intention": "uncertain"},
                    "rho": {"subject": "A", "relation": relation, "reference": "B"},
                },
            }

        train = {"records": [observation(0, 0, "left")], "approved_partial_annotation_count": 1,
                 "training_episode_count": 1, "approved_component_count": 3,
                 "masked_component_count": 5}
        reviews = [observation(0, 40, "left"), observation(1, 40, "right")]
        review = {"records": reviews, "approved_partial_annotation_count": 2,
                  "validation_demonstration_count": 1, "approved_component_count": 6,
                  "masked_component_count": 10}
        support = {"rho_subject": {"A": 1}, "rho_relation": {"left": 1}, "rho_reference": {"B": 1}}
        frozen = [
            dict(row["provenance"], review_id=row["review_id"],
                 reasoning_targets=row["reasoning_targets"], approved_component_mask=mask,
                 effective_training_mask=[False] * len(ORDER),
                 training_supported_component_mask=mask.copy())
            for row in reviews
        ]
        frozen[1]["training_supported_component_mask"][3] = False
        archive = {
            "frozen_label_payload": {"component_order": ORDER, "records": frozen[::-1]},
            "class_coverage": {k: {"training_class_counts": support.get(k, {})} for k in ORDER},
            "approved_validation_observations": 2, "validation_demonstrations": 1,
            "approved_components": 6, "masked_components": 10, "complete_relational_triples": 2,
            "training_supported_relational_triples": 1, "training_supported_approved_targets": 5,
        }
        self.docs = {SPLIT: {"assignments": episodes}, INITIAL: train, EXPANDED: deepcopy(train),
                     REVIEW: review, FROZEN: deepcopy(archive)}

    def test_aggregate_coverage_joins_by_id_and_respects_masks(self):
        result = check_coverage(self.docs.__getitem__)
        self.assertNotIn("file0", json.dumps(result))
        self.assertEqual(result["day46_validation"]["training_supported_relational_triples"], 1)
        self.assertEqual(result["day46_validation"]["complete_relational_triples"], 2)

    def test_wrong_partition(self):
        self.docs[REVIEW]["records"][0]["provenance"]["global_episode_id"] = "file0::0"
        with self.assertRaisesRegex(ValueError, "partition"):
            check_coverage(self.docs.__getitem__)

    def test_duplicate_frame(self):
        self.docs[REVIEW]["records"][1]["provenance"]["timestep"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check_coverage(self.docs.__getitem__)

    def test_unmasked_uncertain_label(self):
        self.docs[EXPANDED]["records"][0]["approved_component_masks"]["q"] = True
        with self.assertRaisesRegex(ValueError, "explicit mask"):
            check_coverage(self.docs.__getitem__)

    def test_incorrect_training_support(self):
        rows = self.docs[FROZEN]["frozen_label_payload"]["records"]
        rows[0]["training_supported_component_mask"][3] = True
        with self.assertRaisesRegex(ValueError, "mask mismatch"):
            check_coverage(self.docs.__getitem__)

    def test_effective_masks_stay_inactive(self):
        self.docs[REVIEW]["records"][1]["effective_training_masks"]["rho_relation"] = True
        with self.assertRaisesRegex(ValueError, "inactive training"):
            check_coverage(self.docs.__getitem__)

    def test_disagrees_with_archived_count(self):
        self.docs[FROZEN]["training_supported_relational_triples"] = 2
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            check_coverage(self.docs.__getitem__)
