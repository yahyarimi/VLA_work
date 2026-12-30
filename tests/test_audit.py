"""Synthetic fixtures only. These arbitrary IDs must never define the study split."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from vla.audit import audit


class AuditTests(unittest.TestCase):
    def write(self, name, rows):
        path = self.directory / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        episodes = [
            {"task_id": f"toy{task}", "episode_id": f"{split}{i}", "split": split}
            for task in range(10)
            for split, n in [("train", 40), ("validation", 5), ("test", 5)]
            for i in range(n)
        ]
        self.split = self.write("split.jsonl", episodes)
        self.labels, self.predictions = [], []
        for episode in episodes:
            if episode["task_id"] not in {"toy0", "toy1"} or episode["split"] != "validation":
                continue
            for frame in range(8):
                row = {
                    "task_id": episode["task_id"], "episode_id": episode["episode_id"],
                    "frame_id": str(frame),
                    "spatial": {"subject": "cup", "relation": "left" if frame < 4 else "right",
                                "reference": "plate" if frame else None},
                }
                self.labels.append(dict(row, approval_ref="synthetic-only"))
                self.predictions.append(row)
        self.gold = self.write("gold.jsonl", self.labels)

    def test_cli_aligns_reversed_predictions_and_saves_report(self):
        predictions = self.write("predictions.jsonl", reversed(self.predictions))
        result = subprocess.run(
            [sys.executable, "-m", "vla.audit", self.split, "--labels", self.gold,
             "--predictions", predictions],
            env={**os.environ, "VLA_RUN_DIR": str(self.directory)},
            check=True, text=True, capture_output=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(report, json.loads((self.directory / "audit.json").read_text()))
        self.assertEqual(report["scores"]["relational_mba"], 1)
        self.assertEqual(report["scores"]["joint_n"], 70)
        self.assertEqual(report["partial_validation"]["unmasked"]["reference"], 70)
        self.assertEqual(report["input_sha256"]["split"],
                         hashlib.sha256(self.split.read_bytes()).hexdigest())

    def test_audit_without_predictions_does_not_create_scores(self):
        self.assertNotIn("partial_validation", audit(self.split))
        self.assertNotIn("scores", audit(self.split, self.gold))

    def test_fully_masked_cohort_is_unscorable(self):
        masked = {"subject": None, "relation": None, "reference": None}
        labels = self.write("masked.jsonl", [dict(row, spatial=masked) for row in self.labels])
        predictions = self.write("predictions.jsonl", self.predictions)
        report = audit(self.split, labels, predictions)
        self.assertFalse(report["partial_validation"]["relational_mba_computable"])
        self.assertIsNone(report["scores"]["relational_mba"])
        self.assertEqual(report["scores"]["joint_n"], 0)

    def test_no_training_or_test_episode_in_partial_validation(self):
        for other in ["train0", "test0", "unknown"]:
            self.labels[0]["episode_id"] = other
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "validation episode"):
                audit(self.split, self.write("wrong.jsonl", self.labels))

    def test_incomplete_or_duplicated_cohort(self):
        for rows in [self.labels[:-1], self.labels + self.labels[:1]]:
            with self.assertRaises(ValueError):
                audit(self.split, self.write("wrong.jsonl", rows))

    def test_approval_and_explicit_mask_format(self):
        for changes in [{"approval_ref": ""}, {"mask": False}, {"spatial": {"subject": "cup"}}]:
            rows = [dict(self.labels[0], **changes), *self.labels[1:]]
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit(self.split, self.write("wrong.jsonl", rows))

    def test_no_silent_prediction_drops_or_label_file_as_predictions(self):
        extra = dict(self.predictions[0], frame_id="new")
        for rows in [self.predictions[:-1], self.predictions + [extra],
                     self.predictions[1:] + [extra], self.predictions * 2, self.labels]:
            with self.assertRaises(ValueError):
                audit(self.split, self.gold, self.write("wrong.jsonl", rows))

    def test_training_support_uses_only_training_rows(self):
        predictions = self.write("predictions.jsonl", self.predictions)
        with self.assertRaisesRegex(ValueError, "training episodes"):
            audit(self.split, self.gold, predictions, self.gold)
        train = self.write("train.jsonl", [dict(self.labels[1], episode_id="train0")])
        report = audit(self.split, self.gold, predictions, train)
        relation = report["scores"]["components"]["relation"]
        self.assertEqual(relation["train_supported"], {"left": True, "right": False})
        self.assertEqual(relation["n"], 80)

    def test_duplicate_json_keys_do_not_silently_override_values(self):
        self.gold.write_text('{"spatial":{"relation":null,"relation":"right"}}\n')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
            audit(self.split, self.gold)
