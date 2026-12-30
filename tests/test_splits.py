import unittest

from vla.splits import validate_split


class SplitTests(unittest.TestCase):
    def setUp(self):
        # Synthetic IDs repeat across tasks, as local demonstration numbers can.
        splits = ["train"] * 40 + ["validation"] * 5 + ["test"] * 5
        self.rows = [
            {"task_id": str(task), "episode_id": str(episode), "split": split}
            for task in range(10)
            for episode, split in enumerate(splits)
        ]

    def test_distinct_ids_without_content_evidence(self):
        self.assertEqual(validate_split(iter(self.rows)), {
            "tasks": 10,
            "episodes": 500,
            "counts": {"train": 400, "validation": 50, "test": 50},
            "content_hashes_checked": False,
        })

    def test_same_episode_within_or_across_splits(self):
        for index in (1, 40, 45):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "repeats episode"):
                rows = self.rows.copy()
                rows[index] = dict(rows[index], episode_id="0")
                validate_split(rows)

    def test_wrong_number_of_tasks(self):
        with self.assertRaisesRegex(ValueError, "10 tasks"):
            validate_split(self.rows[50:])

    def test_global_counts_can_hide_invalid_per_task_counts(self):
        self.rows[0]["split"] = "test"
        self.rows[-1]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "Task '0'"):
            validate_split(self.rows)

    def test_bad_fields(self):
        valid = self.rows[0]
        malformed = [
            None,
            {},
            dict(valid, task_id=" "),
            dict(valid, episode_id=1),
            dict(valid, episode_id="0 "),
            dict(valid, split="val"),
            dict(valid, content_sha256=None),
            dict(valid, content_sha256="0" * 63),
            dict(valid, content_sha256="g" * 64),
        ]
        for row in malformed:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "Row 1"):
                self.rows[0] = row
                validate_split(self.rows)

    def test_partial_digests_are_rejected(self):
        self.rows[-1]["content_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "every episode"):
            validate_split(self.rows)

    def test_repeated_content_under_different_ids(self):
        for i, row in enumerate(self.rows):
            row["content_sha256"] = f"{i:064x}"
        self.assertTrue(validate_split(self.rows)["content_hashes_checked"])
        self.rows[-1]["content_sha256"] = self.rows[10]["content_sha256"].upper()
        with self.assertRaisesRegex(ValueError, "repeats a content_sha256"):
            validate_split(self.rows)
