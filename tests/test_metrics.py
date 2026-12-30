import json
import unittest

from vla.metrics import score_relations
from vla.reasoning import Relation


class RelationMetricsTests(unittest.TestCase):
    def test_imbalanced_labels_and_unseen_classes(self):
        rows = [
            (Relation("cup", "left", "plate"), Relation("cup", "left", "plate")),
            (Relation("cup", "left", "plate"), Relation("cup", "left", "tray")),
            (Relation("cup", "left", "tray"), Relation("cup", "right", "tray")),
            (Relation("bowl", "right", "tray"), Relation("mug", "right", "tray")),
        ]
        trained = {"subject": {"cup"}, "relation": {"left", "right"}, "reference": {"plate"}}
        result = score_relations(iter(rows), train_classes=trained)
        subject = result["components"]["subject"]
        self.assertEqual(subject["support"], {"cup": 3, "bowl": 1})
        self.assertEqual(subject["recall"], {"cup": 1, "bowl": 0})
        self.assertEqual(subject["confusion"], {"cup": {"cup": 3}, "bowl": {"mug": 1}})
        self.assertEqual(subject["train_supported"], {"cup": True, "bowl": False})
        # Subject (1+0)/2, relation (2/3+1)/2, reference (1/2+1)/2.
        self.assertAlmostEqual(result["relational_mba"], (1 / 2 + 5 / 6 + 3 / 4) / 3)
        self.assertEqual(result["joint_n"], 4)
        self.assertEqual(result["joint_exact_match"], 1 / 4)
        self.assertEqual(result["relational_mba"], score_relations(rows)["relational_mba"])
        json.dumps(result, allow_nan=False)

    def test_masking_changes_component_and_joint_denominators(self):
        complete = Relation("cup", "left", "plate")
        result = score_relations([
            (complete, complete),
            (Relation("cup", None, None), Relation("mug", "right", None)),
        ])
        self.assertEqual(result["n_rows"], 2)
        self.assertEqual(result["joint_n"], 1)
        self.assertEqual(result["joint_exact_match"], 1)
        self.assertEqual(result["components"]["subject"]["n"], 2)
        self.assertEqual(result["components"]["relation"]["n"], 1)
        self.assertTrue(result["components"]["relation"]["single_class"])
        self.assertAlmostEqual(result["relational_mba"], (1 / 2 + 1 + 1) / 3)

    def test_undefined_scores_are_not_replaced_or_dropped(self):
        partial = Relation("cup", None, "plate")
        for rows in ([], [(partial, partial)]):
            result = score_relations(rows)
            self.assertIsNone(result["components"]["relation"]["balanced_accuracy"])
            self.assertIsNone(result["relational_mba"])
            self.assertIsNone(result["joint_exact_match"])
            self.assertEqual(result["joint_n"], 0)

    def test_missing_prediction_cannot_reduce_denominator(self):
        with self.assertRaisesRegex(ValueError, "relation"):
            score_relations([(Relation("cup", "left", "plate"), Relation("cup", None, "plate"))])

    def test_training_support_requires_explicit_label_sets(self):
        with self.assertRaises(ValueError):
            score_relations([], train_classes={"subject": {"cup"}})
        with self.assertRaises(ValueError):
            invalid = {"subject": "cup", "relation": set(), "reference": set()}
            score_relations([], train_classes=invalid)
