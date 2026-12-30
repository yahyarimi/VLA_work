"""Small arithmetic and failure cases for archived prompt comparisons."""

import unittest

from vla.interventions import (
    CONDITIONS, FACTUAL, REPEAT, SEEDS, SEMANTIC, SURFACE, _actions, _contrasts, _index,
)


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(state_id=1, noise_seed=SEEDS[1], noise_sha256="toy", condition_id=name,
                 action=[0] * 7)
            for name in (*CONDITIONS, FACTUAL, REPEAT)
        ]

    def actions(self):
        return _actions(self.rows, SEEDS[1], 1, "toy")

    def test_first_action_and_translation_are_distinct(self):
        actions = self.actions()
        actions["target_entity_swap"] = [3, 0, 0, 0, 0, 0, 4]
        actions["expected_state_change"] = [1, 0, 0, 0, 0, 0, 0]
        actions["surface_g_ready_gripping"] = [6, 0, 0, 0, 0, 0, 0]
        expected = {
            (SEEDS[1], 1, name): {
                "action_l2": 5 if name == "target_entity_swap" else actions[name][0],
                "translation_l2": actions[name][0],
                "action_difference": actions[name],
            }
            for name in CONDITIONS
        }
        result = _contrasts(actions, expected, SEEDS[1], 1)
        self.assertEqual(result["semantic_mean"], 6 / len(SEMANTIC))
        self.assertEqual(result["matched_surface_mean"], 6 / len(SURFACE))
        self.assertEqual(result["semantic_minus_three_controls"], -1)
        self.assertEqual(result["semantic_minus_two_controls"], 1)
        expected[SEEDS[1], 1, "target_entity_swap"]["action_l2"] = 3
        with self.assertRaisesRegex(ValueError, "Archive mismatch"):
            _contrasts(actions, expected, SEEDS[1], 1)

    def test_incomplete_repeated_or_mismatched_conditions(self):
        original = self.rows[0]
        for change in (dict(noise_sha256="other"), dict(noise_seed=0), dict(state_id=2),
                       dict(action=[0] * 6), dict(action=[float("nan")] * 7),
                       dict(condition_id=FACTUAL)):
            self.rows[0] = dict(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.actions()
        self.rows.pop(0)
        with self.assertRaises(ValueError):
            self.actions()

    def test_changed_factual_repeat_is_rejected(self):
        self.rows[-1]["action"][0] = 1
        with self.assertRaisesRegex(ValueError, "repeat"):
            self.actions()

    def test_unexpected_duplicate_does_not_overwrite_evidence(self):
        with self.assertRaisesRegex(ValueError, "Repeated record"):
            _index(self.rows * 2, "state_id", "condition_id")
