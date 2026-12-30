from dataclasses import asdict, fields
import unittest

from vla.reasoning import Intention, ReasoningState, Relation


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.state = ReasoningState(
            subtask="approach", target="cup",
            spatial=Relation("cup", "left_of", "plate"),
            intent=Intention("reach", "open"), expected_state=None,
        )

    def test_gripper_is_inside_intent(self):
        self.assertEqual(len(fields(self.state)), 5)
        changed = self.state.intervene("intent.gripper", "close")
        expected = asdict(self.state)
        expected["intent"]["gripper"] = "close"
        self.assertEqual(asdict(changed), expected)
        self.assertEqual(self.state.intent.gripper, "open")

    def test_change_only_relation(self):
        changed = self.state.intervene("spatial.relation", "right_of")
        expected = asdict(self.state)
        expected["spatial"]["relation"] = "right_of"
        self.assertEqual(asdict(changed), expected)
        self.assertEqual(self.state.spatial.relation, "left_of")

    def test_target_does_not_silently_change_subject(self):
        changed = self.state.intervene("target", "bowl")
        self.assertEqual(changed.target, "bowl")
        self.assertEqual(changed.spatial, self.state.spatial)

    def test_reject_unsupported_or_ineffective_edits(self):
        for key, value in [
            ("expected_state", "held"), ("gripper", "close"),
            ("target", "cup"), ("target", None), ("intent.arm", " "),
            ("expert_action", "pick"), ("spatial.relation", " left_of"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.state.intervene(key, value)

    def test_malformed_labels_fail_instead_of_becoming_classes(self):
        for invalid in ["", "   ", ["cup"], True, 1]:
            with self.subTest(label=invalid), self.assertRaises(ValueError):
                Relation(invalid, None, None)
