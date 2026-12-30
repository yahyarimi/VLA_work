"""Test the archived evidence checks without requiring private research files."""

import unittest
from unittest.mock import Mock

from vla.archive import Snapshot, _adapter_checks


class ArchiveTests(unittest.TestCase):
    def test_changed_file_keeps_both_digests_and_rejects_wrong_reference(self):
        source = Snapshot("example")
        source.git = Mock(side_effect=[b"edited", b"first\n", b"original", b"second\n"])
        source.blob("example.py")
        entry = source.files["example.py"]
        self.assertEqual((entry["added"], entry["last_change"]), ("first", "second"))
        self.assertNotEqual(entry["sha256"], entry["original_sha256"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            source.verify("example.py", entry["original_sha256"])

    def test_adapter_parity_requires_matched_actions_and_unchanged_parameters(self):
        inputs = dict(observation_file_sha256="scene", noise_array_sha256="seed",
                      checkpoint_weights_sha256="weights")
        row = dict(language_token_sha256="instruction", normalized_first_action=[1] * 7,
                   postprocessed_first_action=[2] * 7)
        zero = dict(inputs, records=[dict(row, hook_invocations=n) for n in (0, 1, 0)],
                    zero_adapter_output_verified=True, adapter_training_steps=0)
        gradient = dict(backbone_before="a", backbone_after="a", adapter_before="b",
                        adapter_after="b", backbone_gradients_absent=True, optimizer_steps=0,
                        conditioning_source="synthetic", adapter_gradients={})
        docs = {
            "day14/01_real_checkpoint_baseline.json": dict(inputs, records=[row]),
            "day14/03_zero_adapter_real_integration.json": zero,
            "day23/06_native_loss_full_weight_integrity.json": dict(
                fingerprint_before="f", fingerprint_after="f", optimizer_step_executed=False
            ),
            "day40/05_real_semantic_native_gradient.json": gradient,
        }
        self.assertTrue(_adapter_checks(docs.__getitem__)["zero_adapter_first_action_equal"])
        for record, field, replacement in [
            (zero, "noise_array_sha256", "other"),
            (zero["records"][1], "postprocessed_first_action", [0] * 7),
            (gradient, "adapter_after", "changed"),
            (gradient, "optimizer_steps", 1),
        ]:
            old = record[field]
            record[field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                _adapter_checks(docs.__getitem__)
            record[field] = old
