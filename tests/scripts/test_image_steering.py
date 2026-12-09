"""A matching final answer can hide a different image-steering trajectory."""

import unittest
from copy import deepcopy

from minisgl_examples.training.image_steering.compare_rollouts import compare


class RolloutComparisonTest(unittest.TestCase):
    def test_same_answer_requires_same_tokens_and_event_positions(self):
        reference = {
            "id": "example", "idx": 0, "sample_seed": 42,
            "token_ids": {"thinker": [11, 12], "writer": [31]},
            "events": [{"event": "image_replaced", "thinker_tokens": 1, "writer_tokens": 0}],
            "image_replaced": True, "final_image": "after", "writer_reminder_pending": False,
            "hit_eos": True, "thinker_text": "recheck", "generated_text": "3",
        }
        compare(reference, deepcopy(reference))
        for role in ("thinker", "writer"):
            with self.subTest(role=role):
                candidate = deepcopy(reference)
                candidate["token_ids"][role][0] += 1
                with self.assertRaisesRegex(ValueError, role):
                    compare(reference, candidate)
        candidate = deepcopy(reference)
        candidate["events"][0]["thinker_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "events"):
            compare(reference, candidate)


if __name__ == "__main__":
    unittest.main()
