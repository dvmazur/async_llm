"""Compare a reference evaluator result with an instrumented rollout."""

import argparse
import json
from pathlib import Path


def compare(reference, candidate):
    for role in ("thinker", "writer"):
        left, right = (run["token_ids"][role] for run in (reference, candidate))
        if left != right:
            position = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                            min(len(left), len(right)))
            raise ValueError(f"{role} diverges at token {position}, lengths {len(left)}/{len(right)}")
    for field in ("id", "idx", "sample_seed", "events", "image_replaced", "final_image",
                  "writer_reminder_pending", "hit_eos", "thinker_text", "generated_text"):
        if reference[field] != candidate[field]:
            raise ValueError(f"Mismatch in {field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    print("Identical tokens, probe decisions and logits, update events, text and termination")
