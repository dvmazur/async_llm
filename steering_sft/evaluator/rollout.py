"""Compatibility entry point for the shared image-steering generator."""

import asyncio

from minisgl_examples.training.image_steering.rollout import (
    DATASET_SHA256,
    PROTOCOL,
    REMINDER,
    SuffixProbe,
    append_note,
    arguments,
    generate,
    image_inputs,
    prepare_pair,
    replace_image,
    run,
    run_jobs,
    sample,
    sample_ids,
)

__all__ = [
    "DATASET_SHA256",
    "PROTOCOL",
    "REMINDER",
    "SuffixProbe",
    "append_note",
    "arguments",
    "generate",
    "image_inputs",
    "prepare_pair",
    "replace_image",
    "run",
    "run_jobs",
    "sample",
    "sample_ids",
]

if __name__ == "__main__":
    asyncio.run(run(arguments()))
