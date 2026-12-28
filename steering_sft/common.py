"""Shared constants and manifest checks for the recorded steering experiment."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POSITIONS = (0, 16, 32, 64, 128, 256, 512)
DATA_SHA = "18125e129d92e04f459a9ee02cb6282c3372e3953a213c983026c7dadbe82a35"
PROTOCOL = "four_blocks_image_replace_suffix_probe_v2"
TEACHER_ID = "Qwen/Qwen3.8-27B"
TEACHER_REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
REVISIONS = {
    "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def catalog():
    rows = json.loads((HERE / "catalog.json").read_bytes())
    held = json.loads((HERE / "fixed_subset_50.json").read_bytes())
    ids = {x["id"] for x in rows}
    if (
        len(rows) != len(ids)
        or len(ids) != 513
        or held["dataset_sha256"] != DATA_SHA
        or len(held["sample_ids"]) != 50
        or len(set(held["sample_ids"]) & ids) != 50
    ):
        raise ValueError("Invalid pinned dataset or fixed50")
    return rows, held["sample_ids"]


def snapshot_model(size, tokenizer_only=False):
    from huggingface_hub import snapshot_download

    revision = TEACHER_REV if size == "27B" else REVISIONS[size]
    patterns = (
        [
            "config.json",
            "*token*",
            "*.jinja",
            "*vocab*",
            "merges.txt",
            "chat_template*",
            "*preprocessor*",
        ]
        if tokenizer_only
        else None
    )
    model_id = TEACHER_ID if size == "27B" else f"Qwen/Qwen3.5-{size}"
    return snapshot_download(model_id, revision=revision, allow_patterns=patterns)
