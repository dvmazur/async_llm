"""Sharded MATH-500 dataset, correction prompt, and split metrics."""

import json
import os
from pathlib import Path

from minisgl_examples.training.scaled_runs import asyncllm_run as run

DATASET = "MrDarkTesla/math_500_sharded"
REVISION = "660e78826c964737cfb75851913536b16dc2942e"
ARROW_FILE = "data-00000-of-00001.arrow"
INSTRUCTIONS = (
    "Solve the problem in at most five short reasoning steps. Additional information "
    "may arrive while you work; apply it before finalizing. Do not restate or audit "
    "your instructions. Put the final answer within \\boxed{}.\n\n"
)


def load_dataset(path: Path | None) -> list[dict]:
    import pyarrow as pa
    from huggingface_hub import hf_hub_download

    if path is None:
        attached = [p for p in Path(run.input_dir).rglob(ARROW_FILE) if p.is_file()]
        if len(attached) > 1:
            raise ValueError(
                f"Multiple copies of {ARROW_FILE} in {run.input_dir}; provide an explicit dataset path"
            )
        if attached:
            path = attached[0]
    if path is None:
        path = Path(hf_hub_download(DATASET, ARROW_FILE, repo_type="dataset", revision=REVISION))
    content = path.read_bytes()
    table = pa.ipc.open_stream(pa.BufferReader(content)).read_all()
    rows = table.select(["problem_shards", "answer"]).to_pylist()
    if len(rows) != 500:
        raise ValueError(f"Expected 500 Sharded MATH-500 examples, found {len(rows)}")
    for index, row in enumerate(rows):
        shards = row["problem_shards"]
        if len(shards) != 2 or not all(isinstance(s, str) and s.strip() for s in shards):
            raise ValueError(f"Invalid problem_shards at dataset index {index}")
    print(f"Verified {len(rows)} rows from {DATASET}@{REVISION} ({path})", flush=True)
    return rows


KS = (0, 16, 32, 64, 128, 256, 512)


def score(rows, train_ids, field="correct"):
    result = {}
    for split, take_train in (("train", True), ("test", False)):
        subset = [r for r in rows if (r["index"] in train_ids) == take_train]
        result[split] = {"correct": sum(r[field] for r in subset), "total": len(subset)}
    return result


TOKEN_CAP = 16384
INPUTS = Path(os.environ["INPUT_DATA_PATH"])
OUT = Path(run.output_dir)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
