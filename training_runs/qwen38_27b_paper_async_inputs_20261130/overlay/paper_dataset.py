"""Load the original pinned Hugging Face Arrow artifact."""
from pathlib import Path

import pyarrow as pa


def load_from_disk(directory):
    with pa.memory_map(str(Path(directory) / "data-00000-of-00001.arrow")) as stream:
        dataset = pa.ipc.open_stream(stream).read_all().to_pylist()
    if len(dataset) != 500 or any(len(row["problem_shards"]) != 2 for row in dataset):
        raise ValueError("Expected 500 MATH-500 tasks with two shards each")
    return dataset
