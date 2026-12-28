import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from minisgl import parquet_images
from minisgl.training.trace import ForwardBatch, ForwardRequest, TensorData, Trace
from minisgl_examples.training.image_steering.rollout import serialize_trace
from PIL import Image


class Processor:
    image_token = "<image>"
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 5)

    def __call__(self, *, images, **kwargs):
        return {
            "input_ids": torch.tensor([5]),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.tensor(images.getpixel((0, 0)), dtype=torch.float32),
        }


@pytest.mark.parametrize(
    ("sides", "location"),
    [
        (("image_after",), "legacy_path"),
        (("image_before",), "environment"),
        (("image_before", "image_after"), "hub"),
    ],
)
def test_replay_from_parquet(tmp_path, monkeypatch, sides, location):
    processor = Processor()
    monkeypatch.setattr(parquet_images, "_processor", lambda *args: processor)
    monkeypatch.delenv("DATASET", raising=False)
    assets = {}
    for side, color in [("image_before", "red"), ("image_after", "blue")]:
        stream = BytesIO()
        Image.new("RGB", (1, 1), color).save(stream, format="PNG")
        assets[side] = {"bytes": stream.getvalue()}
    path = tmp_path / "images.parquet"
    pq.write_table(pa.Table.from_pylist([{"id": "sample", "inputs": assets}]), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = dict(
        id="sample",
        sha256=digest,
        repo="test/images",
        revision="rev",
        file=path.name,
        processor="test-model",
        processor_revision=None,
        max_image_pixels=65536,
    )
    downloads = []

    def download(repo_id, filename, *, repo_type, revision):
        downloads.append((repo_id, filename, repo_type, revision))
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    parquet_images._image_table.cache_clear()
    if location == "legacy_path":
        source["path"] = str(path)
    elif location == "environment":
        monkeypatch.setenv("DATASET", str(path))

    batches = []
    image_blocks = {}
    for step, side in enumerate(sides):
        values = parquet_images.image_inputs(processor, assets[side], 65536)
        block = step + 1
        image_blocks[block] = side
        req = ForwardRequest(
            (5,), block, 0, ((block, 0),), TensorData.capture(values["pixel_values"])
        )
        batches.append(ForwardBatch(step, "prefill", (req,)))
    trace = Trace(batches=batches, steps=len(batches))
    compact = json.loads(json.dumps(serialize_trace(trace, image_blocks, source)))
    refs = [batch["requests"][0]["pixel_values"] for batch in compact["batches"]]
    assert [ref["column"] for ref in refs] == list(sides)
    assert all("data" not in ref for ref in refs)
    assert Trace.from_dict(compact) == Trace.from_dict(asdict(trace)) == trace

    refs[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Pixel tensor mismatch"):
        Trace.from_dict(compact)
    assert downloads == (
        [("test/images", path.name, "dataset", "rev")] if location == "hub" else []
    )
