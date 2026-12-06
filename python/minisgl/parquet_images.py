"""Read Qwen image inputs from the same Parquet assets used during collection."""

import hashlib
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image


def image_inputs(processor, asset, max_pixels):
    with Image.open(BytesIO(asset["bytes"])) as image:
        picture = image.convert("RGB")
    values = processor(
        text="<|vision_start|>" + processor.image_token + "<|vision_end|>\n",
        images=picture,
        return_tensors="pt",
        images_kwargs={"size": {"shortest_edge": 65536, "longest_edge": max_pixels}},
    )
    ids = values["input_ids"].flatten().to(torch.int32)
    image_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    types = values.get("mm_token_type_ids", (ids == image_id).long()).flatten()
    if not (types == 1).any():
        raise ValueError("Processor produced no image tokens")
    return {
        "input_ids": ids,
        "pixel_values": values["pixel_values"],
        "image_grid_thw": values["image_grid_thw"],
        "mm_token_type_ids": types,
    }


def pixel_digest(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def _image_table(path, repo, revision, filename, sha256):
    import pyarrow.parquet as pq

    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, filename, revision=revision, repo_type="dataset")
    path = Path(path).expanduser()
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError("Replay Parquet checksum does not match the recorded dataset")
    table = pq.read_table(path, columns=["id", "inputs.image_before", "inputs.image_after"])
    indices = {sid: i for i, sid in enumerate(table["id"].to_pylist())}
    if len(indices) != len(table):
        raise ValueError("Replay Parquet contains duplicate sample IDs")
    return table, indices


@lru_cache(maxsize=2)
def _processor(name, revision):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(name, revision=revision, trust_remote_code=False)


def restore_pixels(source, ref):
    """Resolve one request. DATASET and MODEL_PATH can select local copies for offline replay."""
    column = ref["column"]
    if column not in ("image_before", "image_after") or "data" in ref:
        raise ValueError("Invalid Parquet pixel reference")
    path = os.environ.get("DATASET")
    legacy_path = source.get("path")
    if not path and legacy_path and Path(legacy_path).is_file():
        path = legacy_path
    table, indices = _image_table(
        path, source["repo"], source["revision"], source["file"], source["sha256"]
    )
    asset = table[column][indices[source["id"]]].as_py()
    model = os.environ.get("MODEL_PATH")
    if not model:
        local_model = source.get("processor_path")
        model = local_model if local_model and Path(local_model).is_dir() else source["processor"]
    processor = _processor(model, source["processor_revision"])
    pixels = image_inputs(processor, asset, source["max_image_pixels"])["pixel_values"]
    if (
        tuple(pixels.shape) != tuple(ref["shape"])
        or str(pixels.dtype).removeprefix("torch.") != ref["dtype"]
        or pixel_digest(pixels) != ref["sha256"]
    ):
        raise ValueError(f"Pixel tensor mismatch for {source['id']}/{column}")
    return pixels
