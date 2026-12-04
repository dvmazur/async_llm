"""Evaluation on the held-out sharded VQA sample from dvmazur/async_llm."""

import json
from pathlib import Path

from ..dataset import DATASET_FILE, DATASET_REPO, DATASET_REVISION, DATASET_SHA256

REVISIONS = {
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def fixed_ids(dataset_ids):
    manifest = json.loads(Path(__file__).with_name("fixed_subset_50.json").read_bytes())
    ids = manifest["sample_ids"]
    if manifest["dataset_sha256"] != DATASET_SHA256 or len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Invalid fixed50 manifest")
    if len(dataset_ids) != 513 or len(set(dataset_ids)) != 513 or set(ids).difference(dataset_ids):
        raise ValueError("Unexpected sample IDs in the fixed50 dataset")
    return ids


def snapshot_model(size):
    from huggingface_hub import snapshot_download

    return snapshot_download(f"Qwen/Qwen3.5-{size}", revision=REVISIONS[size])


def add_run_options(parser):
    parser.add_argument("--size", choices=REVISIONS, required=True)
    parser.add_argument("--dataset", type=Path, help="Local pinned Parquet (default: Hugging Face)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=24940)
    parser.add_argument("--kv-pages", "--kv-tokens", dest="kv_tokens", type=int,
                        help="KV pages; defaults to 40,960 tokens on the selected GPU")


def rollout_options(args, model):
    from .. import rollout

    dataset = args.dataset
    if dataset is None:
        from huggingface_hub import hf_hub_download

        dataset = hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    pages = args.kv_tokens
    if pages is None:
        import torch

        # Engine._adjust_config promotes the requested page size of 1 to 64 on TRTLLM.
        trtllm = torch.cuda.get_device_capability(0) in ((10, 0), (10, 3), (10, 7))
        pages = 640 if trtllm else 40960
    argv = ["--dataset", str(dataset), "--output", str(args.out), "--model-name", model,
            "--kv-tokens", str(pages), "--distributed-port", str(args.port), "--unrecorded"]
    return rollout.arguments(argv)
