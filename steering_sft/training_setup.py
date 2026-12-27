"""The same frozen sample, model and optimizer for both steering training loops."""

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import (
    DATA_SHA,
    POSITIONS,
    REVISIONS,
    TEACHER_ID,
    TEACHER_REV,
    catalog,
    digest,
    snapshot_model,
)
from minisgl_examples.training.image_steering import pause


@dataclass
class TrainingRun:
    records: list
    model: Any
    processor: Any
    params: dict
    optimizer: Any
    config: dict


def load_manifest(path):
    raw = path.read_bytes()
    m = json.loads(raw)
    if m.get("teacher_model_id") != TEACHER_ID or m.get("teacher_revision") != TEACHER_REV:
        raise ValueError("Unexpected teacher in manifest; rebuild it with prepare for Qwen3.8-27B")
    tasks, fixed = catalog()
    ks = m["positions"]
    selection = m.get("selection", "balanced")
    pause_subset = (
        m.get("protocol") == pause.PROTOCOL
        and selection == "all_successful"
        and bool(ks)
        and ks == sorted(set(ks))
        and set(ks) <= set(POSITIONS[1:])
    )
    if (
        m["dataset_sha256"] != DATA_SHA
        or m["heldout_ids"] != fixed
        or (not pause_subset and tuple(ks) not in (POSITIONS, POSITIONS[1:]))
        or selection not in {"balanced", "all_successful"}
        or (selection == "balanced" and m["per_k"] < 1)
    ):
        raise ValueError("Unexpected manifest / held-out split")
    records = m["records"]
    pairs = {(r["id"], r["k"]) for r in records}
    counts = Counter(r["k"] for r in records)
    if selection == "balanced":
        valid_counts = counts == dict.fromkeys(ks, m["per_k"])
    else:
        declared = {int(k): v for k, v in m["selected_by_k"].items()}
        valid_counts = m["per_k"] is None and set(counts) == set(ks) and counts == declared
    if (
        len(pairs) != len(records)
        or not valid_counts
        or any(
            r["id"] in fixed or not 0 <= r["idx"] < len(tasks) or r["id"] != tasks[r["idx"]]["id"]
            for r in records
        )
    ):
        raise ValueError("Invalid training split or inconsistent K counts")
    return digest(raw), records


def replay_options(args):
    return {
        "query_chunk_size": args.query_chunk,
        "gdn_read_backend": getattr(args, "gdn_read_backend", "torch"),
        "gdn_read_mode": getattr(args, "gdn_read_mode", "expanded"),
        "attention_backend": getattr(args, "attention_backend", "auto"),
    }


def configure_training(model, rank, lr):
    import torch
    from lora import attach

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = attach(model, rank)
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0)
    return params, optimizer


def setup_training(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    fingerprint, records = load_manifest(args.manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an allocated CUDA GPU")
    torch.cuda.set_per_process_memory_fraction(getattr(args, "gpu_memory_fraction", 1.0))
    random.Random(args.seed).shuffle(records)
    torch.manual_seed(args.seed)
    base = snapshot_model(args.size)
    processor = AutoProcessor.from_pretrained(base)
    teacher = AutoTokenizer.from_pretrained(
        args.teacher_tokenizer or snapshot_model("27B", tokenizer_only=True)
    )
    student = processor.tokenizer
    if (
        json.loads(student.backend_tokenizer.to_str())
        != json.loads(teacher.backend_tokenizer.to_str())
        or student.all_special_ids != teacher.all_special_ids
    ):
        raise ValueError("Teacher and student tokenizers differ")
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16).to("cuda")
    params, optimizer = configure_training(model, args.rank, args.lr)
    config = {
        "manifest_sha256": fingerprint,
        "size": args.size,
        "revision": REVISIONS[args.size],
        "rank": args.rank,
        "alpha": 2 * args.rank,
        "lr": args.lr,
        "accum": args.accum,
        "seed": args.seed,
        "total": len(records),
        "torch_version": str(torch.__version__),
        "loss_normalization": "trace",
        "loss_chunk_size": args.logit_chunk,
        "replay_options": replay_options(args),
        "activation_offload": getattr(args, "activation_offload", False),
        "version": 2,
    }
    return TrainingRun(records, model, processor, params, optimizer, config)


def training_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--size", choices=REVISIONS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-tokenizer", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--logit-chunk", type=int, default=32)
    parser.add_argument("--gpu-memory-fraction", type=float, default=1.0)
    parser.add_argument("--gdn-read-backend", choices=("torch", "triton"), default="torch")
    parser.add_argument("--gdn-read-mode", choices=("expanded", "factorized"), default="expanded")
    parser.add_argument(
        "--attention-backend", choices=("auto", "torch", "torch_optimized", "fa4"), default="auto"
    )
    return parser


def validate_training_args(parser, args):
    if (
        min(args.rank, args.accum, args.query_chunk, args.logit_chunk) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or not 0 < getattr(args, "gpu_memory_fraction", 1.0) <= 1
    ):
        parser.error("Sizes and learning rate must be positive")
