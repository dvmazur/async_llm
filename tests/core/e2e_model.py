"""Shared setup for checkpoint-backed tests. Keep engine lifetime in the caller."""

from __future__ import annotations

import os
from functools import cache

import torch

from minisgl.models.config import ModelConfig
from minisgl.utils.hf import cached_load_hf_config, load_tokenizer


@cache
def model_config(model_path: str) -> ModelConfig:
    return ModelConfig.from_hf(cached_load_hf_config(model_path))


def engine_kwargs(model_path: str, **defaults) -> dict:
    return defaults


def build_engine(model_path: str, **overrides):
    # Import CUDA dependencies only when a test requests a real engine.
    from minisgl.distributed import DistributedInfo
    from minisgl.engine import Engine, EngineConfig

    defaults = dict(
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        max_running_req=8,
        cuda_graph_bs=[2, 4],
        cuda_graph_max_bs=4,
        page_size=int(os.environ.get("MINISGL_TEST_PAGE_SIZE", "1")),
        memory_ratio=0.7,
        max_seq_len_override=2048,
    )
    defaults.update(overrides)
    return Engine(EngineConfig(model_path=model_path, **engine_kwargs(model_path, **defaults)))


@cache
def get_tokenizer(model_path: str):
    return load_tokenizer(model_path)


def encode(text: str, model_path: str) -> torch.Tensor:
    return get_tokenizer(model_path).encode(text, return_tensors="pt").view(-1).to(torch.int32)
