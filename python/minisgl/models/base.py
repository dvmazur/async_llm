from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.kvcache.mha_pool import KVCacheLayout, MHAKVCache, PageTensor
from minisgl.layers import BaseOP
from minisgl.utils import div_even

if TYPE_CHECKING:
    import torch

    from .config import ModelConfig


class BaseLLMModel(ABC, BaseOP):
    @staticmethod
    def kv_cache_layout(
        config: ModelConfig, page_size: int, dtype: torch.dtype, tp_size: int
    ) -> KVCacheLayout:
        heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        kv = PageTensor((2, config.num_kv_layers), (heads, config.head_dim), dtype)
        return KVCacheLayout(MHAKVCache, page_size, {"kv": kv})

    @abstractmethod
    def forward(self) -> torch.Tensor: ...
