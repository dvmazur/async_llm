from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from minisgl.utils import Registry, div_even

if TYPE_CHECKING:
    import torch
    from minisgl.models import ModelConfig

from .base import (
    BaseCacheHandle,
    BaseKVCachePool,
    BasePrefixCache,
    MatchResult,
    SizeInfo,
)
from .gdn_pool import GDNStatePool
from .page_allocator import PageAllocator
from .mha_pool import KVCacheLayout, MHAKVCache, PageTensor


class CacheManagerCreator(Protocol):
    def __call__(self, device: torch.device) -> BasePrefixCache: ...


SUPPORTED_CACHE_MANAGER = Registry[CacheManagerCreator]("Cache Manager")


def kvcache_layout(config: ModelConfig, page_size: int, dtype: torch.dtype, tp_size: int,
                   *, hf_config=None) -> KVCacheLayout:
    from minisgl.models.register import resolve_model_class, uses_qwen4_adapter

    heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
    kv = PageTensor((2, config.num_kv_layers), (heads, config.head_dim), dtype)
    architecture = config.architectures[0] if config.architectures else None
    if uses_qwen4_adapter(architecture):
        return resolve_model_class(architecture).kv_cache_layout(config, page_size, kv, hf_config)
    return KVCacheLayout(MHAKVCache, page_size, {"kv": kv})


def create_kvcache_pool(
    model_config: ModelConfig,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *, hf_config=None,
) -> BaseKVCachePool:
    from minisgl.distributed import get_tp_info

    return kvcache_layout(model_config, page_size, dtype, get_tp_info().size, hf_config=hf_config).allocate(num_pages, device)


@SUPPORTED_CACHE_MANAGER.register("naive")
def create_naive_cache(device: torch.device):
    from .naive_cache import NaivePrefixCache

    return NaivePrefixCache(device=device)


@SUPPORTED_CACHE_MANAGER.register("radix")
def create_radix_cache(device: torch.device):
    from .radix_cache import RadixPrefixCache

    return RadixPrefixCache(device=device)


def create_prefix_cache(device: torch.device, type: str) -> BasePrefixCache:
    return SUPPORTED_CACHE_MANAGER[type](device)


__all__ = [
    "create_kvcache_pool",
    "kvcache_layout",
    "create_prefix_cache",
    "BaseKVCachePool",
    "BaseCacheHandle",
    "BasePrefixCache",
    "PageAllocator",
    "GDNStatePool",
    "SizeInfo",
    "MatchResult",
    "SUPPORTED_CACHE_MANAGER",
]
