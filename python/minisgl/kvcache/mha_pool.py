from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch

from .base import BaseKVCachePool


@dataclass(frozen=True)
class PageTensor:
    """A tensor with its page and token axes between leading and trailing axes."""
    leading: tuple[int, ...]
    trailing: tuple[int, ...]
    dtype: torch.dtype

    def allocate(self, pages, page_size, device):
        return torch.empty((*self.leading, pages, page_size, *self.trailing),
                           dtype=self.dtype, device=device)

    def bytes_per_slot(self):
        return prod(self.leading) * prod(self.trailing) * self.dtype.itemsize


@dataclass(frozen=True)
class KVCacheLayout:
    pool_type: type[MHAKVCache]
    page_size: int
    tensors: dict[str | int, PageTensor]

    @property
    def bytes_per_page(self):
        return self.page_size * sum(tensor.bytes_per_slot() for tensor in self.tensors.values())

    def allocate(self, num_pages, device):
        buffers = {name: spec.allocate(num_pages, self.page_size, device)
                   for name, spec in self.tensors.items()}
        return self.pool_type(buffers)


class MHAKVCache(BaseKVCachePool):
    def __init__(self, buffers):
        self._kv_buffer = buffers["kv"]
        _, num_layers, num_pages, page_size, local_kv_heads, head_dim = self._kv_buffer.shape
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = self._kv_buffer.device
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)

    def copy_slots(self, source: torch.Tensor, destination: torch.Tensor) -> None:
        for layers in (self._k_buffer, self._v_buffer):
            for layer in layers.unbind(0):
                slots = layer.view(self._storage_shape)
                slots.index_copy_(0, destination, slots.index_select(0, source))

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from minisgl.kernel import store_cache

        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
