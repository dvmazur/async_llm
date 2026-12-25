# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from NVIDIA-NeMo/Automodel, commit 293ba111690618cf03d0dabb9b3aef350d59f350,
# nemo_automodel/components/models/qwen3_8_flash_next/fa4_qsa.py.
# MiniSGL uses one packed KV bank, chunks queries and differentiates through LSE.

"""Sparse FA4 on Hopper. A byte mask handles partial tiles in both directions."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch
import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]
from torch import Tensor

from .backend import _flash_device_unsupported_reason

# Block-sparse list geometry for SM90, head dim 256 and pack_gqa=False.
# Classify strips of gcd(80, 64) keys once and combine them for each direction.
_QUERY_ROWS = 128
_FORWARD_KEYS = 80
_BACKWARD_KEYS = 64
_STRIP_KEYS = 16
_FA4_VERSION = "4.0.0b37"


@cache
def _load_fa4() -> tuple[Callable[..., tuple[Tensor, Tensor]], type, Callable[..., Any]]:
    """Load the optional backend lazily. Different releases can change tile geometry."""
    try:
        installed = version("flash-attn-4")
        if installed != _FA4_VERSION:
            raise RuntimeError(
                f"QSA block lists require flash-attn-4=={_FA4_VERSION}, found {installed}"
            )
        cutlass = import_module("cutlass")
        cute = import_module("cutlass.cute")
        interface = import_module("flash_attn.cute.interface")
        utils = import_module("flash_attn.cute.utils")
        sparsity = import_module("flash_attn.cute.block_sparsity")
    except (ImportError, PackageNotFoundError) as exc:
        raise ImportError(
            f"QSA requires flash-attn-4=={_FA4_VERSION} and its CuTe dependencies. "
            "See python/minisgl/training/README.md"
        ) from exc

    @cute.jit  # type: ignore[untyped-decorator]
    def mask_mod(
        batch: Any, head: Any, query_idx: Any, key_idx: Any, seqlen_info: Any, aux_tensors: Any
    ) -> Any:
        # FA4 may call the mask on padded lanes before it checks the tile boundary.
        qi = cutlass.min(query_idx[0], seqlen_info.seqlen_q - 1)
        ki = cutlass.min(key_idx[0], seqlen_info.seqlen_k - 1)
        selected = aux_tensors[0][batch[0], qi, ki] != 0
        valid = (
            selected & (query_idx[0] < seqlen_info.seqlen_q) & (key_idx[0] < seqlen_info.seqlen_k)
        )
        return utils.scalar_to_ssa(valid, cutlass.Boolean)

    return interface.flash_attn_func, sparsity.BlockSparseTensorsTorch, mask_mod


@triton.jit(do_not_specialize=["width"])  # type: ignore[untyped-decorator]
def _scatter_routes(
    routes: tl.tensor,
    membership: tl.tensor,
    width: tl.tensor,
    keys: tl.tensor,
    stride: tl.tensor,
    BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
) -> None:
    """Zero one padded row, then mark every selected physical key."""
    row = tl.program_id(0).to(tl.int64)
    target = membership + row * stride
    for start in range(0, stride, ROW_BLOCK):
        cols = start + tl.arange(0, ROW_BLOCK)
        tl.store(target + cols, tl.zeros((ROW_BLOCK,), tl.uint8), mask=cols < stride)
    tl.debug_barrier()
    lanes = tl.arange(0, 4)
    for start in range(0, width, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        ids = tl.load(routes + row * width + offsets, mask=offsets < width, other=-1)
        # One word store per aligned quartet. Cross-block fragments and tails use bytes.
        groups = tl.reshape(ids, (BLOCK // 4, 4))
        first = tl.sum(tl.where(lanes[None, :] == 0, groups, 0), axis=1)
        consecutive = tl.min((groups == first[:, None] + lanes[None, :]).to(tl.int32), axis=1) == 1
        word = consecutive & (first % 4 == 0) & (first >= 0) & (first + 3 < keys)
        word_target = (target + tl.where(word, first, 0)).to(tl.pointer_type(tl.uint32))
        tl.store(word_target, tl.full((BLOCK // 4,), 0x01010101, tl.uint32), mask=word)
        in_word = tl.reshape(tl.broadcast_to(word[:, None], (BLOCK // 4, 4)), (BLOCK,))
        single = (ids >= 0) & (ids < keys) & ~in_word
        tl.store(target + tl.where(single, ids, 0), tl.full((BLOCK,), 1, tl.uint8), mask=single)


@triton.jit  # type: ignore[untyped-decorator]
def _classify_strips(
    membership: tl.tensor,
    kinds: tl.tensor,
    queries: tl.tensor,
    stride: tl.tensor,
    strips: tl.tensor,
    ROWS: tl.constexpr,
    KEYS: tl.constexpr,
    STRIPS: tl.constexpr,
) -> None:
    """Classify 128x16 strips as absent (0), partial (1) or full (2)."""
    block = tl.program_id(0)
    group = tl.program_id(2) * tl.num_programs(1) + tl.program_id(1)
    rows = block * ROWS + tl.arange(0, ROWS)
    cols = group * (STRIPS * KEYS) + tl.arange(0, STRIPS * KEYS)
    valid = (rows < queries)[:, None] & (cols < stride)[None, :]
    offsets = rows.to(tl.int64)[:, None] * stride + cols[None, :]
    values = tl.load(membership + offsets, mask=valid, other=0).to(tl.int32)
    counts = tl.sum(tl.sum(tl.reshape(values, (ROWS, STRIPS, KEYS)), axis=2), axis=0)
    kind = (counts > 0).to(tl.int8) + (counts == ROWS * KEYS).to(tl.int8)
    ids = group * STRIPS + tl.arange(0, STRIPS)
    tl.store(kinds + block * strips + ids, kind, mask=ids < strips)


@triton.jit  # type: ignore[untyped-decorator]
def _compact_lists(
    kinds: tl.tensor,
    partial_counts: tl.tensor,
    partial_ids: tl.tensor,
    full_counts: tl.tensor,
    full_ids: tl.tensor,
    columns: tl.tensor,
    strips: tl.tensor,
    REVERSE: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """List nonempty tiles by query block in forward and by key block in backward."""
    row = tl.program_id(0)
    output = row.to(tl.int64) * columns
    partial_count = 0
    full_count = 0
    for start in range(0, columns, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        valid = cols < columns
        if REVERSE:
            base = kinds + cols * strips
            first = row * SPAN
        else:
            base = kinds + row * strips
            first = cols * SPAN
        present = tl.zeros((BLOCK,), tl.int1)
        full = valid
        for j in tl.static_range(SPAN):
            strip = first + j
            kind = tl.load(base + strip, mask=valid & (strip < strips), other=0)
            present = present | (kind > 0)
            full = full & (kind == 2)
        partial = present & ~full
        # Append selected columns in order. Fill unused slots from the opposite end.
        partial_prefix = partial_count + tl.cumsum(partial.to(tl.int32), axis=0)
        full_prefix = full_count + tl.cumsum(full.to(tl.int32), axis=0)
        partial_slot = tl.where(partial, partial_prefix - 1, columns - 1 - cols + partial_prefix)
        full_slot = tl.where(full, full_prefix - 1, columns - 1 - cols + full_prefix)
        tl.store(partial_ids + output + partial_slot, tl.where(partial, cols, columns), mask=valid)
        tl.store(full_ids + output + full_slot, tl.where(full, cols, columns), mask=valid)
        partial_count += tl.sum(partial.to(tl.int32), axis=0)
        full_count += tl.sum(full.to(tl.int32), axis=0)
    tl.store(partial_counts + row, partial_count)
    tl.store(full_counts + row, full_count)


def _block_lists(kinds: Tensor, keys: int, *, reverse: bool) -> Any:
    _, block_lists, _ = _load_fa4()
    tile_keys = _BACKWARD_KEYS if reverse else _FORWARD_KEYS
    rows, cols = len(kinds), triton.cdiv(keys, tile_keys)
    if reverse:
        rows, cols = cols, rows
    counts = kinds.new_empty((1, 1, rows), dtype=torch.int32)
    ids = kinds.new_empty((1, 1, rows, cols), dtype=torch.int32)
    full_counts, full_ids = torch.empty_like(counts), torch.empty_like(ids)
    _compact_lists[(rows,)](
        kinds,
        counts,
        ids,
        full_counts,
        full_ids,
        cols,
        kinds.size(1),
        REVERSE=reverse,
        SPAN=tile_keys // _STRIP_KEYS,
        BLOCK=min(4096, triton.next_power_of_2(cols)),
    )
    return block_lists(counts, ids, full_counts, full_ids, block_size=(_QUERY_ROWS, tile_keys))


def _flash_part(
    q: Tensor, k: Tensor, v: Tensor, indices: Tensor, scale: float, stride: int
) -> tuple[Tensor, Tensor]:
    flash, _, mask_mod = _load_fa4()
    queries, width = indices.shape
    storage = indices.new_empty((queries, stride), dtype=torch.uint8)
    _scatter_routes[(queries,)](
        indices,
        storage,
        width,
        len(k),
        stride,
        BLOCK=2048,
        ROW_BLOCK=min(4096, triton.next_power_of_2(stride)),
        num_warps=16,
    )
    strips = triton.cdiv(len(k), _STRIP_KEYS)
    kinds = indices.new_empty((triton.cdiv(queries, _QUERY_ROWS), strips), dtype=torch.int8)
    groups = triton.cdiv(strips, 16)
    # CUDA limits each of grid.y and grid.z to 65535 programs.
    z = triton.cdiv(groups, 65535)
    _classify_strips[(len(kinds), triton.cdiv(groups, z), z)](
        storage,
        kinds,
        queries,
        stride,
        strips,
        ROWS=_QUERY_ROWS,
        KEYS=_STRIP_KEYS,
        STRIPS=16,
        num_warps=8,
    )
    output, lse = flash(
        q[None],
        k[None],
        v[None],
        softmax_scale=scale,
        pack_gqa=False,
        mask_mod=mask_mod,
        aux_tensors=[storage[None, :, : len(k)]],
        block_sparse_tensors=_block_lists(kinds, len(k), reverse=False),
        block_sparse_tensors_bwd=_block_lists(kinds, len(k), reverse=True),
        return_lse=True,
    )
    return output[0], lse[0]


def sparse_attention_parts(
    q: Tensor, k: Tensor, v: Tensor, indices: Tensor, scale: float
) -> tuple[Tensor, Tensor]:
    """Attend over packed KV rows, returning BF16 parts [P,H,D] and FP32 natural LSE [H,P].

    Each indices[p] contains distinct packed keys with -1 padding. Different reads of
    the same key stay in distinct rows until merge. Empty rows return zero and -inf.
    """
    if q.ndim != 3 or q.shape[1:] != (16, 256) or not len(q):
        raise ValueError("QSA requires Q [P,16,256] with P > 0")
    if k.ndim != 3 or k.shape[1:] != (2, 256) or v.shape != k.shape or not len(k):
        raise ValueError("QSA requires K/V [K,2,256] with K > 0")
    if indices.ndim != 2 or len(indices) != len(q) or not 1 <= indices.size(1) <= 2051:
        raise ValueError("QSA requires one row of 1 to 2051 key indices per query")
    if not q.is_cuda or any(t.device != q.device for t in (k, v, indices)):
        raise ValueError("FA4 QSA requires all inputs on one CUDA device")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)) or indices.dtype != torch.int32:
        raise TypeError("FA4 QSA requires BF16 Q/K/V and int32 indices")
    if not all(t.is_contiguous() for t in (q, k, v, indices)):
        raise ValueError("FA4 QSA requires contiguous Q/K/V and indices")
    capability = torch.cuda.get_device_capability(q.device)
    if capability != (9, 0):
        raise ValueError("FA4 QSA replay requires Hopper (SM90)")

    # Round up with at least one padding byte. Limit each mask to 1 GiB so FA4's
    # int32 offsets stay in bounds. Backward retains every mask unless checkpointed.
    stride = (len(k) + 32) // 32 * 32
    limit = min(65536, (1 << 30) // stride)
    if not limit:
        raise ValueError("Packed KV length exceeds FA4 QSA mask indexing capacity")
    with torch.cuda.device(q.device):
        _load_fa4()
        unsupported = _flash_device_unsupported_reason(q.device, capability)
        if unsupported is not None:
            raise ValueError(unsupported)
        if len(q) <= limit:
            return _flash_part(q, k, v, indices, scale, stride)
        pieces = [
            _flash_part(qpart, k, v, ipart, scale, stride)
            for qpart, ipart in zip(q.split(limit), indices.split(limit), strict=True)
        ]
        return torch.cat([y for y, _ in pieces]), torch.cat([z for _, z in pieces], dim=1)
