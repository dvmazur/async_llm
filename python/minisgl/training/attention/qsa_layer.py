"""Replay one Qwen4 indexed-attention sublayer on a prepared async trace."""

from __future__ import annotations

from typing import Protocol, cast

import torch
import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from minisgl.training.attention.fa4.merge import merge_attention_parts
from minisgl.training.attention.fa4.qsa import sparse_attention_parts
from minisgl.training.attention.qsa import QSAReplayPlan
from minisgl.training.attention.qsa_indexer import IndexBackend, select_qsa_groups
from minisgl.training.mrope import rotate


class _Attention(Protocol):
    head_dim: int
    scaling: float
    indexer: nn.Module
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    q_norm: nn.Module
    k_norm: nn.Module
    o_proj: nn.Module


@triton.jit  # type: ignore[untyped-decorator]
def _partition(
    Groups: tl.tensor,
    Queries: tl.tensor,
    Starts: tl.tensor,
    Ends: tl.tensor,
    Offsets: tl.tensor,
    Lengths: tl.tensor,
    Indices: tl.tensor,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    read = tl.program_id(0)
    query = tl.load(Queries + read)
    start = tl.load(Starts + read)
    end = tl.load(Ends + read)
    shift = tl.load(Offsets + read)
    length = tl.load(Lengths + query)
    col = tl.arange(0, BLOCK)
    group = tl.load(Groups + query * K + col // 4, col < 4 * K, other=-1)
    # Sorted groups have -1 padding on the left. Append the incomplete group.
    pos = tl.where(col < 4 * K, group * 4 + col % 4, length // 4 * 4 + col - 4 * K)
    valid = (start <= pos) & (pos < end)
    # The read's positions are contiguous in this ordered list. Rotate its first
    # entry to column zero and fill the remaining columns with -1.
    width: tl.constexpr = 4 * K + 3
    before = tl.sum(((col < width) & (pos < start)).to(tl.int32), 0)
    dest = tl.where(col >= before, col - before, col + width - before)
    tl.store(
        Indices + read.to(tl.int64) * width + dest, tl.where(valid, pos + shift, -1), col < width
    )


def pack_qsa_indices(groups: Tensor, plan: QSAReplayPlan) -> Tensor:
    """Expand unique group IDs and the visible tail into one sorted K list per read.

    A group can span several blocks. Each read gets only its own slice, including
    repeated occurrences of a block in different reads. Padding is -1 on the right.
    """
    if plan.compress_ratio != 4:
        raise ValueError("Qwen4 replay requires four-token groups")
    if groups.ndim != 2 or len(groups) != plan.flash.num_queries or not 1 <= groups.size(1) <= 512:
        raise ValueError("Expected [tokens, capacity] with capacity between 1 and 512")
    if groups.dtype != torch.int32 or groups.device != plan.visible_lengths.device:
        raise ValueError("Expected int32 groups on the replay device")
    k = groups.size(1)
    width = k * 4 + 3
    if groups.is_cuda:
        indices = groups.new_empty((len(plan.flash.q_indices), width))
        with torch.cuda.device(groups.device):
            _partition[(len(indices),)](
                groups.sort(dim=1).values.contiguous(),
                plan.flash.q_indices,
                plan.logical_start,
                plan.logical_end,
                plan.key_offset,
                plan.visible_lengths,
                indices,
                k,
                triton.next_power_of_2(width),
            )
        return indices

    # CPU reference for inspecting traces without the optional CUDA runtime.
    full = (groups[..., None] * 4 + torch.arange(4, dtype=torch.int32)).flatten(1)
    tail = plan.visible_lengths[:, None] // 4 * 4 + torch.arange(3, dtype=torch.int32)
    positions = torch.cat((full, tail), dim=1)[plan.flash.q_indices]
    keep = (plan.logical_start[:, None] <= positions) & (positions < plan.logical_end[:, None])
    padding = torch.iinfo(torch.int32).max
    keys = torch.where(keep, positions + plan.key_offset[:, None], padding).sort(dim=1).values
    return keys.masked_fill_(keys == padding, -1)


def qsa_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    groups: Tensor,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    scale: float,
    mrope_section: tuple[int, int, int] | None = None,
) -> Tensor:
    """Apply local RoPE, attend to the selected keys and merge all reads per query."""
    flash = plan.flash
    indices = pack_qsa_indices(groups, plan)
    packed_q = rotate(
        q[flash.q_indices], flash.q_positions, inv_freq, mrope_section, native_precision=True
    )
    packed_k = rotate(
        k[flash.k_indices], flash.k_positions, inv_freq, mrope_section, native_precision=True
    )
    parts, lse = sparse_attention_parts(packed_q, packed_k, v[flash.k_indices], indices, scale)
    if len(parts) == flash.num_queries:
        # A single read per query needs no differentiable normalization.
        return parts if len(flash.versions) == 1 else parts[flash.merge_indices]
    return cast(Tensor, merge_attention_parts(parts, lse, flash.merge_indptr, flash.merge_indices))


def replay_qsa(
    layer: nn.Module,
    x: Tensor,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    *,
    groups: Tensor | None = None,
    mrope_section: tuple[int, int, int] | None = None,
    index_backend: IndexBackend = "cudnn",
    checkpointing: bool = False,
) -> Tensor:
    """Run a Qwen4 self_attn on [tokens, hidden] in trace.order, including the output gate.

    The frozen indexer runs once per call, outside the optional checkpoint.
    Pass fixed groups to replay a specific selection. No routes live on the trace.
    """
    attn = cast(_Attention, layer)
    if x.ndim != 2 or len(x) != plan.flash.num_queries or x.device != plan.visible_lengths.device:
        raise ValueError("Expected [tokens, hidden] input on the replay device")
    if layer.training and getattr(layer, "attention_dropout", False):
        raise ValueError("QSA replay requires zero attention dropout")
    if groups is None:
        groups = select_qsa_groups(
            attn.indexer, x, plan, inv_freq, mrope_section=mrope_section, backend=index_backend
        )
    if checkpointing and torch.is_grad_enabled():
        return cast(
            Tensor,
            checkpoint(
                _project_and_attend,
                attn,
                x,
                plan,
                inv_freq,
                groups,
                mrope_section,
                use_reentrant=False,
            ),
        )
    return _project_and_attend(attn, x, plan, inv_freq, groups, mrope_section)


def _project_and_attend(
    attn: _Attention,
    x: Tensor,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    groups: Tensor,
    mrope_section: tuple[int, int, int] | None,
) -> Tensor:
    d = attn.head_dim
    query, gate = attn.q_proj(x).view(len(x), -1, 2 * d).chunk(2, dim=-1)
    q = attn.q_norm(query)
    k = attn.k_norm(attn.k_proj(x).view(len(x), -1, d))
    v = attn.v_proj(x).view_as(k)
    out = qsa_attention(q, k, v, groups, plan, inv_freq, attn.scaling, mrope_section)
    return cast(Tensor, attn.o_proj((out * gate.sigmoid()).flatten(1)))
