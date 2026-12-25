"""Per-layer QSA routing over ordered replay views, independent of the attention backend."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from minisgl.training.mrope import rotate

if TYPE_CHECKING:
    from minisgl.training.attention.fa4.plan import FlashAttentionPlan
    from minisgl.training.attention.qsa import CrossingGroups, QSAReplayPlan
    from minisgl.training.trace import Trace

IndexBackend = Literal["torch", "cudnn"]


class _Indexer(Protocol):
    index_n_heads: int
    index_head_dim: int
    index_kv_heads: int
    token_budget: int
    compress_ratio: int
    index_qk_proj: nn.Module
    q_layernorm: nn.Module
    k_layernorm: nn.Module


class _Read(NamedTuple):
    queries: slice  # packed query rows for this occurrence of a block
    keys: slice  # packed key rows for the longest prefix in this view


@dataclass(frozen=True)
class IndexView:
    """Consecutive queries with a shared prefix and a final read growing by one token."""

    rows: slice
    reads: tuple[_Read, ...]
    length: int  # number of visible tokens on the final row
    crossings: slice  # crossing groups of the final row


def build_index_views(
    trace: Trace, flash: FlashAttentionPlan, crossings: CrossingGroups
) -> tuple[IndexView, ...]:
    """Group consecutive prefixes once, so each layer can pool their keys together."""
    next_read = {v: p.first_query for v, p in flash.versions.items()}
    cross_rows = crossings.query_rows.tolist()
    views: list[IndexView] = []
    start = 0
    while start < len(trace.reads):
        first = trace.reads[start]
        stop = start + 1
        while stop < len(trace.reads):
            row = trace.reads[stop]
            if len(row) != len(first) or row[-1][:2] != first[-1][:2]:
                break
            if row[-1][2] != first[-1][2] + stop - start:
                break
            if any(a[:3] != b[:3] for a, b in zip(row[:-1], first[:-1], strict=True)):
                break
            stop += 1
        # A repeated block contributes several packed reads per query.
        last = trace.reads[stop - 1]
        strides = Counter(v for v, *_ in last)
        reads: list[_Read] = []
        length = 0
        for version, left, right, _ in last:
            q, stride = next_read[version], strides[version]
            k = flash.versions[version].key_offset
            reads.append(
                _Read(slice(q, q + stride * (stop - start), stride), slice(k + left, k + right))
            )
            next_read[version] += 1
            length += right - left
        for version, stride in strides.items():
            next_read[version] += stride * (stop - start - 1)
        cross = slice(bisect_left(cross_rows, stop - 1), bisect_left(cross_rows, stop))
        views.append(IndexView(slice(start, stop), tuple(reads), length, cross))
        start = stop
    return tuple(views)


class _Frame(NamedTuple):
    start: int  # logical group IDs [start, stop)
    stop: int
    queries: slice  # packed local RoPE positions


def _frames(view: IndexView, ratio: int) -> list[_Frame]:
    """Interior groups use their local Q. Crossings share the first read's global Q."""
    result: list[_Frame] = []
    first = view.reads[0]
    offset = first.keys.stop - first.keys.start
    cursor = 0
    for read in view.reads[1:]:
        start = (offset + ratio - 1) // ratio
        offset += read.keys.stop - read.keys.start
        stop = offset // ratio
        if start < stop:
            if cursor < start:
                result.append(_Frame(cursor, start, first.queries))
            result.append(_Frame(start, stop, read.queries))
            cursor = stop
    if cursor < offset // ratio:
        result.append(_Frame(cursor, offset // ratio, first.queries))
    return result


def _cudnn_topk(q: Tensor, keys: Tensor, origin: int, k: int, ratio: int) -> tuple[Tensor, Tensor]:
    """Select within one RoPE frame. origin is measured in tokens relative to that frame."""
    try:
        from cudnn.QSA.selection import qsa_select_forward  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "The cuDNN indexer requires a build exposing cudnn.QSA.selection"
        ) from exc

    ids = torch.full((len(q), k), -1, device=q.device, dtype=torch.int32)
    scores = torch.full_like(ids, -torch.inf, dtype=torch.float32)
    # A crossing group can consume the first few tokens of the growing read.
    skip = max(-origin, 0)
    if origin + len(q) < ratio:
        return ids, scores
    q = q[skip:].bfloat16()
    origin = min(origin + skip, len(keys) * ratio)
    needed = (origin + len(q)) // ratio
    # A fixed prefix has constant visibility. Extend it with zero keys to satisfy
    # cuDNN's causal shape, then discard their IDs. Real scores are nonnegative
    # and deterministic tie-breaking prefers the lower (real) IDs.
    padded = F.pad(keys, (0, 0, 0, needed - len(keys))) if needed > len(keys) else keys

    def candidates(n: int) -> int:
        groups, tail = divmod(n, ratio)
        return ratio * groups * (groups - 1) // 2 + groups * (tail + 1)

    size = candidates(origin + len(q)) - candidates(origin)
    prefix = torch.arange(2, dtype=torch.int32, device=q.device)
    qsa_select_forward(
        q,
        padded[None],
        prefix * len(q),
        q_pos0=torch.full((1,), origin, dtype=torch.int32, device=q.device) if origin else None,
        max_seqlen_q=len(q),
        top_k=k,
        block_size=ratio,
        deterministic=True,
        cand_batch_offsets=prefix.long() * size,
        cand_buffer=torch.empty(size, dtype=torch.float32, device=q.device),
        block_ids_out=ids[skip:],
        scores_out=scores[skip:],
    )
    if needed > len(keys):
        padding = ids >= len(keys)
        scores.masked_fill_(padding, -torch.inf)
        ids.masked_fill_(padding, -1)
    return ids, scores


@torch.no_grad()
def select_qsa_groups(
    indexer: nn.Module,
    x: Tensor,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    *,
    mrope_section: tuple[int, int, int] | None = None,
    backend: IndexBackend = "torch",
) -> Tensor:
    """Return int32 [tokens, budget / ratio] logical group IDs with -1 padding.

    Torch follows MiniSGL's FP32 query rotation and scoring. cuDNN rounds rotated
    queries to BF16, which can change the selected set near the cutoff.
    """
    module = cast(_Indexer, indexer)
    ratio, dim = plan.compress_ratio, module.index_head_dim
    k = module.token_budget // ratio
    if module.compress_ratio != ratio or module.index_kv_heads != 1 or k < 1:
        raise ValueError(
            "QSA needs matching compression, one index key head and a positive group budget"
        )
    if backend not in ("torch", "cudnn"):
        raise ValueError("Unknown QSA indexer backend")
    if (
        x.ndim != 2
        or x.shape[0] != plan.flash.num_queries
        or x.device != plan.visible_lengths.device
    ):
        raise ValueError("Expected [tokens, hidden] inputs on the QSA plan's device")
    groups = torch.arange(k, dtype=torch.int32, device=x.device)
    if all(view.length // ratio <= k for view in plan.index_views):
        return torch.where(groups < plan.visible_lengths[:, None] // ratio, groups, -1)
    query, raw = module.index_qk_proj(x).split((module.index_n_heads * dim, dim), dim=-1)
    query = module.q_layernorm(query.view(len(x), module.index_n_heads, dim)).float()
    if backend == "cudnn" and ratio == 4 and len(plan.index_views) > 8:
        # Packing many short documents amortizes launch overhead. For very long
        # views keep the chunked path below to bound the final FP32 score matrix.
        width = max(v.length for v in plan.index_views) // ratio
        if len(x) * (width + 1) <= 1 << 28:
            from .qsa_cudnn import batched_cudnn_groups

            return batched_cudnn_groups(
                query, raw, module.k_layernorm, plan, inv_freq, mrope_section, k
            )
    selected = torch.empty((len(x), k), dtype=torch.int32, device=x.device)
    flash = plan.flash
    for view in plan.index_views:
        count = view.length // ratio
        visible = plan.visible_lengths[view.rows, None] // ratio
        if count <= k:
            selected[view.rows] = torch.where(groups < visible, groups, -1)
            continue
        indices = torch.cat([flash.k_indices[r.keys] for r in view.reads])[: count * ratio]
        positions = torch.cat([flash.k_positions[r.keys] for r in view.reads])[
            : count * ratio : ratio
        ]
        cross = plan.crossings
        positions[cross.group_ids[view.crossings]] = cross.k_positions[view.crossings]
        pooled = raw[indices].view(count, ratio, dim).float().mean(1).to(raw.dtype)
        keys = rotate(
            module.k_layernorm(pooled)[:, None],
            positions,
            inv_freq,
            mrope_section,
            native_precision=True,
        )[:, 0]
        frames = _frames(view, ratio)
        n = view.rows.stop - view.rows.start
        # Bound the largest score temporary per chunk, including per-head Torch scores.
        columns = count * module.index_n_heads if backend == "torch" else count
        chunk = max(1, (1 << 28) // columns)
        for start in range(0, n, chunk):
            sl = slice(start, min(start + chunk, n))
            candidates: list[Tensor] = []
            logits: list[Tensor] = []
            for frame in frames:
                q = rotate(
                    query[view.rows][sl],
                    flash.q_positions[frame.queries][sl],
                    inv_freq,
                    mrope_section,
                )
                key = keys[frame.start : frame.stop]
                if backend == "cudnn":
                    origin = view.length - n + start - frame.start * ratio
                    ids, scores = _cudnn_topk(q, key, origin, k, ratio)
                    if frame.start:
                        ids = torch.where(ids >= 0, ids + frame.start, -1)
                    candidates.append(ids)
                    logits.append(scores)
                else:
                    with torch.autocast(x.device.type, enabled=False):
                        logits.append((q @ key.float().T).relu_().sum(1) / math.sqrt(dim))
            if backend == "cudnn":
                if len(frames) == 1:
                    ids = candidates[0]
                else:
                    choice = torch.cat(logits, 1).topk(k, dim=1).indices
                    ids = torch.cat(candidates, 1).gather(1, choice)
            else:
                scores = torch.cat(logits, 1)
                scores.masked_fill_(torch.arange(count, device=x.device) >= visible[sl], -torch.inf)
                if view.length % ratio and not hasattr(module, "block_topk"):
                    scores = F.pad(scores, (0, 1), value=-torch.inf)
                ids = scores.topk(k, dim=1).indices.int()
                ids.masked_fill_(ids >= visible[sl], -1)
            selected[view.rows][sl] = ids
    return selected
