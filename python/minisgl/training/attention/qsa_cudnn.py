"""Batch many short replay views with cuDNN's packed QSA selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from minisgl.training.attention.qsa_indexer import _frames
from minisgl.training.mrope import rotate

if TYPE_CHECKING:
    from .qsa import QSAReplayPlan

# The Hopper top-k kernel walks cu_seqlens from the beginning for each query.
# Bound this walk and put the documents with the most queries first.
_MAX_DOCUMENTS = 256


class _Document(NamedTuple):
    queries: range  # Packed FA reads sharing a RoPE frame
    keys: list[int]  # Entries of the pooled key bank in logical group order
    first_group: int
    origin: int  # First query's causal offset in this frame, in tokens


@dataclass(frozen=True)
class _Batch:
    queries: Tensor
    keys: Tensor
    first_group: Tensor
    group_count: Tensor
    cu_q: Tensor
    origins: Tensor
    max_q: int
    offsets: Tensor
    scratch_size: int


@dataclass(frozen=True)
class CuDNNBatches:
    batches: tuple[_Batch, ...]
    crossings: Tensor
    width: int  # Maximum number of complete groups in a view


def _pack(docs: list[_Document], width: int, device: torch.device) -> _Batch:
    """cuDNN accepts packed queries but requires a rectangular key bank."""
    queries: list[int] = []
    starts: list[int] = []
    lengths: list[int] = []
    cu_q, offsets = [0], [0]

    def candidates(n: int) -> int:
        # Sum of floor(i / 4) for i in [1, n], the cuDNN compact score layout.
        groups, tail = divmod(n, 4)
        return 2 * groups * (groups - 1) + groups * (tail + 1)

    for doc in docs:
        size = len(doc.queries)
        queries.extend(doc.queries)
        starts.extend([doc.first_group] * size)
        lengths.extend([len(doc.keys)] * size)
        cu_q.append(len(queries))
        offsets.append(offsets[-1] + candidates(doc.origin + size) - candidates(doc.origin))

    def indices(values: list[int]) -> Tensor:
        return torch.tensor(values, dtype=torch.int32, device=device)

    return _Batch(
        queries=indices(queries),
        keys=torch.tensor(
            [d.keys + [-1] * (width - len(d.keys)) for d in docs], dtype=torch.int32, device=device
        ),
        first_group=indices(starts),
        group_count=indices(lengths),
        cu_q=indices(cu_q),
        origins=indices([d.origin for d in docs]),
        max_q=max(len(d.queries) for d in docs),
        offsets=torch.tensor(offsets, dtype=torch.long, device=device),
        scratch_size=offsets[-1],
    )


def build_cudnn_batches(plan: QSAReplayPlan) -> CuDNNBatches:
    """Treat each local RoPE frame as one document, bucketed by padded key count."""
    device = plan.visible_lengths.device
    buckets: dict[int, list[_Document]] = {}
    cross_ids = plan.crossings.group_ids.tolist()
    crossings: list[int] = []
    for view in plan.index_views:
        # One sliding window per packed key start. Crossing windows follow the
        # interior ones. The longest row contains every group needed by this view.
        bank = [-1] * (view.length // 4)
        offset = 0
        for read in view.reads:
            end = offset + read.keys.stop - read.keys.start
            start = (offset + 3) // 4
            bank[start : end // 4] = range(read.keys.start + (-offset % 4), read.keys.stop - 3, 4)
            offset = end
        for index in range(view.crossings.start, view.crossings.stop):
            bank[cross_ids[index]] = len(plan.flash.k_indices) + len(crossings)
            crossings.append(index)

        n = view.rows.stop - view.rows.start
        for frame in _frames(view, 4):
            keys = bank[frame.start : frame.stop]
            origin = view.length - n - frame.start * 4
            # The first queries can precede this frame. A completed prefix
            # remains fully visible as the final read grows.
            skip = max(-origin, 0)
            origin = min(origin + skip, len(keys) * 4)
            queries = range(frame.queries.start, frame.queries.stop, frame.queries.step)[skip:]
            needed = (origin + len(queries)) // 4
            width = max(64, 1 << (needed - 1).bit_length())
            buckets.setdefault(width, []).append(_Document(queries, keys, frame.start, origin))

    batches: list[_Batch] = []
    for width, docs in buckets.items():
        docs.sort(key=lambda doc: len(doc.queries), reverse=True)
        for start in range(0, len(docs), _MAX_DOCUMENTS):
            batches.append(_pack(docs[start : start + _MAX_DOCUMENTS], width, device))
    return CuDNNBatches(
        batches=tuple(batches),
        crossings=torch.tensor(crossings, device=device, dtype=torch.long),
        width=max(v.length for v in plan.index_views) // 4,
    )


def batched_cudnn_groups(
    query: Tensor,
    raw: Tensor,
    norm: nn.Module,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    section: tuple[int, int, int] | None,
    k: int,
) -> Tensor:
    """Keep local candidates, then select the best k groups across all reads."""
    from cudnn.QSA.selection import qsa_select_forward  # type: ignore[import-untyped]

    if plan.compress_ratio != 4:
        raise ValueError("Packed cuDNN selection requires four-token groups")
    layout, flash = plan.cudnn_batches, plan.flash
    cross = plan.crossings
    # Padding the last three windows preserves the packed-key numbering. No
    # incomplete window is referenced by the document table.
    windows = F.pad(raw[flash.k_indices], (0, 0, 0, 3)).unfold(0, 4, 1)
    sources = flash.k_indices[cross.packed_keys[layout.crossings]]
    pooled = torch.cat((windows.float().mean(-1), raw[sources].float().mean(1)))
    positions = torch.cat((flash.k_positions, cross.k_positions[layout.crossings]))
    keys = rotate(
        norm(pooled.to(raw.dtype))[:, None], positions, inv_freq, section, native_precision=True
    )
    # Zero keys never beat a real key: scores are nonnegative and equal scores
    # prefer the smaller ID. The last row is addressed by -1 padding.
    bank = F.pad(keys[:, 0], (0, 0, 0, 1))
    q = rotate(query[flash.q_indices], flash.q_positions, inv_freq, section).bfloat16()

    # The extra column receives invalid candidates. Valid columns from
    # different frames are disjoint, including repeated reads of a block.
    scores = query.new_full((len(query), layout.width + 1), -torch.inf)
    for batch in layout.batches:
        count = min(k, batch.keys.shape[1])
        ids, values = qsa_select_forward(
            q[batch.queries],
            bank[batch.keys],
            batch.cu_q,
            top_k=count,
            block_size=4,
            q_pos0=batch.origins,
            max_seqlen_q=batch.max_q,
            deterministic=True,
            cand_batch_offsets=batch.offsets,
            cand_buffer=query.new_empty((batch.scratch_size,)),
            block_ids_out=batch.queries.new_empty((len(batch.queries), count)),
            scores_out=query.new_empty((len(batch.queries), count)),
        )
        valid = (ids >= 0) & (ids < batch.group_count[:, None])
        cols = torch.where(valid, ids + batch.first_group[:, None], layout.width)
        rows = flash.q_indices[batch.queries]
        scores[rows[:, None], cols] = values
    selected, ids = scores[:, :-1].topk(k, dim=1)
    return ids.int().masked_fill_(selected == -torch.inf, -1)
