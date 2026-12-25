"""Static QSA geometry for replay. Group selection depends on the layer's hidden states."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from minisgl.training.attention.fa4.plan import FlashAttentionPlan, build_flash_attention_plan
from minisgl.training.trace import Trace

if TYPE_CHECKING:
    from .qsa_cudnn import CuDNNBatches
    from .qsa_indexer import IndexView


class _Crossing(NamedTuple):
    group_id: int
    packed_keys: list[int]
    first_read: int  # First read in the query's view
    owner_read: int  # Read containing the first key of this group


@dataclass(frozen=True)
class CrossingGroups:
    """Complete groups spanning multiple reads, in the RoPE frame of the whole view."""

    query_rows: Tensor  # [C] rows in trace.order
    group_ids: Tensor  # [C] group number within each query's view
    packed_keys: Tensor  # [C, ratio] rows of flash.k_indices, in reading order
    q_positions: Tensor  # [C] for text or [C, 3] for mRoPE
    k_positions: Tensor  # Position of the first token of each group


def _pack_crossings(
    flash: FlashAttentionPlan, groups: list[_Crossing], ratio: int
) -> CrossingGroups:
    device = flash.q_indices.device
    first = torch.tensor([g.first_read for g in groups], dtype=torch.long, device=device)
    owner = torch.tensor([g.owner_read for g in groups], dtype=torch.long, device=device)
    keys = torch.tensor([g.packed_keys for g in groups], dtype=torch.int32, device=device)
    keys = keys.reshape(len(groups), ratio)

    # The first read sees Q in the whole view's frame. Subtracting the owner's
    # local Q gives its RoPE shift even when image spans differ from token counts.
    q_positions = flash.q_positions[first]
    shift = q_positions - flash.q_positions[owner]
    return CrossingGroups(
        query_rows=flash.q_indices[first],
        group_ids=torch.tensor([g.group_id for g in groups], dtype=torch.int32, device=device),
        packed_keys=keys,
        q_positions=q_positions,
        k_positions=flash.k_positions[keys[:, 0]] + shift,
    )


@dataclass(frozen=True)
class QSAReplayPlan:
    """One range per packed FA read, plus explicit keys only for crossing groups.

    For read p, a logical token i in [logical_start[p], logical_end[p]) maps
    to packed key i + key_offset[p]. Its source row is flash.k_indices at that key.
    Groups are numbered from zero in each query's concatenated view.
    """

    flash: FlashAttentionPlan
    compress_ratio: int
    visible_lengths: Tensor  # [queries], including the incomplete tail
    logical_start: Tensor  # [reads], in the same order as flash.q_indices
    logical_end: Tensor
    key_offset: Tensor
    crossings: CrossingGroups
    index_views: tuple[IndexView, ...]

    @cached_property
    def cudnn_batches(self) -> CuDNNBatches:
        """Compile the cuDNN packing schedule only for fragmented traces."""
        from .qsa_cudnn import build_cudnn_batches

        return build_cudnn_batches(self)

    def internal_group_bounds(self) -> tuple[Tensor, Tensor]:
        """Half-open group ranges contained in one read, scored with local Q/K positions."""
        first = (self.logical_start + self.compress_ratio - 1) // self.compress_ratio
        stop = self.logical_end // self.compress_ratio
        return first, torch.maximum(first, stop)


@torch.inference_mode(False)
def build_qsa_replay_plan(trace: Trace, compress_ratio: int = 4) -> QSAReplayPlan:
    """Compile on the prepared trace's device. No scores, top-k or model weights are cached."""
    from .qsa_indexer import build_index_views

    if compress_ratio < 1:
        raise ValueError("compress_ratio must be positive")
    trace._prepare()
    device = trace.input_ids.device
    cache_key = ("qsa", device, compress_ratio)
    cached = trace._attention.get(cache_key)
    if isinstance(cached, QSAReplayPlan):
        return cached

    flash = build_flash_attention_plan(trace, device)
    # FA packs reads by version. Walk them in view order to preserve repetitions
    # and permutations such as [A, B, A] even when the merge order is [A, A, B].
    next_read = {version: packed.first_query for version, packed in flash.versions.items()}
    num_reads = flash.q_indices.numel()
    starts = [0] * num_reads
    ends = [0] * num_reads
    offsets = [0] * num_reads
    lengths: list[int] = []
    crossings: list[_Crossing] = []

    for reads in trace.reads:
        first_read = next_read[reads[0][0]]
        cursor = 0
        pending_owner = first_read
        pending: list[int] = []
        for version, left, right, _ in reads:
            read = next_read[version]
            next_read[version] += 1
            start, end = cursor, cursor + right - left
            offset = flash.versions[version].key_offset + left - start
            starts[read], ends[read], offsets[read] = start, end, offset
            cursor = end

            # Finish a group started earlier. It can span several short reads.
            if pending:
                head = min(right - left, compress_ratio - len(pending))
                pending.extend(range(start + offset, start + offset + head))
                if len(pending) < compress_ratio:
                    continue
                crossings.append(
                    _Crossing(start // compress_ratio, pending, first_read, pending_owner)
                )
                pending = []

            # Skip all interior groups in O(1). A final unfinished group is
            # visible to attention but never scored by the indexer.
            tail = end % compress_ratio
            if tail:
                pending_owner = read
                pending = list(range(end - tail + offset, end + offset))
        lengths.append(cursor)

    packed_crossings = _pack_crossings(flash, crossings, compress_ratio)
    plan = QSAReplayPlan(
        flash=flash,
        compress_ratio=compress_ratio,
        visible_lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        logical_start=torch.tensor(starts, dtype=torch.int32, device=device),
        logical_end=torch.tensor(ends, dtype=torch.int32, device=device),
        key_offset=torch.tensor(offsets, dtype=torch.int32, device=device),
        crossings=packed_crossings,
        index_views=build_index_views(trace, flash, packed_crossings),
    )
    if trace.cache_plans:
        trace._attention[cache_key] = plan
    return plan
