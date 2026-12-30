"""Qwen4 attention planning and segmented attention over selected pages."""

import math
from dataclasses import dataclass
from itertools import accumulate

import torch

from minisgl.attention import BaseAttnMetadata
from minisgl.shared_cache.attention import SharedCacheAttention

from .qwen4_graph import QSAGraphShape
from .qwen4_indexer import rotate_segments
from .qwen4_views import QSAMetadata


@dataclass
class SharedBatchMetadata(BaseAttnMetadata):
    last_indices: torch.Tensor | None
    graph_buffers: QSAGraphShape | None = None

    def get_last_indices(self, bs):
        return self.last_indices[:bs]


class SharedQSAPlanning(SharedCacheAttention):
    """Carry the selected graph shape and prefill's last-token indices."""

    def prepare_prefill_batch(self, specs, graph_buffers=None):
        ends = list(accumulate(spec.num_new for spec in specs))
        return SharedBatchMetadata(
            torch.tensor([end - 1 for end in ends], device=self.device), graph_buffers
        )

    def prepare(self, group, new_page_for_block, new_token_slots, graph_buffers=None):
        return SharedBatchMetadata(None, graph_buffers)


def prepare_fa3_inputs(
    positions: torch.Tensor | None, metadata: QSAMetadata
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return page rows, query-to-row indices and per-query segment boundaries."""
    # Dense queries share the reader's history. Each sparse query has its own selection.
    slots, readers = metadata.slots, metadata.query_to_worker
    edges = metadata.query_edges
    if positions is None:
        return slots.int(), readers, edges
    logical = positions.clamp_max(slots.size(1) - 1)
    table = slots[readers[:, None], logical]
    owners = torch.arange(len(edges), device=slots.device, dtype=torch.int32)
    return table.int(), owners, torch.searchsorted(positions.contiguous(), edges)


class FA2Plan:
    """One FA2 request per segment, with page size one and fixed buffer addresses."""

    def __init__(self, q, k, width, segments, scale):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        n = len(q)
        self.indptr = torch.arange(n + 1, device=q.device, dtype=torch.int32)
        # Segments partition a query's selected pages. Reserve one dummy per empty segment.
        self.indices = self.indptr.new_zeros(n // segments * width + n)
        self.offsets = torch.arange(len(self.indices), device=q.device, dtype=torch.int32)
        # Without split-KV, the schedule is independent of KV lengths and needs no float
        # scratch. Capture run() directly: FlashInfer 0.6.17's graph mode pads unmasked CTAs.
        self.wrapper = BatchDecodeWithPagedKVCacheWrapper(
            q.new_empty(0, dtype=torch.uint8), "NHD", use_tensor_cores=True, backend="fa2"
        )
        self.wrapper.plan(
            self.indptr,
            self.indices,
            self.indptr.new_ones(n),
            q.size(1),
            k.size(1),
            q.size(2),
            1,
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
            sm_scale=scale,
            disable_split_kv=True,
        )

    def run(self, q, k, v, table, starts, ends, owners):
        counts = ends - starts
        torch.cumsum(counts.clamp_min(1), 0, out=self.indptr[1:])
        # Invert the segment offsets over a fixed range. The unused suffix is never read by FA2.
        rows = torch.searchsorted(self.indptr[1:], self.offsets, right=True).clamp_max_(len(q) - 1)
        cols = self.offsets + (starts - self.indptr[:-1])[rows]
        self.indices.copy_(table[owners[rows], cols.clamp_max(table.size(1) - 1)])
        out, lse = self.wrapper.run(q, (k.unsqueeze(1), v.unsqueeze(1)), return_lse=True)
        empty = counts == 0
        return out.masked_fill(empty[:, None, None], 0), lse.masked_fill(empty[:, None], -torch.inf)


def segmented_attention(
    q, k, v, table, ends, segments, scale, *, cache_batch_idx, cache_leftpad, fa2_plans
):
    # FA3 reads [cache_leftpad, ends) in the selected page-table row.
    if q.is_cuda:
        from flashinfer import merge_states
        from sgl_kernel.flash_attn import flash_attn_with_kvcache, is_fa3_supported

        if is_fa3_supported(q.device):
            # Automatic split-K depends on the padded table width and segment count.
            out, lse, *_ = flash_attn_with_kvcache(
                q[:, None],
                k.view(-1, 1, *k.shape[1:]),
                v.view(-1, 1, *v.shape[1:]),
                page_table=table,
                cache_seqlens=ends,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                return_softmax_lse=True,
                cache_batch_idx=cache_batch_idx,
                cache_leftpad=cache_leftpad,
            )
            out, lse = out[:, 0], lse[:, :, 0] * math.log2(math.e)
        else:
            if len(q) not in fa2_plans:
                fa2_plans[len(q)] = FA2Plan(q, k, table.size(1), segments, scale)
            out, lse = fa2_plans[len(q)].run(q, k, v, table, cache_leftpad, ends, cache_batch_idx)
        out = out.view(-1, segments, *q.shape[1:])
        if segments == 1:
            return out[:, 0]
        lse = lse.reshape(-1, segments, q.shape[1])
        # FlashInfer switches reduction order when segments >= rows. Keep the
        # serial reduction independent of how many empty segments the graph adds.
        rows = len(out)
        if segments >= rows:
            pad = segments + 1 - rows
            out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, 0, 0, pad))
            lse = torch.nn.functional.pad(lse, (0, 0, 0, 0, 0, pad))
        return merge_states(out.contiguous(), lse.contiguous())[0][:rows]

    # CPU reference for small-model attention tests.
    table = table.index_select(0, cache_batch_idx)
    keys = k[table.long()].repeat_interleave(q.shape[1] // k.shape[1], dim=2)
    values = v[table.long()].repeat_interleave(q.shape[1] // v.shape[1], dim=2)
    logits = torch.einsum("rhd,rkhd->rhk", q.float(), keys.float()) * scale
    cols = torch.arange(table.shape[1], device=q.device)
    mask = (cols < cache_leftpad[:, None]) | (cols >= ends[:, None])
    logits = logits.masked_fill(mask[:, None], -torch.inf).view(
        -1, segments, q.shape[1], table.shape[1]
    )
    probs = (
        logits.transpose(1, 2)
        .flatten(2)
        .softmax(-1)
        .view(-1, q.shape[1], segments, table.shape[1])
        .transpose(1, 2)
    )
    return torch.einsum(
        "rshk,rskhd->rhd", probs, values.float().view(-1, segments, *values.shape[1:])
    ).to(q.dtype)


def attend(query, tile: QSAMetadata, positions, rotary, k, v, scale):
    table, idx, bounds = prepare_fa3_inputs(positions, tile)
    q = rotate_segments(query, rotary, tile.query_positions)
    depth = q.size(1)
    return segmented_attention(
        q.flatten(0, 1),
        k,
        v,
        table,
        bounds[:, 1:].flatten().int(),
        depth,
        scale,
        cache_batch_idx=idx.repeat_interleave(depth),
        cache_leftpad=bounds[:, :-1].flatten().int(),
        fa2_plans=tile.fa2_plans,
    )
