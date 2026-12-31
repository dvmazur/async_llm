"""Qwen4 attention planning and segmented attention over selected pages."""

import math
from dataclasses import dataclass
from itertools import accumulate

import torch

from minisgl.attention import BaseAttnMetadata
from minisgl.shared_cache.attention import SharedCacheAttention

from .qwen4_indexer import rotate
from .qwen4_views import QSAView


@dataclass
class LMHeadMetadata(BaseAttnMetadata):
    last_indices: torch.Tensor

    def get_last_indices(self, bs):
        return self.last_indices[:bs]


class SharedQSAPlanning(SharedCacheAttention):
    """QSA consumes the selected slots directly. Only the LM head needs eager batch metadata."""

    def prepare_prefill_batch(self, specs, graph_buffers=None):
        if graph_buffers is not None:
            return super().prepare_prefill_batch(specs, graph_buffers)
        ends = list(accumulate(spec.num_new for spec in specs))
        return LMHeadMetadata(torch.tensor([end - 1 for end in ends], device=self.device))

    def prepare(self, group, new_page_for_block, new_token_slots, graph_buffers=None):
        if graph_buffers is not None:
            return super().prepare(group, new_page_for_block, new_token_slots, graph_buffers)
        return LMHeadMetadata(torch.arange(group.num_workers, device=self.device))


def prepare_fa3_inputs(positions: torch.Tensor, view: QSAView) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact each segment into a valid prefix without reading counts on host."""
    slots = view.slots
    if len(view.segments) == 1:
        counts = (positions < len(slots)).sum(dim=1, dtype=torch.int32)
        return slots[positions.clamp_max(len(slots) - 1)].int(), counts

    width = min(positions.shape[1], max(s.stop - s.start for s in view.segments))
    cols = torch.arange(width, device=slots.device)
    # Transfer the segment offsets without synchronizing the CUDA stream.
    edges = torch.tensor(
        [0, *(s.stop for s in view.segments)], device="cpu", pin_memory=slots.is_cuda
    )
    edges = edges.to(slots.device, non_blocking=True).expand(len(positions), -1).contiguous()
    boundaries = torch.searchsorted(positions.contiguous(), edges)
    counts = boundaries.diff(dim=1)
    take = boundaries[:, :-1, None] + cols
    logical = positions.gather(1, take.flatten(1).clamp_max_(positions.shape[1] - 1)).view_as(take)
    physical = slots[logical.clamp_max(len(slots) - 1)]
    return physical.int().reshape(-1, width), counts.int().flatten()


def segmented_attention(q, k, v, table, counts, segments, scale):
    if q.is_cuda:
        from flashinfer import merge_states
        from sgl_kernel.flash_attn import flash_attn_with_kvcache, is_fa3_supported

        if is_fa3_supported(q.device):
            out, lse, *_ = flash_attn_with_kvcache(
                q[:, None],
                k.view(-1, 1, *k.shape[1:]),
                v.view(-1, 1, *v.shape[1:]),
                page_table=table,
                cache_seqlens=counts,
                softmax_scale=scale,
                causal=False,
                return_softmax_lse=True,
            )
            out, lse = out[:, 0], lse[:, :, 0] * math.log2(math.e)
        else:
            from flashinfer import BatchDecodeWithPagedKVCacheWrapper

            # Each selected slot is a page of length one.
            lengths = counts.clamp_min(1)
            indptr = torch.cat((counts.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
            indices = table[torch.arange(table.shape[1], device=q.device) < lengths[:, None]]
            workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
            wrapper = BatchDecodeWithPagedKVCacheWrapper(
                workspace, "NHD", use_tensor_cores=True, backend="fa2"
            )
            wrapper.plan(
                indptr,
                indices,
                torch.ones_like(counts),
                q.shape[1],
                k.shape[1],
                q.shape[-1],
                1,
                q_data_type=q.dtype,
                kv_data_type=k.dtype,
                sm_scale=scale,
            )
            out, lse = wrapper.run(q, (k.unsqueeze(1), v.unsqueeze(1)), return_lse=True)
            # Padded or empty segments must not contribute to the merged softmax.
            out = out.masked_fill(counts[:, None, None] == 0, 0)
            lse = lse.masked_fill(counts[:, None] == 0, -torch.inf)

        out = out.view(-1, segments, *q.shape[1:])
        if segments == 1:
            return out[:, 0]
        lse = lse.reshape(-1, segments, q.shape[1])
        return merge_states(out.contiguous(), lse.contiguous())[0]

    # Small CPU models use the same selected pages and group plan.
    keys = k[table.long()].repeat_interleave(q.shape[1] // k.shape[1], dim=2)
    values = v[table.long()].repeat_interleave(q.shape[1] // v.shape[1], dim=2)
    logits = torch.einsum("rhd,rkhd->rhk", q.float(), keys.float()) * scale
    mask = torch.arange(table.shape[1], device=q.device) >= counts[:, None]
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


def attend_views(query, views: list[QSAView], selected, rotary, k, v, scale):
    # Flatten every (query,segment) into one attention request, across all workers.
    queries, tables, lengths = [], [], []
    for view, positions in zip(views, selected, strict=True):
        table, count = prepare_fa3_inputs(positions, view)
        q = query[view.rows]
        queries.append(
            torch.stack([rotate(q, rotary, s.query_positions) for s in view.segments], dim=1)
        )
        tables.append(table)
        lengths.append(count)
    # Pad only the segment axis/metadata; all histories share the original KV storage.
    if len(views) == 1:
        q = queries[0]
        return segmented_attention(q.flatten(0, 1), k, v, tables[0], lengths[0], q.shape[1], scale)
    ns = max(x.shape[1] for x in queries)
    width = max(t.shape[1] for t in tables)
    all_q, all_t, all_n = [], [], []
    for q, t, n in zip(queries, tables, lengths, strict=True):
        r, s, h, d = q.shape
        all_q.append(torch.nn.functional.pad(q, (0, 0, 0, 0, 0, ns - s)).view(-1, h, d))
        all_t.append(
            torch.nn.functional.pad(t.view(r, s, -1), (0, width - t.shape[1], 0, ns - s)).view(
                -1, width
            )
        )
        all_n.append(torch.nn.functional.pad(n.view(r, s), (0, ns - s)).flatten())
    return segmented_attention(
        torch.cat(all_q), k, v, torch.cat(all_t), torch.cat(all_n), ns, scale
    )
