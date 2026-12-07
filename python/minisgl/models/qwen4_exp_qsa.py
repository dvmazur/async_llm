"""Paged four-alignment QSA. All token-dependent choices stay on the device."""
from dataclasses import dataclass
import math

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb


@dataclass
class Segment:
    slots: torch.Tensor
    edges: dict
    # A write outside the read view contributes just its new token.
    local_start: int = 0
    implicit_self: bool = False
    rope_offset: int | None = None
    key_origin: int | None = None


@dataclass
class Write:
    rows: slice
    old_length: int
    edges: dict
    group_positions: torch.Tensor | None = None
    key_origin: int = 0


@dataclass
class Span:
    segment: Segment
    start: int
    group_start: int
    end_slots: torch.Tensor
    query_positions: torch.Tensor


@dataclass
class Geometry:
    spans: list[Span]
    # Each crossing has at most ratio small pieces; the indices address
    # only the first/last ratio-1 raw keys retained for the owning block.
    crossings: list
    cross_ids: torch.Tensor
    cross_positions: torch.Tensor
    visible: torch.Tensor
    n_groups: int
    boundaries: torch.Tensor
    attention_positions: list[torch.Tensor]
    common_key_frame: bool


def geometry(view, ratio, rope_pool=None):
    device = view.slots.device
    spans, crossings, ids, positions = [], [], [], []
    pending = []
    cross_slots, cross_offsets = [], []
    offset = 0
    for seg in view.segments:
        length = len(seg.slots)
        if not length:
            continue
        head = min(-offset % ratio, length)
        if head:
            # An implicit self slot can be many tokens into the write block.
            part = ("tail", -1, None) if seg.implicit_self else ("head", 0, head)
            pending.append((seg.edges, *part))
            if (offset + head) % ratio == 0:
                crossings.append(pending)
                group = offset // ratio
                ids.append(group)
                positions.append(group * ratio)
                pending = []
        ng = (length - head) // ratio
        ends = seg.slots[head + ratio - 1:head + ng * ratio:ratio]
        rope_offset = offset if seg.rope_offset is None else seg.rope_offset
        query_positions = (torch.full_like(view.positions, seg.local_start) if seg.implicit_self
                           else view.positions - rope_offset)
        spans.append(Span(seg, offset, (offset + head) // ratio, ends, query_positions))
        tail = length - head - ng * ratio
        if tail:
            if rope_pool is not None:
                cross_slots.append(seg.slots[-tail])
                cross_offsets.append(rope_offset)
            pending.append((seg.edges, "tail", -tail, None))
        offset += length
    visible = torch.arange(offset - len(view.positions) + 1, offset + 1, device=device)
    bounds = torch.tensor([s.start for s in spans] + [offset], dtype=torch.long, device=device)
    cross_pos = torch.tensor(positions, dtype=torch.long, device=device)
    if rope_pool is not None and crossings:
        # A trailing incomplete group has no score yet. Crossings preceding
        # it use the actual first patch coordinates in the complete view.
        count = len(crossings)
        local = rope_pool[torch.stack(cross_slots[:count])]
        cross_pos = local + local.new_tensor(cross_offsets[:count])[:, None]
    # The indexer always uses block-local keys. Attention keys can already
    # share a frame, even when their physical pages belong to different blocks.
    common_frame = all(not s.segment.implicit_self and s.segment.key_origin is not None
                       and s.segment.key_origin == s.segment.rope_offset for s in spans)
    attention_positions = ([view.positions] if common_frame else
                           [s.query_positions + s.segment.key_origin if s.segment.key_origin
                            else s.query_positions for s in spans])
    return Geometry(spans, crossings, torch.tensor(ids, dtype=torch.long, device=device),
                    cross_pos, visible, offset // ratio, bounds, attention_positions, common_frame)


def rotate(x, rotary, positions):
    axes = positions[None, None] if positions.ndim == 1 else positions.T[:, None]
    cos, sin = rotary(x, axes)
    return apply_rotary_pos_emb(x[None], cos=cos, sin=sin, unsqueeze_dim=2)[0]


def group_keys(indexer, rotary, raw_groups, positions):
    pooled = raw_groups.float().mean(dim=1).to(raw_groups.dtype)
    return rotate(indexer.k_layernorm(pooled)[:, None], rotary, positions)[:, 0]


def store_groups(indexer, rotary, raw, slots, writes, group_pool, layer):
    ratio = indexer.compress_ratio
    for w in writes:
        new = raw[w.rows]
        old = w.old_length
        keep = ratio - 1
        if old:
            first, tail = w.edges[layer]
            window = torch.cat((tail, new))
            if old < keep:
                first = window[:keep].clone()
        else:
            window = new
            first = new[:keep].clone()
        w.edges[layer] = (first, window[-keep:].clone())
        if len(window) >= ratio:
            windows = window.unfold(0, ratio, 1).transpose(1, 2)
            lo = max(0, old - keep)
            pos = (torch.arange(lo, lo + len(windows), device=raw.device)
                   if w.group_positions is None else w.group_positions[:len(windows)])
            keys = group_keys(indexer, rotary, windows, pos)
            # The sliding window ending in position t is stored in t's slot.
            group_pool.index_copy_(0, slots[w.rows][-len(keys):], keys)


def score_groups(indexer, rotary, query, view, layout, group_pool, layer, gathered=None):
    scores = torch.empty(len(query), layout.n_groups, device=query.device, dtype=torch.float32)
    # Score each group in its block's RoPE frame. Rounding the rotated query
    # to BF16 before the FP32 dot product can change the winning groups.
    query = query.float()

    def dot(q, keys):
        return (q @ keys.float().T).relu_().sum(1) / math.sqrt(indexer.index_head_dim)

    for span in layout.spans:
        if len(span.end_slots):
            # Several workers may share the same quartet row. Its storage is immutable
            # for the duration of this layer after all current writes are published.
            segment = span.segment
            row_id = (id(segment.edges), len(segment.slots), span.start % indexer.compress_ratio)
            keys = None if gathered is None else gathered.get(row_id)
            if keys is None:
                keys = group_pool.index_select(0, span.end_slots)
                if gathered is not None:
                    gathered[row_id] = keys
            q = rotate(query, rotary, span.query_positions)
            start = span.group_start
            scores[:, start:start + len(keys)] = dot(q, keys)
    if layout.crossings:
        raw = torch.stack([torch.cat([
            edges[layer][0 if side == "head" else 1][lo:hi] for edges, side, lo, hi in pieces
        ]) for pieces in layout.crossings])
        keys = group_keys(indexer, rotary, raw, layout.cross_positions)
        scores.index_copy_(1, layout.cross_ids, dot(rotate(query, rotary, view.positions), keys))
    return scores


def selected_positions(indexer, rotary, query, view, layout, group_pool, layer, gathered=None):
    ratio = indexer.compress_ratio
    device = view.slots.device
    block_topk = indexer.token_budget // ratio
    if layout.n_groups <= block_topk:
        pos = torch.arange(len(view.slots), device=device)[None].expand(len(query), -1)
        return pos.masked_fill(pos >= layout.visible[:, None], len(view.slots))
    scores = score_groups(indexer, rotary, query, view, layout, group_pool, layer, gathered)
    complete = layout.visible[:, None] // ratio
    scores.masked_fill_(torch.arange(layout.n_groups, device=device) >= complete, -torch.inf)
    # HF's cumulative-mask indexer includes the incomplete group as a masked
    # candidate. topk's tie order depends on the length of this dimension.
    if len(view.slots) % ratio and not hasattr(indexer, "block_topk"):
        scores = torch.nn.functional.pad(scores, (0, 1), value=-torch.inf)
    groups = scores.topk(block_topk, dim=-1).indices
    offsets = torch.arange(ratio, device=device)
    tokens = (groups[:, :, None] * ratio + offsets).flatten(1)
    tail = complete * ratio + offsets[:-1]
    # Future complete groups returned by topk on early prefill rows must not
    # duplicate the partial tail of that same row.
    tokens.masked_fill_(tokens >= complete * ratio, len(view.slots))
    tail.masked_fill_(tail >= layout.visible[:, None], len(view.slots))
    return torch.cat((tokens, tail), dim=1).sort(dim=1).values


def segment_table(positions, layout, slots):
    """Compact each segment into a valid prefix without reading counts on host."""
    width = min(positions.shape[1], max(len(span.segment.slots) for span in layout.spans))
    cols = torch.arange(width, device=slots.device)
    edges = layout.boundaries.expand(len(positions), -1).contiguous()
    boundaries = torch.searchsorted(positions.contiguous(), edges)
    counts = boundaries.diff(dim=1)
    take = boundaries[:, :-1, None] + cols
    logical = positions.gather(1, take.flatten(1).clamp_max_(positions.shape[1]-1)).view_as(take)
    physical = slots[logical.clamp_max(len(slots)-1)]
    return physical.int().reshape(-1, width), counts.int().flatten()


def segmented_attention(q, k, v, table, counts, segments, scale):
    if q.is_cuda:
        from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache
        from flashinfer import merge_states

        out, lse, *_ = flash_attn_with_kvcache(
            q[:, None], k.view(-1, 1, *k.shape[1:]), v.view(-1, 1, *v.shape[1:]),
            page_table=table, cache_seqlens=counts, softmax_scale=scale,
            causal=False, return_softmax_lse=True)
        out = out[:, 0].view(-1, segments, *q.shape[1:])
        if segments == 1:
            return out[:, 0]
        lse = lse[:, :, 0].reshape(-1, segments, q.shape[1]) * math.log2(math.e)
        return merge_states(out.contiguous(), lse.contiguous())[0]

    # Small CPU models use the same selected pages and group plan.
    keys = k[table.long()].repeat_interleave(q.shape[1] // k.shape[1], dim=2)
    values = v[table.long()].repeat_interleave(q.shape[1] // v.shape[1], dim=2)
    logits = torch.einsum("rhd,rkhd->rhk", q.float(), keys.float()) * scale
    mask = torch.arange(table.shape[1], device=q.device) >= counts[:, None]
    logits = logits.masked_fill(mask[:, None], -torch.inf).view(-1, segments, q.shape[1], table.shape[1])
    probs = logits.transpose(1, 2).flatten(2).softmax(-1).view(
        -1, q.shape[1], segments, table.shape[1]).transpose(1, 2)
    return torch.einsum("rshk,rskhd->rhd", probs, values.float().view(
        -1, segments, *values.shape[1:])).to(q.dtype)


def attend_views(indexer, rotary, query, iq, views, layouts, group_pool, layer, k, v, scale):
    # Flatten every (query,segment) into one FA3 request, across all workers.
    queries, tables, lengths = [], [], []
    gathered = {}
    for view, layout in zip(views, layouts, strict=True):
        pos = selected_positions(indexer, rotary, iq[view.rows], view, layout, group_pool, layer, gathered)
        if layout.common_key_frame:
            table = view.slots[pos.clamp_max(len(view.slots) - 1)].int()
            count = (pos < len(view.slots)).sum(-1, dtype=torch.int32)
        else:
            table, count = segment_table(pos, layout, view.slots)
        q = query[view.rows]
        queries.append(torch.stack([rotate(q, rotary, p) for p in layout.attention_positions], dim=1))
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
        all_q.append(torch.nn.functional.pad(q, (0, 0, 0, 0, 0, ns-s)).view(-1, h, d))
        all_t.append(torch.nn.functional.pad(t.view(r, s, -1), (0, width-t.shape[1], 0, ns-s)).view(-1, width))
        all_n.append(torch.nn.functional.pad(n.view(r, s), (0, ns-s)).flatten())
    return segmented_attention(torch.cat(all_q), k, v, torch.cat(all_t), torch.cat(all_n), ns, scale)
