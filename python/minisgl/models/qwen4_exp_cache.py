"""Flash-Next shared-cache views with per-token text and image RoPE coordinates."""
from dataclasses import dataclass

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention, Qwen4ExpTextNGramEmbedding, Qwen4ExpTextPLELayer,
)

from .qwen4_exp_qsa import Segment, Write, attend_views, geometry, rotate, store_groups


@dataclass
class TokenView:
    rows: slice
    slots: torch.Tensor
    # Positions of the current queries in the view's RoPE frame.
    positions: torch.Tensor
    history: torch.Tensor
    segments: tuple = ()
    write: Write | None = None


def attention_key_positions(views, positions):
    if any(view.write.key_origin for view in views):
        return torch.cat([positions[view.rows] + view.write.key_origin for view in views])
    return positions


def build_views(batch, ar, page_table, request_edges=None, *, rope_pool=None, write_pos=None, ratio=4,
                share_key_frame=False):
    """Take a snapshot before the session publishes growth of the write blocks."""
    outputs = batch.out_loc.long()
    sizes = ([req.extend_len for req in batch.reqs] if batch.is_prefill
             else [1] * len(batch.reqs))
    if ar is None:
        if batch.is_mixed:
            sizes = [req.extend_len for req in batch.reqs]
        views = []
        start = 0
        for req, size in zip(batch.reqs, sizes, strict=True):
            slots = page_table[req.table_idx, :req.cached_len + size].long()
            pos = torch.arange(req.cached_len, len(slots), device=slots.device)
            edges = request_edges.setdefault(req.table_idx, {}) if request_edges is not None else {}
            rows = slice(start, start + size)
            write = Write(rows, req.cached_len, edges)
            if rope_pool is not None:
                write.group_positions = rope_pool[slots[max(0, req.cached_len - ratio + 1):]]
                pos = write_pos[rows]
            views.append(TokenView(rows, slots, pos, slots[:req.cached_len],
                                   (Segment(slots, edges),), write))
            start += size
        return views

    writes = dict(zip(ar.write_to, outputs.split(sizes), strict=True))
    if share_key_frame:
        # Establish origins before assembling views: another worker may read
        # a block that receives its first token in this same forward.
        for blocks, writer in zip(ar.cache_structure, ar.write_to, strict=True):
            if writer.num_tokens == 0:
                before = blocks[:blocks.index(writer)] if writer in blocks else ()
                writer.key_rope_origin = sum(block.mrope_span + len(writes.get(block, ()))
                                             for block in before)
    start = 0
    views = []
    for blocks, writer, size in zip(ar.cache_structure, ar.write_to, sizes, strict=True):
        parts, preceding, segments = [], [], []
        rope_offset = 0
        for block in blocks:
            old = block.token_slots_tensor().long()
            segment_slots = torch.cat((old, writes[block])) if block in writes else old
            parts.append(segment_slots)
            segments.append(Segment(segment_slots, block.qsa_edges, rope_offset=rope_offset,
                                    key_origin=block.key_rope_origin if share_key_frame else None))
            rope_offset += block.mrope_span + (len(writes[block]) if block in writes else 0)
            preceding.append(old)
            if block in writes:
                if block is not writer:
                    preceding.append(writes[block])
        length = sum(map(len, parts))
        if writer not in blocks:
            parts.append(writes[writer])
            segments.append(Segment(writes[writer], writer.qsa_edges, writer.mrope_span, True,
                                    key_origin=writer.key_rope_origin if share_key_frame else None))
        slots = torch.cat(parts)
        # SharedCacheAttention rotates a decode query at the last position in
        # its explicit view. An implicit self key has relative distance zero.
        end = length if writer in blocks else max(1, length)
        pos = torch.arange(end - size, end, device=outputs.device)
        history = torch.cat(preceding) if preceding else outputs[:0]
        rows = slice(start, start + size)
        write = Write(rows, writer.num_tokens, writer.qsa_edges,
                      key_origin=writer.key_rope_origin if share_key_frame else 0)
        if rope_pool is not None:
            if batch.is_prefill:
                # Prefill writes the final segment, in its own local frame.
                pos = write_pos[rows] + segments[-1].rope_offset
            else:
                pos = torch.full_like(write_pos[rows], max(0, rope_offset - 1))
            prior = writer.token_slots_tensor()[-(ratio - 1):].long()
            write.group_positions = torch.cat((rope_pool[prior], write_pos[rows]))
        views.append(TokenView(rows, slots, pos, history, tuple(segments), write))
        start += size
    return views


class SharedQSA(Qwen4ExpTextAttention):
    """Paged, block-relative sparse attention. The per-forward geometry is shared by layers."""
    def forward_paged(self, x, rotary, pool, kv_idx, index_keys, out_loc, views, layouts=None, write_pos=None):
        if layouts is None:
            # Direct single-sequence callers can supply just a view and physical slots.
            for view in views:
                if view.write is None:
                    if not hasattr(pool, "single_edges"):
                        pool.single_edges = {}
                    view.segments = (Segment(view.slots, pool.single_edges),)
                    view.write = Write(view.rows, len(view.history), pool.single_edges)
            layouts = [geometry(view, self.indexer.compress_ratio) for view in views]
        k_pool = pool.k_cache(kv_idx).flatten(0, 1)
        v_pool = pool.v_cache(kv_idx).flatten(0, 1)
        shape = (len(x), -1, self.head_dim)
        writes = [view.write for view in views]
        if write_pos is None:
            write_pos = torch.cat([torch.arange(w.old_length, w.old_length + w.rows.stop - w.rows.start,
                                                device=x.device) for w in writes])
        k = self.k_norm(self.k_proj(x).view(shape))
        k_pool.index_copy_(0, out_loc, rotate(k, rotary, write_pos))
        v_pool.index_copy_(0, out_loc, self.v_proj(x).view(shape))
        indexer = self.indexer
        iq, raw = self.indexer.index_qk_proj(x).split(
            (indexer.index_n_heads * indexer.index_head_dim, indexer.index_head_dim), dim=-1)
        iq = indexer.q_layernorm(iq.view(len(x), indexer.index_n_heads, indexer.index_head_dim))
        store_groups(indexer, rotary, raw, out_loc, writes, index_keys, kv_idx)
        query, gate = self.q_proj(x).view(len(x), -1, self.head_dim * 2).chunk(2, -1)
        output = attend_views(indexer, rotary, self.q_norm(query), iq, views, layouts, index_keys,
                              kv_idx, k_pool, v_pool, self.scaling)
        return self.o_proj(output.reshape(len(x), -1) * gate.reshape(len(x), -1).sigmoid())


class ViewNGram(Qwen4ExpTextNGramEmbedding):
    def forward(self, ids, cache):
        views, token_pool, _, _ = cache
        results = []
        for view in views:
            past = token_pool[view.history[-self.context_len:]]
            seq = torch.cat((past[None], ids[:, view.rows]), dim=1)
            results.append(super().forward(seq, None)[:, past.numel():])
        return torch.cat(results, dim=1)


class SharedPLE(Qwen4ExpTextPLELayer):
    def _short_conv(self, states, cache):
        views, _, conv_pool, out_loc = cache
        conv_pool.index_copy_(0, out_loc, states[0])
        result = []
        for view in views:
            prior = conv_pool[view.history[-self.short_conv_state_len:]]
            seq = torch.cat((prior[None], states[:, view.rows]), dim=1)
            result.append(super()._short_conv(seq, None)[:, len(prior):])
        return torch.cat(result, dim=1)
