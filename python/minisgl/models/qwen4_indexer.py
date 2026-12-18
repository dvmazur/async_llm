"""QSA group scoring and causal selection in logical token order."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.layers import BaseOP, LinearReplicated
from minisgl.utils import div_ceil

from .qwen4_config import Qwen4Config
from .qwen4_residual import Qwen4RMSNorm
from .qwen4_views import QSAMetadata, QSAView


# Ported from apply_rotary_pos_emb in Transformers 5.26.0. Rotate in each block's local frame.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L877-L912
def rotate(x, rotary, positions):
    axes = positions[None, None] if positions.ndim == 1 else positions.T[:, None]
    cos, sin = rotary(x, axes)
    dim = cos.shape[-1]
    rotated, tail = x[..., :dim], x[..., dim:]
    left, right = rotated.chunk(2, dim=-1)
    rotated = rotated * cos[0, :, None] + torch.cat((-right, left), dim=-1) * sin[0, :, None]
    return torch.cat((rotated, tail), dim=-1)


# Adapted from Qwen4ExpTextQSAIndexer in Transformers 5.26.0. Compression and selection use the paged views.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L915-L982
class Qwen4QSAIndexer(BaseOP):
    def __init__(self, config: Qwen4Config, kv_idx: int):
        self.kv_idx = kv_idx
        if config.indexer_kv_heads != 1:
            raise ValueError("Qwen4 QSA expects one index key per token")
        self.index_n_heads = config.indexer_n_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.index_qk_proj = LinearReplicated(
            config.hidden_size, (self.index_n_heads + 1) * self.index_head_dim, has_bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, config.rms_norm_eps)

    def project(self, hidden_states: torch.Tensor):
        qk = self.index_qk_proj.forward(hidden_states)
        q, k = qk.split((self.index_n_heads * self.index_head_dim, self.index_head_dim), dim=-1)
        # Raw keys must be averaged before normalization, including groups spanning blocks.
        return self.q_layernorm.forward(q.view(-1, self.index_n_heads, self.index_head_dim)), k

    def forward(
        self, hidden_states: torch.Tensor, metadata: QSAMetadata, pool: QSAPool
    ) -> Iterator[torch.Tensor]:
        query, raw = self.project(hidden_states)
        # Another worker may read the last writer in this same decode step.
        pool.store_index_keys(self.kv_idx, metadata.write_slots, metadata.index_write_windows, raw)

        # Stream large prefill selections after publishing the entire batch.
        return (self.select_positions(query[view.rows], view, pool) for view in metadata.views)

    def group_keys(self, raw_groups, positions, rotary):
        pooled = raw_groups.float().mean(dim=1).to(raw_groups.dtype)
        return rotate(self.k_layernorm.forward(pooled)[:, None], rotary, positions)[:, 0]

    @staticmethod
    def shift_window_keys(keys, offset, rotary):
        """Move cached keys into the merged block's RoPE frame."""
        delta = torch.full((len(keys),), offset, dtype=torch.long, device=keys.device)
        return rotate(keys.float()[:, None], rotary, delta)[:, 0].to(keys.dtype)

    def score_groups(self, query, view: QSAView, pool: QSAPool):
        ratio = self.compress_ratio
        scores = torch.empty(len(query), len(view.slots) // ratio, device=query.device, dtype=torch.float32)
        # Dangerous! HF casts Q to FP32 after RoPE. Casting before rotation here
        # can change which groups win near the top-k cutoff.
        query = query.float()

        # Score each complete group in the local RoPE frame of its first token.
        groups = view.slots.unfold(0, ratio, ratio)
        windows = pool.index_window_keys[self.kv_idx]
        for segment in view.segments:
            start = div_ceil(segment.start, ratio)
            stop = min(div_ceil(segment.stop, ratio), len(groups))
            if start >= stop:
                continue
            keys = windows.index_select(0, groups[start:stop, -1])
            # Only the last group can span blocks. Its cached window belongs to a different history.
            if stop * ratio > segment.stop:
                slots = groups[stop - 1:stop]
                raw = pool.raw_index_keys[self.kv_idx, slots]
                keys[-1:] = self.group_keys(raw, pool.rope_positions[slots[:, 0]], pool.rotary)
            q = rotate(query, pool.rotary, segment.query_positions)
            scores[:, start:stop] = (q @ keys.float().T).relu_().sum(1) / math.sqrt(self.index_head_dim)
        return scores

    # Adapted from select_compression_indices in Transformers 5.26.0.
    # https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L805-L867
    def select_positions(self, query, view: QSAView, pool: QSAPool):
        """Sorted positions in view.slots, padded with len(view.slots)."""
        ratio = self.compress_ratio
        device = view.slots.device
        end = len(view.slots)
        visible = torch.arange(end - len(query) + 1, end + 1, device=device)[:, None]
        n_groups = end // ratio
        block_topk = self.token_budget // ratio
        if n_groups <= block_topk:
            pos = torch.arange(end, device=device)[None].expand(len(query), -1)
            return pos.masked_fill(pos >= visible, end)
        scores = self.score_groups(query, view, pool)
        complete = visible // ratio
        scores.masked_fill_(torch.arange(n_groups, device=device) >= complete, -torch.inf)
        # HF's cumulative-mask indexer includes the incomplete group as a masked
        # candidate. topk's tie order depends on the length of this dimension.
        if end % ratio:
            scores = F.pad(scores, (0, 1), value=-torch.inf)
        groups = scores.topk(block_topk, dim=-1).indices
        offsets = torch.arange(ratio, device=device)
        tokens = (groups[:, :, None] * ratio + offsets).flatten(1)
        tail = complete * ratio + offsets[:-1]
        # Future complete groups returned by topk on early prefill rows must not
        # duplicate the partial tail of that same row.
        tokens.masked_fill_(tokens >= complete * ratio, end)
        tail.masked_fill_(tail >= visible, end)
        return torch.cat((tokens, tail), dim=1).sort(dim=1).values
