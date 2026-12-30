"""QSA group scoring and causal selection in logical token order."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.layers import BaseOP, LinearReplicated

from .qwen4_config import Qwen4Config
from .qwen4_residual import Qwen4RMSNorm
from .qwen4_views import QSAMetadata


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


def rotate_segments(query, rotary, positions):
    """Expand each query into its local frames, in query-major order."""
    depth = positions.size(1)
    q = query[:, None].expand(-1, depth, -1, -1).flatten(0, 1)
    return rotate(q, rotary, positions.flatten(0, 1)).unflatten(0, (len(query), depth))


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

    def forward(self, hidden_states: torch.Tensor, metadata: QSAMetadata, pool: QSAPool) -> torch.Tensor:
        query, raw = self.project(hidden_states)
        # Another worker may read the last writer in this same decode step.
        pool.store_index_keys(self.kv_idx, metadata.writes.slots, metadata.writes.index_windows, raw)
        return query

    def group_keys(self, raw_groups, positions, rotary):
        pooled = raw_groups.float().mean(dim=1).to(raw_groups.dtype)
        return rotate(self.k_layernorm.forward(pooled)[:, None], rotary, positions)[:, 0]

    @staticmethod
    def shift_window_keys(keys, offset, rotary):
        """Move cached keys into the merged block's RoPE frame."""
        delta = torch.full((len(keys),), offset, dtype=torch.long, device=keys.device)
        return rotate(keys.float()[:, None], rotary, delta)[:, 0].to(keys.dtype)

    def score_groups(self, query, metadata: QSAMetadata, pool: QSAPool):
        # Keep Q in FP32 through RoPE to preserve winners near the top-k cutoff.
        query = query.float()
        from minisgl.kernel.qwen4_indexer import gather_keys, score_windows

        windows = pool.index_window_keys[self.kv_idx]
        keys = gather_keys(windows, metadata.slots, self.compress_ratio, len(metadata.crossing_rows))
        # Cached windows are block-local. Rebuild groups that cross block
        # boundaries from raw keys in the first token's RoPE frame.
        if len(metadata.crossing_rows):
            slots = metadata.crossing_slots
            raw = pool.raw_index_keys[self.kv_idx, slots]
            rebuilt = self.group_keys(raw, pool.rope_positions[slots[:, 0]], pool.rotary)
            keys.index_copy_(0, metadata.crossing_rows, rebuilt.float())

        queries = rotate_segments(query, pool.rotary, metadata.query_positions)
        scores = score_windows(queries, keys, metadata.jobs, metadata.rows.start,
                               metadata.slots.size(1) // self.compress_ratio)
        return scores / math.sqrt(self.index_head_dim)

    # Adapted from select_compression_indices in Transformers 5.26.0.
    # https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L805-L867
    def select_positions(self, query, metadata: QSAMetadata, pool: QSAPool):
        """Sorted positions padded with the visible length of each query, or None for dense attention."""
        if not len(metadata.jobs):
            return None
        ratio = self.compress_ratio
        device = metadata.slots.device
        capacity = metadata.slots.size(1)
        visible = metadata.query_edges[:, -1:]
        n_groups = capacity // ratio
        block_topk = self.token_budget // ratio
        scores = self.score_groups(query, metadata, pool)
        complete = visible // ratio
        scores.masked_fill_(torch.arange(n_groups, device=device) >= complete, -torch.inf)
        # HF's cumulative-mask indexer includes the incomplete group as a masked
        # candidate. topk's tie order depends on the length of this dimension.
        if capacity % ratio:
            scores = F.pad(scores, (0, 1), value=-torch.inf)
        groups = scores.topk(block_topk, dim=-1).indices
        offsets = torch.arange(ratio, device=device)
        tokens = (groups[:, :, None] * ratio + offsets).flatten(1)
        tail = complete * ratio + offsets[:-1]
        # Future complete groups returned by topk on early prefill rows must not
        # duplicate the partial tail of that same row.
        tokens = torch.where(tokens < complete * ratio, tokens, visible)
        tail = torch.where(tail < visible, tail, visible)
        return torch.cat((tokens, tail), dim=1).sort(dim=1).values
