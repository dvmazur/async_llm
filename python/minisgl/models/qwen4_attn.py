"""Qwen4 gated attention with paged QSA and interleaved text/image RoPE."""

import torch

from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.layers import BaseOP, LinearOProj, LinearQKVMerged
from minisgl.utils import div_even

from .qwen4_config import Qwen4Config
from .qwen4_indexer import Qwen4QSAIndexer, rotate
from .qwen4_qsa import attend
from .qwen4_residual import Qwen4RMSNorm
from .qwen4_views import QSAMetadata


# Ported from Qwen4ExpTextRotaryEmbedding in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L88-L149
class Qwen4RotaryEmbedding:
    def __init__(self, config: Qwen4Config):
        self.base = config.rotary_config.base
        self.dim = int(config.head_dim * config.partial_rotary_factor)
        self.mrope_section = config.mrope_section or (11, 11, 10)
        self.inv_freq = None

    def __call__(self, x: torch.Tensor, position_ids: torch.Tensor):
        if self.inv_freq is None:
            # Match HF's CPU pow rounding. A small frequency change accumulates at long positions.
            indices = torch.arange(0, self.dim, 2, dtype=torch.float32, device="cpu")
            self.inv_freq = (1.0 / (self.base ** (indices / self.dim))).to(x.device)
        position_ids = position_ids.expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq
        cos = self.recomposition_frequencies(freqs.cos())
        sin = self.recomposition_frequencies(freqs.sin())
        return cos.to(x.dtype), sin.to(x.dtype)

    def recomposition_frequencies(self, freq):
        freqs_thw = freq[0]
        for dim in (1, 2):
            idx = slice(dim, self.mrope_section[dim] * 3, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


# Adapted from Qwen4ExpTextAttention in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1022-L1111
class Qwen4Attention(BaseOP):
    def __init__(self, config: Qwen4Config, kv_idx: int):
        self.kv_idx = kv_idx
        tp_size = get_tp_info().size
        self.num_qo_heads = div_even(config.num_qo_heads, tp_size)
        self.num_kv_heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        self.head_dim = config.head_dim
        self.rotary_dim = int(self.head_dim * config.partial_rotary_factor)
        self._rope_base = config.rotary_config.base
        self._mrope_section = config.mrope_section
        self.scaling = self.head_dim**-0.5

        # The standard loader packs [per-head query + gate | key | value].
        qo_dim = self.num_qo_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.qkv_sizes = (2 * qo_dim, kv_dim, kv_dim)
        self.qkv_proj = LinearQKVMerged(
            config.hidden_size,
            self.head_dim,
            2 * config.num_qo_heads,
            config.num_kv_heads,
            has_bias=False,
        )
        self.o_proj = LinearOProj(
            config.num_qo_heads * self.head_dim, config.hidden_size, has_bias=False
        )
        self.q_norm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config, kv_idx)

    def forward(self, hidden_states: torch.Tensor, qsa: QSAMetadata):
        pool = get_global_ctx().kv_cache
        k_pool = pool.k_cache(self.kv_idx).flatten(0, 1)
        v_pool = pool.v_cache(self.kv_idx).flatten(0, 1)

        shape = (len(hidden_states), -1, self.head_dim)
        q_gate, key, value = self.qkv_proj.forward(hidden_states).split(self.qkv_sizes, dim=-1)
        query, gate = q_gate.view(-1, self.num_qo_heads, 2 * self.head_dim).chunk(2, dim=-1)
        query = self.q_norm.forward(query)
        key = self.k_norm.forward(key.view(shape))
        k_pool.index_copy_(0, qsa.writes.slots, rotate(key, pool.rotary, qsa.writes.positions))
        v_pool.index_copy_(0, qsa.writes.slots, value.view(shape))

        index_query = self.indexer.forward(hidden_states, qsa, pool)
        outputs = []
        for tile in qsa.tiles():
            positions = self.indexer.select_positions(index_query[tile.rows], tile, pool)
            outputs.append(
                attend(query[tile.rows], tile, positions, pool.rotary, k_pool, v_pool, self.scaling)
            )
        attn_output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        attn_output = attn_output.flatten(1) * gate.flatten(1).sigmoid()
        return self.o_proj.forward(attn_output)
