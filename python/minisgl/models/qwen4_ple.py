"""Per-layer n-gram embeddings and causal convolution over shared-cache views."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, LinearReplicated
from minisgl.utils import div_even

from .qwen3_5_delta import _Conv1d
from .qwen4_config import Qwen4Config
from .qwen4_residual import Qwen4RMSNorm
from .qwen4_views import PLEView


# Adapted from FP8Embedding in Transformers 5.26.0. Transformers 5.14.1 lacks this class.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/integrations/finegrained_fp8.py#L449-L470
class _FP8Embedding(BaseOP):
    def __init__(self, embedding_dim: int):
        self.weight = torch.empty(0, embedding_dim, dtype=torch.float8_e4m3fn)
        self.weight_scale = torch.empty(1)

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        # Shards determine the padded row count. Keep the assembled table in RAM.
        weight = state_dict[f"{prefix}.weight" if prefix else "weight"]
        self.weight = self.weight.new_empty(len(weight), self.weight.shape[1], device="meta")
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        self.weight_scale = self.weight_scale.to(self.weight.device)

    def forward(self, ngram_ids):
        rows = F.embedding(ngram_ids.to(self.weight.device), self.weight)
        return (rows.to(self.weight_scale.dtype) * self.weight_scale).to(ngram_ids.device)


# Adapted from Qwen4ExpTextNGramEmbedding in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1290-L1402
class Qwen4NGramEmbedding(BaseOP):
    def __init__(self, config: Qwen4Config):
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.eos_token_id = config.eos_token_id
        ngram_heads = self.context_len * self.heads_per_ngram
        # Both checkpoints serialize the hash parameters for each PLE layer.
        self.layer_multipliers = torch.empty(self.ngram_size, dtype=torch.long)
        self.ngram_heads_vocab_sizes = torch.empty(ngram_heads, dtype=torch.long)
        self.ngram_heads_offsets = torch.empty(ngram_heads, dtype=torch.long)
        self.ngram_embedding = _FP8Embedding(div_even(config.ple_embed_dim, ngram_heads))

    # Ported from Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos in Transformers 5.26.0.
    # https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1324-L1346
    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids

        # Each PLEView provides one sequence, so there are no packed sequence boundaries.
        positions = torch.arange(len(token_ids), device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=0).values
        previous_eos = torch.cat([eos_positions.new_full((1,), -1), previous_eos_inclusive[:-1]])
        segment_start = previous_eos + 1
        position_in_segment = positions - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0)
        shifted = token_ids.gather(dim=0, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    # Ported from Qwen4ExpTextNGramEmbedding.forward in Transformers 5.26.0.
    # https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1377-L1396
    def _ngram_ids(self, token_history: torch.Tensor) -> torch.Tensor:
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes)
            blocks.append(ngram_ids + head_offsets)
        return torch.cat(blocks, dim=-1)

    def forward(self, input_ids, views, token_pool):
        results = []
        for view in views:
            past = token_pool[view.history_slots[-self.context_len :]]
            token_history = torch.cat((past, input_ids[view.rows])).long()
            results.append(self._ngram_ids(token_history)[len(past) :])
        return self.ngram_embedding.forward(torch.cat(results)).flatten(-2)


# Ported from Qwen4ExpTextPLELayer in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1406-L1484
class Qwen4PLELayer(BaseOP):
    def __init__(self, config: Qwen4Config, layer_idx: int):
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4NGramEmbedding(config)
        self.key_proj = LinearReplicated(config.ple_embed_dim, hc_hidden_size, has_bias=False)
        self.value_proj = LinearReplicated(config.ple_embed_dim, self.hidden_size, has_bias=False)
        self.norm_key = Qwen4RMSNorm(hc_hidden_size, config.rms_norm_eps, group_size=self.hidden_size)
        self.norm_query = Qwen4RMSNorm(hc_hidden_size, config.rms_norm_eps, group_size=self.hidden_size)
        self.norm_conv = Qwen4RMSNorm(hc_hidden_size, config.rms_norm_eps, group_size=self.hidden_size)
        self.conv1d = _Conv1d(hc_hidden_size, config.ple_conv_kernel_size)
        self.dilation = config.ngram_size
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * self.dilation
        # PLEView.history_slots serves both the n-gram lookup and the dilated convolution.
        self.history_len = max(self.ple_embedding.context_len, self.short_conv_state_len)

    # Adapted from causal_conv1d_fn in Transformers 5.26.0.
    # https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L232-L253
    def _short_conv(self, hidden_states, views, conv_pool, out_loc):
        # A view may read another worker's write from this same forward.
        conv_pool[out_loc] = hidden_states
        result = []
        for view in views:
            prior = conv_pool[view.history_slots[-self.short_conv_state_len :]]
            states = torch.cat((prior, hidden_states[view.rows]))
            out = F.conv1d(
                states.T.unsqueeze(0), self.conv1d.weight, padding=self.short_conv_state_len,
                groups=states.shape[-1], dilation=self.dilation,
            )
            result.append(F.silu(out[0, :, len(prior) : len(states)]).T)
        return torch.cat(result)

    def forward(self, hidden_states: torch.Tensor, views: list[PLEView]) -> torch.Tensor:
        ctx = get_global_ctx()
        embeddings = self.ple_embedding.forward(ctx.batch.input_ids, views, ctx.kv_cache.token_ids)
        shape = (self.hc_count, self.hidden_size)
        key_normed = self.norm_key.forward(self.key_proj.forward(embeddings)).unflatten(-1, shape)
        value = self.value_proj.forward(embeddings)
        query_normed = self.norm_query.forward(hidden_states).unflatten(-1, shape)
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_value_normed = self.norm_conv.forward(gated_value)
        return gated_value + self._short_conv(
            gated_value_normed, views, ctx.kv_cache.ple_conv[self.layer_idx], ctx.batch.out_loc
        )
