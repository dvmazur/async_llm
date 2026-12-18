"""Eager inference for Qwen4 MoE and Flash-Next FP8 checkpoints."""

from functools import partial

import torch

from minisgl.core import get_global_ctx
from minisgl.kvcache.mha_pool import KVCacheLayout
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.layers import BaseOP, OPList, VocabParallelEmbedding

from .qwen3_5 import Qwen3_5ForCausalLM, multimodal_embeddings
from .qwen3_5_delta import Qwen3_5GatedDeltaNet
from .qwen4_attn import Qwen4Attention, Qwen4RotaryEmbedding
from .qwen4_config import Qwen4Config
from .qwen4_moe import Qwen4SparseMoeBlock
from .qwen4_ple import Qwen4PLELayer
from .qwen4_qsa import SharedQSAPlanning
from .qwen4_residual import Qwen4GatedResidual, Qwen4RMSNormGated
from .qwen4_views import PLEView, QSAMetadata, build_serving_views, build_shared_views
from .qwen4_vision import Qwen4VisionModel


# Ported from Qwen4ExpTextDecoderLayer in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1487-L1537
class Qwen4DecoderLayer(BaseOP):
    def __init__(self, config: Qwen4Config, layer_idx: int, kv_idx: int, linear_idx: int):
        self._is_linear = config.layer_types[layer_idx] == "linear_attention"
        if self._is_linear:
            self.linear_attn = Qwen3_5GatedDeltaNet(config, linear_idx)
            self.linear_attn.norm = Qwen4RMSNormGated(config)
        else:
            self.self_attn = Qwen4Attention(config, kv_idx)
        self.mlp = Qwen4SparseMoeBlock(config)
        self.ple = (
            Qwen4PLELayer(config, layer_idx) if layer_idx + 1 in config.ple_layer_ids else None
        )
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)

    def forward(self, hidden_states: torch.Tensor, qsa: QSAMetadata, ple_views: list[PLEView]):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple.forward(hidden_states, ple_views)

        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection.forward(
            hidden_states
        )
        if self._is_linear:
            hidden_states = self.linear_attn.forward(hidden_states)
        else:
            hidden_states = self.self_attn.forward(hidden_states, qsa)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection.forward(
            hidden_states
        )
        hidden_states = self.mlp.forward(hidden_states)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return hyper_input + injection.flatten(-2)


# Adapted from Qwen4ExpTextModel in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1588-L1713
class Qwen4Model(BaseOP):
    shared_attention_type = SharedQSAPlanning

    def __init__(self, config: Qwen4Config):
        if config.quant_method != "fp8":
            raise ValueError("Qwen4 requires an FP8 checkpoint")
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        if config.is_multimodal:
            self.visual = Qwen4VisionModel(config.vision_config)
        self.rotary = Qwen4RotaryEmbedding(config)

        kv_idx = linear_idx = 0
        layers = []
        for layer_idx, kind in enumerate(config.layer_types):
            layers.append(Qwen4DecoderLayer(config, layer_idx, kv_idx, linear_idx))
            if kind == "linear_attention":
                linear_idx += 1
            else:
                kv_idx += 1
        self.ple_history_len = max(
            (layer.ple.history_len for layer in layers if layer.ple is not None), default=0
        )
        self.layers = OPList(layers)
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def _prepare_metadata(self, input_ids, mrope_positions) -> tuple[QSAMetadata, list[PLEView]]:
        ctx = get_global_ctx()
        batch, pool = ctx.batch, ctx.kv_cache
        write_slots = batch.out_loc.long()
        write_positions = (
            batch.positions[:, None].expand(-1, 3) if mrope_positions is None else mrope_positions.T
        )
        # Publish every write before resolving views, including another worker's current token.
        pool.token_ids.index_copy_(0, write_slots, input_ids.int())
        pool.rope_positions.index_copy_(0, write_slots, write_positions.int())
        ratio = self.config.indexer_compress_ratio
        shared = ctx.gdn_ar
        if shared is None:
            return build_serving_views(
                batch, ctx.page_table, write_slots, write_positions, ratio, self.ple_history_len
            )
        return build_shared_views(
            batch,
            shared.cache_structure,
            shared.write_to,
            write_slots,
            write_positions,
            ratio,
            self.ple_history_len,
        )

    def forward(self, input_ids, *, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None):
        hidden_states, mrope_positions = multimodal_embeddings(
            self, input_ids, pixel_values, image_grid_thw, mm_token_type_ids
        )
        qsa, ple_views = self._prepare_metadata(input_ids, mrope_positions)
        hidden_states = hidden_states.repeat(1, self.config.hc_count)
        for layer in self.layers.op_list:
            hidden_states = layer.forward(hidden_states, qsa, ple_views)
        return self.hyper_connection_mixer.forward(hidden_states)


class Qwen4ForCausalLM(Qwen3_5ForCausalLM):
    model_cls = Qwen4Model

    def kv_cache_layout(
        self, config: Qwen4Config, page_size: int, dtype: torch.dtype, tp_size: int
    ) -> KVCacheLayout:
        layout = super().kv_cache_layout(config, page_size, dtype, tp_size)
        extra = QSAPool.slot_layout(
            config.num_kv_layers,
            config.indexer_head_dim,
            config.ple_layer_ids,
            config.hc_count * config.hidden_size,
            dtype,
        )
        indexers = tuple(
            layer.self_attn.indexer for layer in self.model.layers.op_list if not layer._is_linear
        )
        pool_factory = partial(QSAPool, rotary=self.model.rotary, indexers=indexers)
        return KVCacheLayout(pool_factory, page_size, {**layout.tensors, **extra})
