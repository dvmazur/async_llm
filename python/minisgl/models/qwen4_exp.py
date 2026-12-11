"""TP1 text and image forward for the Qwen4-Exp and Qwen4-MoE checkpoints."""
from copy import copy
from dataclasses import asdict

import torch
import torch.nn.functional as F
from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS, FP8Experts
from transformers.integrations.moe import use_experts_implementation
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.kvcache.mha_pool import KVCacheLayout, PageTensor
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.layers import BaseOP, LinearReplicated, OPList, VocabParallelEmbedding
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextTopKRouter,
    Qwen4ExpVisionModel, Qwen4ExpVisionRotaryEmbedding,
    Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNormGated, Qwen4ExpTextRotaryEmbedding,
)

from .qwen3_5 import Qwen3_5ForCausalLM, multimodal_embeddings
from .qwen3_5_delta import Qwen3_5GatedDeltaNet
from .qwen3_5_moe import Qwen3_5MoeMLP
from .utils import GatedMLP
from .qwen4_exp_qsa import geometry
from .qwen4_exp_cache import SharedPLE, SharedQSA, SharedQSAPlanning, ViewNGram, build_views


def _text_config(hf_config):
    if hf_config is None:
        raise ValueError("Qwen4 model construction and KV layout require the checkpoint's hf_config")
    return hf_config.get_text_config()


class HFComponent(BaseOP):
    """Let BaseOP traverse the HF components with their original checkpoint names."""
    def __init__(self, module):
        self.module = module.eval()

    def state_dict(self, *, prefix="", result=None):
        result = {} if result is None else result
        result.update({f"{prefix}.{k}": v for k, v in self.module.state_dict().items()})
        return result

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        module = self.module
        if isinstance(module, SharedPLE):
            from transformers.integrations.finegrained_fp8 import FP8Embedding
            table = module.ple_embedding.ngram_embedding
            with torch.device("meta"):
                module.ple_embedding.ngram_embedding = FP8Embedding(
                    table.num_embeddings, table.embedding_dim)
        weights = {key: state_dict.pop(f"{prefix}.{key}") for key in module.state_dict()}
        if isinstance(module, SharedPLE):
            key = "ple_embedding.ngram_embedding.weight_scale"
            weights[key] = weights[key].cpu()
        module.load_state_dict(weights, strict=True, assign=True)

    def forward(self, *args):
        return self.module(*args)


class FlashNextVision(HFComponent):
    def __init__(self, config):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig

        config = Qwen4ExpVisionConfig(**asdict(config))
        config._attn_implementation = "eager"
        super().__init__(Qwen4ExpVisionModel(config))

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        # The tower was constructed on meta. RoPE frequencies are derived,
        # nonpersistent buffers, so the checkpoint does not materialize them.
        # Compute the tiny table on CPU, like from_pretrained. CUDA pow
        # differs by ulps that can change BF16 decisions across 27 blocks.
        with torch.device("cpu"):
            rotary = Qwen4ExpVisionRotaryEmbedding(self.module.config)
        rotary = rotary.to(self.module.pos_embed.weight.device)
        if hasattr(self.module, "rotary_emb"):  # Transformers 5.26
            self.module.rotary_emb = rotary
        else:
            self.module.rotary_pos_emb = rotary

    def forward(self, pixels, grid):
        return self.module(pixels.to(self.module.dtype), grid_thw=grid).pooler_output


@use_experts_implementation(experts_interface=ALL_FP8_EXPERTS_FUNCTIONS)
class FlashNextExperts(FP8Experts):
    """Transformers grouped FP8 dispatch for the checkpoint's packed expert tensors."""


class FlashNextFP8MoE(BaseOP):
    def __init__(self, config, text):
        hf = copy(text)
        hf._experts_implementation = "grouped_mm"
        self.gate = HFComponent(Qwen4ExpTextTopKRouter(hf))
        block = config.weight_block_size
        self.experts = HFComponent(FlashNextExperts(hf, block_size=(block, block)))
        self.shared_expert = GatedMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    def forward(self, x):
        _, weights, selected = self.gate.forward(x)
        routed = self.experts.forward(x, selected, weights)
        gate, up = self.shared_expert.gate_up_proj.forward(x).chunk(2, dim=-1)
        shared = self.shared_expert.down_proj.forward(F.silu(gate) * up)
        return routed + self.shared_expert_gate.forward(x).sigmoid() * shared


class FlashNextResidual(HFComponent):
    """Mix the checkpoint's residual streams and apply its output injection gate."""

    def __init__(self, config, text, *, fp8_experts, use_combine=True):
        super().__init__(Qwen4ExpTextGatedResidual(text, use_combine=use_combine))
        self.fp32_small_batch_gate = fp8_experts and config.model_type == "qwen4_exp_text"
        self.fp32_mix = config.model_type == "qwen4_moe_text"

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        if self.fp32_mix:
            # Cast these small projections once. BF16 mixing is sensitive to
            # GEMM batch geometry, and the following MoE can amplify the drift.
            self.module.input_mix_weight_down.float()
            self.module.input_mix_weight_up.float()
            if self.module.block_inject_weight is not None:
                self.module.block_inject_weight.float()

    def forward(self, streams):
        if not self.fp32_mix and (not self.fp32_small_batch_gate or streams.shape[0] > 32):
            return super().forward(streams)
        layer = self.module
        normed = layer.hc_norm(streams)
        features = (layer.hc_count, layer.hidden_size)
        projection_input = normed.float() if self.fp32_mix else normed
        low = layer.input_mix_weight_down(projection_input) / layer.hc_count
        weights = layer.input_mix_weight_up(F.silu(low)).float().sigmoid().unflatten(-1, features)
        mixed = (weights * normed.unflatten(-1, features)).mean(-2).to(streams.dtype)
        if layer.block_inject_weight is None:
            return mixed
        if self.fp32_mix:
            weights = 2 * (layer.block_inject_weight(projection_input) / layer.hc_count).sigmoid()
            return mixed, streams, weights
        logits = F.linear(normed.float(), layer.block_inject_weight.weight.float())
        return mixed, streams, 2 * (logits / layer.hc_count).sigmoid()

    def combine(self, streams, injection, output):
        if self.fp32_small_batch_gate and streams.shape[0] <= 32:
            residual = streams.unflatten(-1, (self.module.hc_count, self.module.hidden_size))
            return torch.addcmul(residual.float(), output.float().unsqueeze(-2),
                                 injection.unsqueeze(-1)).flatten(-2).to(streams.dtype)
        updated = streams + (output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        return updated.to(streams.dtype)


class FlashNextLayer(BaseOP):
    def __init__(self, config, hf, i, kv_idx, linear_idx, *, fp8_experts):
        self._is_linear = config.layer_types[i] == "linear_attention"
        if self._is_linear:
            self.linear_attn = Qwen3_5GatedDeltaNet(config, linear_idx)
            self.linear_attn.norm = HFComponent(Qwen4ExpTextRMSNormGated(
                hf.linear_value_head_dim, eps=hf.rms_norm_eps, activation=hf.output_gate_type))
        else:
            self.self_attn = HFComponent(SharedQSA(hf, i))
            # Geometry consumed by SharedCacheSession when it constructs its GDN/attention plans.
            self.self_attn.rotary_dim = int(config.head_dim * config.partial_rotary_factor)
            self.self_attn.head_dim = config.head_dim
            self.self_attn.num_qo_heads = config.num_qo_heads
            self.self_attn.num_kv_heads = config.num_kv_heads
            self.self_attn._rope_base = config.rotary_config.base
            self.self_attn._mrope_section = config.mrope_section
        self._kv_idx = kv_idx
        self.attn_hyper_connection = FlashNextResidual(config, hf, fp8_experts=fp8_experts)
        self.mlp_hyper_connection = FlashNextResidual(config, hf, fp8_experts=fp8_experts)
        self.mlp = FlashNextFP8MoE(config, hf) if fp8_experts else Qwen3_5MoeMLP(config)
        self.ple = None
        if i + 1 in hf.ple_layer_ids:
            index = hf.ple_layer_ids.index(i + 1)
            ple = SharedPLE(hf, i, index)
            ple.ple_embedding = ViewNGram(hf, hf.ple_embed_dim, i, index)
            self.ple = HFComponent(ple)

    def forward(self, streams, views, pool, index_keys, rotary, slots, layouts, write_pos):
        x, streams, injection = self.attn_hyper_connection.forward(streams)
        if self._is_linear:
            x = self.linear_attn.forward(x)
        else:
            x = self.self_attn.module.forward_paged(
                x, rotary, pool, self._kv_idx, index_keys[self._kv_idx], slots, views, layouts,
                write_pos)
        streams = self.attn_hyper_connection.combine(streams, injection, x)
        x, streams, injection = self.mlp_hyper_connection.forward(streams)
        return self.mlp_hyper_connection.combine(streams, injection, self.mlp.forward(x))


class FlashNextTextModel(BaseOP):
    shared_attention_type = SharedQSAPlanning

    def __init__(self, config, hf_config):
        self.text_config = hf = _text_config(hf_config)
        if get_tp_info().size != 1:
            raise ValueError("Flash-Next eager forward requires TP1")
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        if config.is_multimodal:
            self.visual = FlashNextVision(config.vision_config)
        quantization = getattr(hf_config, "quantization_config", None) or {}
        fp8_experts = quantization.get("quant_method") == "fp8"
        self.hyper_connection_mixer = FlashNextResidual(config, hf, fp8_experts=fp8_experts, use_combine=False)
        linear = kv = 0
        layers = []
        for i, kind in enumerate(config.layer_types):
            layers.append(FlashNextLayer(config, hf, i, kv, linear, fp8_experts=fp8_experts))
            if kind == "linear_attention":
                linear += 1
            else:
                kv += 1
        self.layers = OPList(layers)
        self._rotary = None

    def forward(self, input_ids, *, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None):
        x, mrope = multimodal_embeddings(self, input_ids, pixel_values, image_grid_thw, mm_token_type_ids)
        ctx = get_global_ctx()
        pool, hf = ctx.kv_cache, self.text_config
        slots = ctx.batch.out_loc.long()
        write_pos = ctx.batch.positions[:, None].expand(-1, 3) if mrope is None else mrope.T
        pool.rope_positions.index_copy_(0, slots, write_pos.int())
        edges = pool.request_edges if ctx.gdn_ar is None else pool.block_edges
        views = build_views(ctx.batch, ctx.gdn_ar, ctx.page_table, edges,
                            rope_pool=pool.rope_positions, write_pos=write_pos, ratio=hf.indexer_compress_ratio)
        layouts = [geometry(view, hf.indexer_compress_ratio, pool.rope_positions) for view in views]
        if self._rotary is None:
            with torch.device("cpu"):
                rotary = Qwen4ExpTextRotaryEmbedding(hf)
            self._rotary = rotary.to(input_ids.device)
        if pool.rotary is None:
            pool.rotary = self._rotary
            pool.indexers = [layer.self_attn.module.indexer for layer in self.layers.op_list if not layer._is_linear]
        pool.token_ids.index_copy_(0, slots, input_ids.int())
        x = x.repeat(1, hf.hc_count)
        for i, layer in enumerate(self.layers.op_list):
            if layer.ple is not None:
                cache = (views, pool.token_ids, pool.ple_conv[i], slots)
                x = x + layer.ple.forward(x[None], input_ids[None], cache)[0]
            x = layer.forward(x, views, pool, pool.index_keys, self._rotary, slots, layouts, write_pos)
        return self.hyper_connection_mixer.forward(x)


class Qwen4ExpForCausalLM(Qwen3_5ForCausalLM):
    def __init__(self, config, hf_config):
        super().__init__(config, model=FlashNextTextModel(config, hf_config))

    @staticmethod
    def kv_cache_layout(config, page_size: int, kv: PageTensor, hf_config) -> KVCacheLayout:
        text = _text_config(hf_config)
        extra = QSAPool.slot_layout(config.num_kv_layers, text.indexer_head_dim, text.ple_layer_ids,
                                    text.hc_count * text.hidden_size, kv.dtype)
        return KVCacheLayout(QSAPool, page_size, {"kv": kv, **extra})
