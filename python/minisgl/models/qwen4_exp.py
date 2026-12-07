"""TP1 text and image forward for the Qwen4-Exp and Qwen4-MoE checkpoints."""
from copy import copy, deepcopy

import torch
import torch.nn.functional as F
from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS, FP8Experts
from transformers.integrations.moe import use_experts_implementation
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.layers import BaseOP, LinearReplicated, OPList, VocabParallelEmbedding
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextTopKRouter, torch_chunk_gated_delta_rule,
    Qwen4ExpVisionModel, Qwen4ExpVisionRotaryEmbedding,
    Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNormGated, Qwen4ExpTextRotaryEmbedding,
)

from .qwen3_5 import Qwen3_5ForCausalLM, multimodal_embeddings
from .qwen3_5_delta import Qwen3_5GatedDeltaNet
from .qwen3_5_moe import Qwen3_5MoeMLP
from .utils import GatedMLP
from .qwen4_exp_qsa import geometry
from .qwen4_exp_cache import SharedPLE, SharedQSA, ViewNGram, attention_key_positions, build_views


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
        config = deepcopy(config)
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


class FlashNextGatedDeltaNet(Qwen3_5GatedDeltaNet):
    _round_conv_sum = True

    @staticmethod
    def _conv_prefill(x, weight, padding):
        return F.silu(F.conv1d(x, weight, padding=padding, groups=x.shape[1]))

    @staticmethod
    def _torch_chunk_rule(q, k, v, g, beta, initial_state=None):
        return torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=initial_state,
                                           use_qk_l2norm_in_kernel=True, output_final_state=True)

    def _project_prefill_output(self, core):
        weight = self.out_proj.weight
        if (core.is_cuda and core.dtype == weight.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(core.device)[0] == 9):
            from sglang.srt.batch_invariant_ops import matmul_persistent

            return matmul_persistent(core, weight.T, self.out_proj.bias)
        return super()._project_prefill_output(core)


class Qwen4MoeGatedDeltaNet(FlashNextGatedDeltaNet):
    _project_prefill_output = Qwen3_5GatedDeltaNet._project_prefill_output

    @staticmethod
    def _conv_decode(window, weight):
        conv = F.conv1d(window, weight, groups=window.shape[1])
        return F.silu(conv[:, :, -1])

    @staticmethod
    def _recurrent(q, k, v, g, beta, initial_state):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_recurrent_gated_delta_rule

        return torch_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=initial_state,
                                                use_qk_l2norm_in_kernel=True, output_final_state=True)


@use_experts_implementation(experts_interface=ALL_FP8_EXPERTS_FUNCTIONS)
class FlashNextExperts(FP8Experts):
    """Transformers grouped FP8 dispatch for the checkpoint's packed expert tensors."""


class FlashNextFP8MoE(BaseOP):
    def __init__(self, config):
        hf = copy(config.qwen4_text)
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
    """Mix residual streams, with the Hopper split combine for up to 32 token rows."""

    def __init__(self, config, *, use_combine=True):
        super().__init__(Qwen4ExpTextGatedResidual(config.qwen4_text, use_combine=use_combine))
        # The small-row Hopper path was validated for Flash-Next. At width 2048
        # its residual update diverges in the first layer on H200.
        self.use_split = config.qwen4_hf_fp8 and config.model_type == "qwen4_exp_text"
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
        if not self.fp32_mix and (not self.use_split or streams.shape[0] > 32):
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
        # The split kernel computes injection weights directly from these rows.
        return mixed, streams, normed

    def combine(self, streams, injection, output):
        if self.use_split and streams.shape[0] <= 32:
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

            layer = self.module
            return hc_combine_split(output, streams, injection, layer.block_inject_weight.weight,
                                    layer.hc_count, layer.hidden_size)
        updated = streams + (output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        return updated.to(streams.dtype)


class FlashNextLayer(BaseOP):
    def __init__(self, config, i, kv_idx, linear_idx):
        hf = config.qwen4_text
        self._is_linear = config.layer_types[i] == "linear_attention"
        if self._is_linear:
            gdn = FlashNextGatedDeltaNet if config.qwen4_hf_fp8 else Qwen3_5GatedDeltaNet
            if config.model_type == "qwen4_moe_text":
                gdn = Qwen4MoeGatedDeltaNet
            self.linear_attn = gdn(config, linear_idx)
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
        self.attn_hyper_connection = FlashNextResidual(config)
        self.mlp_hyper_connection = FlashNextResidual(config)
        self.mlp = FlashNextFP8MoE(config) if config.qwen4_hf_fp8 else Qwen3_5MoeMLP(config)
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
    def __init__(self, config):
        if get_tp_info().size != 1:
            raise ValueError("Flash-Next eager forward requires TP1")
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        if config.is_multimodal:
            self.visual = FlashNextVision(config.vision_config)
        self.hyper_connection_mixer = FlashNextResidual(config, use_combine=False)
        linear = kv = 0
        layers = []
        for i, kind in enumerate(config.layer_types):
            layers.append(FlashNextLayer(config, i, kv, linear))
            if kind == "linear_attention":
                linear += 1
            else:
                kv += 1
        self.layers = OPList(layers)
        self._rotary = None

    def merge_index_blocks(self, pool, dest, left, right, left_len, right_len, left_span):
        """Restore crossing groups and shift right-hand group keys into the merged frame."""
        from .qwen4_exp_qsa import group_keys, rotate

        slots = dest.token_slots_tensor().long()
        pool.rope_positions[slots[left_len:]] += left_span
        for layer in self.layers.op_list:
            if layer._is_linear:
                continue
            idx = layer._kv_idx
            if not left_len or not right_len:
                source = left if left_len else right
                if idx in source.qsa_edges:
                    dest.qsa_edges[idx] = source.qsa_edges[idx]
                continue
            indexer = layer.self_attn.module.indexer
            r = indexer.compress_ratio
            a_head, a_tail = left.qsa_edges[idx]
            b_head, b_tail = right.qsa_edges[idx]
            # Edges are immutable across writes, so self-append and shared owners are safe.
            dest.qsa_edges[idx] = (torch.cat((a_head, b_head))[:r-1].clone(),
                                   torch.cat((a_tail, b_tail))[-(r-1):].clone())
            groups = pool.index_keys[idx]
            internal = slots[left_len+r-1:]
            if len(internal):
                delta = torch.full_like(internal, left_span)
                keys = groups[internal]
                groups[internal] = rotate(keys.float()[:, None], self._rotary, delta)[:, 0].to(keys.dtype)
            across = torch.cat((a_tail, b_head))
            if len(across) >= r:
                win = across.unfold(0, r, 1).transpose(1, 2)
                start = left_len - len(a_tail)
                pos = torch.arange(start, start+len(win), device=slots.device)
                coords = pool.rope_positions[slots[pos]]
                groups[slots[pos+r-1]] = group_keys(indexer, self._rotary, win, coords)

    def forward(self, input_ids, *, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None):
        x, mrope = multimodal_embeddings(self, input_ids, pixel_values, image_grid_thw, mm_token_type_ids)
        ctx = get_global_ctx()
        pool, hf = ctx.kv_cache, self.config.qwen4_text
        slots = ctx.batch.out_loc.long()
        write_pos = ctx.batch.positions[:, None].expand(-1, 3) if mrope is None else mrope.T
        pool.rope_positions.index_copy_(0, slots, write_pos.int())
        views = build_views(ctx.batch, ctx.gdn_ar, ctx.page_table, pool.request_edges,
                            rope_pool=pool.rope_positions, write_pos=write_pos, ratio=hf.indexer_compress_ratio,
                            share_key_frame=hf.model_type == "qwen4_exp_text")
        layouts = [geometry(view, hf.indexer_compress_ratio, pool.rope_positions) for view in views]
        key_pos = attention_key_positions(views, write_pos)
        if self._rotary is None:
            with torch.device("cpu"):
                rotary = Qwen4ExpTextRotaryEmbedding(hf)
            self._rotary = rotary.to(input_ids.device)
        pool.token_ids.index_copy_(0, slots, input_ids.int())
        x = x.repeat(1, hf.hc_count)
        for i, layer in enumerate(self.layers.op_list):
            if layer.ple is not None:
                cache = (views, pool.token_ids, pool.ple_conv[i], slots)
                x = x + layer.ple.forward(x[None], input_ids[None], cache)[0]
            x = layer.forward(x, views, pool, pool.index_keys, self._rotary, slots, layouts, key_pos)
        return self.hyper_connection_mixer.forward(x)


class Qwen4ExpForCausalLM(Qwen3_5ForCausalLM):
    model_cls = FlashNextTextModel
