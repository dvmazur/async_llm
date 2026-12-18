"""Qwen4 top-k routing and grouped FP8 experts."""

from dataclasses import replace

import torch
import torch.nn.functional as F
from transformers.integrations.finegrained_fp8 import FP8Experts, fp8_grouped_mm_experts_forward

from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.layers import BaseOP, LinearReplicated
from minisgl.layers.base import _concat_prefix
from minisgl.utils import div_even

from .qwen4_config import Qwen4Config
from .utils import GatedMLP


# Ported from Qwen4ExpTextTopKRouter in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1170-L1188
class Qwen4TopKRouter(BaseOP):
    def __init__(self, config: Qwen4Config):
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = torch.empty(config.num_experts, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor):
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        return router_logits, router_top_value.to(router_logits.dtype), router_indices


# Ported from Qwen4ExpTextSparseMoeBlock in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1191-L1210
class Qwen4SparseMoeBlock(BaseOP):
    def __init__(self, config: Qwen4Config):
        self.gate = Qwen4TopKRouter(config)
        if config.hidden_act != "silu":
            raise ValueError(f"Qwen4 FP8 experts require SiLU, got {config.hidden_act}")
        block = config.weight_block_size
        self.tp_size = get_tp_info().size
        self._comm = DistributedCommunicator()
        experts_config = config
        if self.tp_size > 1:
            experts_config = replace(
                config, moe_intermediate_size=div_even(config.moe_intermediate_size, self.tp_size)
            )
        self.experts = FP8Experts(experts_config, block_size=(block, block))
        self.shared_expert = GatedMLP(
            config, intermediate_size=config.shared_expert_intermediate_size
        )
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    # BaseOP only visits tensors and other BaseOPs. Keep the HF module's
    # parameters under the same experts.* keys, including on the meta device.
    def state_dict(self, *, prefix="", result=None):
        result = super().state_dict(prefix=prefix, result=result)
        return self.experts.state_dict(
            destination=result, prefix=_concat_prefix(prefix, "experts.")
        )

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        weights = {}
        for name, param in self.experts.state_dict().items():
            key = _concat_prefix(prefix, f"experts.{name}")
            weight = state_dict.pop(key)
            if weight.dtype != param.dtype:
                raise TypeError(f"{key}: expected {param.dtype}, got {weight.dtype}")
            weights[name] = weight
        self.experts.load_state_dict(weights, assign=True)
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Match HF's BF16 rounding between SiLU and multiplication for the shared expert.
        gate, up = self.shared_expert.gate_up_proj.forward(hidden_states).chunk(2, dim=-1)
        shared_expert_output = self.shared_expert.down_proj.forward(F.silu(gate) * up)
        _, routing_weights, selected_experts = self.gate.forward(hidden_states)
        # Stock FP8Experts.forward loops over experts. Use HF's grouped path directly.
        expert_output = fp8_grouped_mm_experts_forward(
            self.experts, hidden_states, selected_experts, routing_weights
        )
        if self.tp_size > 1:
            expert_output = self._comm.all_reduce(expert_output)
        shared_gate = self.shared_expert_gate.forward(hidden_states).sigmoid()
        return expert_output + shared_gate * shared_expert_output
