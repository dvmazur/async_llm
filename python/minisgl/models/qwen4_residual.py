"""Qwen4 normalization and hyper-connections."""

import torch
import torch.nn.functional as F
from minisgl.layers import BaseOP, LinearReplicated

from .qwen4_config import Qwen4Config


# Ported from Qwen4ExpTextRMSNorm in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L152-L175
class Qwen4RMSNorm(BaseOP):
    def __init__(self, hidden_size: int, eps: float, group_size: int | None = None):
        self.weight = torch.empty(hidden_size)
        self.eps = eps
        self.group_size = group_size

    def forward(self, x):
        states = x.float()
        if self.group_size is not None:
            states = states.unflatten(-1, (-1, self.group_size))
        states = states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + self.eps)
        return (states.reshape_as(x) * (1.0 + self.weight.float())).to(x.dtype)


# Ported from Qwen4ExpTextRMSNormGated in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L180-L196
class Qwen4RMSNormGated(BaseOP):
    def __init__(self, config: Qwen4Config):
        self.weight = torch.empty(config.linear_value_head_dim)
        self.eps = config.rms_norm_eps
        self.activation = {"sigmoid": torch.sigmoid, "silu": F.silu}[config.output_gate_type]

    def forward(self, hidden_states, gate):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        return (hidden_states * self.activation(gate.float())).to(input_dtype)


# Ported from Qwen4ExpTextGatedResidual in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1213-L1241
class Qwen4GatedResidual(BaseOP):
    def __init__(self, config: Qwen4Config, use_combine: bool = True):
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        width = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(width, config.rms_norm_eps, group_size=self.hidden_size)
        self.input_mix_weight_down = LinearReplicated(width, config.hc_lowrank, has_bias=False)
        self.input_mix_weight_up = LinearReplicated(config.hc_lowrank, width, has_bias=False)
        self.block_inject_weight = (
            LinearReplicated(width, self.hc_count, has_bias=False) if use_combine else None
        )

    def forward(self, hyper_input):
        hyper_input_normed = self.hc_norm.forward(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down.forward(hyper_input_normed) / self.hc_count)
        input_mix_weight = self.input_mix_weight_up.forward(input_mix_weight).sigmoid()
        shape = (self.hc_count, self.hidden_size)
        mixed_input = (input_mix_weight.unflatten(-1, shape) * hyper_input_normed.unflatten(-1, shape)).mean(-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight.forward(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights
