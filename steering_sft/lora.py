"""Language-only LoRA. The exported model uses the original HF layer classes."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.scale = 2.0  # alpha = 2 * rank
        self.a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + self.scale * update

    @torch.no_grad()
    def merged(self):
        weight = self.base.weight
        weight.copy_(weight.float() + self.scale * (self.b @ self.a))
        return self.base


def attach(model, rank):
    model.requires_grad_(False)
    layers = model.model.language_model.layers
    allowed = {
        "self_attn.q_proj",
        "self_attn.v_proj",
        "linear_attn.in_proj_qkv",
        "mlp.up_proj",
        "mlp.down_proj",
    }
    for layer in layers:
        names = [
            name
            for name, mod in layer.named_modules()
            if name in allowed and isinstance(mod, nn.Linear)
        ]
        if len(names) < 3:
            raise ValueError(f"Unexpected Qwen3.5 language layer: {names}")
        for name in names:
            parent, leaf = name.split(".")
            group = getattr(layer, parent)
            setattr(group, leaf, LowRankLinear(getattr(group, leaf), rank))
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def merge(model):
    for name, module in list(model.named_modules()):
        if isinstance(module, LowRankLinear):
            parent, leaf = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), leaf, module.merged())
