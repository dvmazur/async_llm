"""Qwen4 and Flash-Next reuse the HF Qwen3.5 ViT with Qwen4 position interpolation."""

from __future__ import annotations

from dataclasses import asdict

import torch
import torch.nn.functional as F
from minisgl.layers import BaseOP
from minisgl.layers.base import _concat_prefix
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionConfig,
    Qwen3_5VisionModel,
    Qwen3_5VisionRotaryEmbedding,
)

from .config import VisionConfig


# Ported from _interpolation_axis_taps_weights in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/vision_utils.py#L191-L228
def _interpolation_axis_taps_weights(
    index: torch.Tensor, size: torch.Tensor, side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen4 uses bilinear interpolation with align_corners=True and border padding."""
    index = index.to(torch.float32)
    src = index * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1 - distance).clamp(min=0)
    return taps, weights


# Ported from get_vision_interpolation_indices_and_weights in Transformers 5.26.0.
# https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/vision_utils.py#L231-L297
def get_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor, num_grid_per_side: int, spatial_merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return four position-table indices and weights per patch in spatial-merge order."""
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    # Each temporal frame repeats the same spatial grid.
    within = (torch.arange(len(heights), device=device) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interpolation_axis_taps_weights(row, heights, side)
    w_taps, w_weights = _interpolation_axis_taps_weights(col, widths, side)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


class Qwen4VisionModel(BaseOP):
    def __init__(self, config: VisionConfig):
        hf_config = Qwen3_5VisionConfig(**asdict(config), attn_implementation="eager")
        self.module = Qwen3_5VisionModel(hf_config).eval().requires_grad_(False)

    # Keep the checkpoint prefix (model.visual.*) across the BaseOP / nn.Module boundary.
    def state_dict(self, *, prefix="", result=None):
        return self.module.state_dict(destination=result, prefix=f"{prefix}." if prefix else "")

    def load_state_dict(self, state_dict, *, prefix="", _internal=False):
        weights = {}
        for name, param in self.module.state_dict().items():
            key = _concat_prefix(prefix, name)
            weight = state_dict.pop(key)
            if weight.dtype != param.dtype:
                raise TypeError(f"{key}: expected {param.dtype}, got {weight.dtype}")
            weights[name] = weight
        self.module.load_state_dict(weights, assign=True)
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)

        # inv_freq is non-persistent and stays on meta after assign=True.
        # Build it once on CPU to match HF's FP32 rounding before moving it to the weights.
        with torch.device("cpu"):
            rotary = Qwen3_5VisionRotaryEmbedding(self.module.rotary_pos_emb.dim)
        self.module.rotary_pos_emb = rotary.to(self.module.pos_embed.weight.device)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        grid_thw = image_grid_thw.to(pixel_values.device)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw, self.module.num_grid_per_side, self.module.spatial_merge_size
        )
        # HF 5.14 accepts precomputed corners in [4, patches] order, bypassing its linspace rounding.
        return self.module(
            pixel_values, grid_thw=grid_thw, bilinear_indices=indices.T, bilinear_weights=weights.T
        ).pooler_output
