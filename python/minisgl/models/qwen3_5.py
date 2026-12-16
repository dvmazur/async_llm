from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .qwen3_5_attn import Qwen3_5Attention
from .qwen3_5_delta import Qwen3_5GatedDeltaNet
from .qwen3_5_mrope import get_rope_index
from .utils import GatedMLP

if TYPE_CHECKING:
    from .config import MSglQwen3_5Config


class Qwen3_5DecoderLayer(BaseOP):
    mlp_cls = GatedMLP

    def __init__(self, config: MSglQwen3_5Config, layer_id: int, kv_idx: int, linear_idx: int):
        assert config.layer_types is not None
        if config.layer_types[layer_id] == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, linear_idx)
            self._is_linear = True
        else:
            self.self_attn = Qwen3_5Attention(config, kv_idx)
            self._is_linear = False
        self.mlp = self.mlp_cls(config)
        self.input_layernorm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps, weight_plus_one=True)
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size, eps=config.rms_norm_eps, weight_plus_one=True
        )
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None, mrope_positions: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        if self._is_linear:
            x = self.linear_attn.forward(x)
        else:
            x = self.self_attn.forward(x, mrope_positions)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


# Share image embedding placement and mRoPE positions across Qwen3.5, Qwen4 and Flash-Next.
def multimodal_embeddings(model, input_ids, pixel_values, image_grid_thw, mm_token_type_ids):
    x = model.embed_tokens.forward(input_ids)
    assert (pixel_values is None) == (image_grid_thw is None)
    batch = get_global_ctx().batch
    # The caller (SharedCacheSession) may have precomputed the positions in the
    # write block's frame -- they are then already offset past whatever the block
    # held, which zero-based ``get_rope_index`` output cannot express.
    mrope_positions: torch.Tensor | None = batch.mrope_positions
    # Tower output either arrives precomputed (chunked prefill, which slices it per
    # chunk) or is produced here.  Embeddings scatter into the image-token positions
    # in order, so several requests' images concatenate like several images of one.
    image_embeds = batch.image_embeds
    if image_embeds is None and pixel_values is not None:
        image_embeds = model.visual.forward(pixel_values, image_grid_thw)  # (n_img, hidden)
    if image_embeds is not None:
        assert mm_token_type_ids is not None
        image_mask = mm_token_type_ids == 1  # 0 - text, 1 - image, 2 - video, etc
        if batch.image_embeds_token_aligned:
            x = torch.where(image_mask[:, None], image_embeds.to(x.dtype), x)
        else:
            x = x.clone()
            x[image_mask] = image_embeds.to(x.dtype)
        if mrope_positions is None:
            assert pixel_values is not None, "precomputed embeds need mrope_positions"
            # This fallback reads the batch as ONE sequence: get_rope_index knows
            # no request boundaries and mrope_span_override is a single scalar.
            # A batch must therefore arrive with per-request positions already
            # computed (``SharedCacheSession.prefill_batch`` always does).
            assert batch.size == 1, (
                "batching multimodal prefills requires precomputed mrope_positions"
            )
            spatial_merge_size = model.config.vision_config.spatial_merge_size
            mrope_positions = get_rope_index(
                input_ids, mm_token_type_ids, spatial_merge_size, image_grid_thw
            )
            batch.mrope_span_override = int(mrope_positions.max().item()) + 1
    return x, mrope_positions


class Qwen3_5Model(BaseOP):
    decoder_layer_cls = Qwen3_5DecoderLayer

    def __init__(self, config: MSglQwen3_5Config):
        assert config.layer_types is not None
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        if config.is_multimodal:
            from .qwen3_5_vision import Qwen3_5VisionModel

            assert config.vision_config.out_hidden_size == config.hidden_size, (
                "vision out_hidden_size must equal LM hidden_size for the embed scatter"
            )
            self.visual = Qwen3_5VisionModel(config.vision_config)
        layers = []
        kv_idx = linear_idx = 0
        for layer_id in range(config.num_layers):
            layers.append(self.decoder_layer_cls(config, layer_id, kv_idx, linear_idx))
            if config.layer_types[layer_id] == "linear_attention":
                linear_idx += 1
            else:
                kv_idx += 1
        self.layers = OPList(layers)
        self.norm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps, weight_plus_one=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x, mrope_positions = multimodal_embeddings(
            self, input_ids, pixel_values, image_grid_thw, mm_token_type_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual, mrope_positions)
        return self.norm.forward(x, residual)[0]


class Qwen3_5ForCausalLM(BaseLLMModel):
    model_cls = Qwen3_5Model

    def __init__(self, config: MSglQwen3_5Config):
        self.model = self.model_cls(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        output = self.model.forward(
            batch.input_ids,
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=batch.mm_token_type_ids,
        )
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["Qwen3_5DecoderLayer", "Qwen3_5Model", "Qwen3_5ForCausalLM"]
