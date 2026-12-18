from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from transformers import PreTrainedConfig


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None


@dataclass(frozen=True)
class VisionConfig:
    """Qwen3.5 vision-tower config (ViT). Present only for the multimodal path."""

    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    out_hidden_size: int
    num_position_embeddings: int
    hidden_act: str


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]
    # Attention and multimodal extensions.
    partial_rotary_factor: float = 1.0
    attn_output_gate: bool = False
    mrope_section: tuple[int, ...] | None = None
    vision_config: VisionConfig | None = None
    image_token_id: int = -1
    video_token_id: int = -1
    vision_start_token_id: int = -1
    vision_end_token_id: int = -1
    # Serialized square FP8 blocks are indivisible when partitioning MLPs.
    weight_block_size: int = 1

    @property
    def is_multimodal(self) -> bool:
        return self.vision_config is not None

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def is_hybrid(self) -> bool:
        return False

    @property
    def num_kv_layers(self) -> int:
        return self.num_layers

    @property
    def num_linear_layers(self) -> int:
        return 0

    @classmethod
    def from_hf(cls, config: PreTrainedConfig) -> ModelConfig:
        """Infer the config class unless the caller explicitly chose a subclass."""
        if cls is ModelConfig:
            from .register import resolve_config_class

            cls = resolve_config_class(config)
        return cls._from_hf(config)

    @classmethod
    def _from_hf(cls, config: PreTrainedConfig) -> ModelConfig:
        top = config  # original (multimodal) config, before swapping to text_config
        if hasattr(config, "text_config") and config.text_config is not None:
            config = config.text_config
            for attr in ("architectures", "rope_parameters"):
                if not getattr(config, attr, None) and getattr(top, attr, None):
                    setattr(config, attr, getattr(top, attr))

        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "llama")
        num_experts = getattr(config, "num_local_experts", None) or getattr(
            config, "num_experts", 0
        )
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)
        shared_expert_intermediate_size = getattr(
            config, "shared_expert_intermediate_size", 0
        )
        # Qwen3.5-MoE intentionally does not expose ``norm_topk_prob`` in its HF
        # config, but its router always renormalizes the selected softmax scores.
        norm_topk_prob = getattr(
            config, "norm_topk_prob", model_type == "qwen3_5_moe_text"
        )
        architectures = getattr(config, "architectures", ["LlamaForCausalLM"])

        # Rope: Qwen3.5 nests under `rope_parameters`; Llama/Qwen use a direct `rope_theta`; Mistral uses `rope_scaling`
        rope_params = getattr(config, "rope_parameters", None)
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        mrope_section = None
        if rope_params is not None:
            rope_params = dict(rope_params)
            rope_theta = rope_params.get("rope_theta")
            partial_rotary_factor = rope_params.get("partial_rotary_factor", partial_rotary_factor)
            # mrope_* describe the position-id layout, not rope scaling (transformers keeps
            # them out of rope validation), so strip them from the scaling dict.
            ms = rope_params.get("mrope_section", None)
            mrope_section = tuple(ms) if ms is not None else None
            rope_params.get("mrope_interleaved", None)
            # What remains is the scaling spec, e.g. {"rope_type": "yarn", "factor": 4.0, ...}.
            rope_scaling = (
                rope_params if rope_params.get("rope_type", "default") != "default" else None
            )
        else:
            rope_scaling = getattr(config, "rope_scaling", None)
            rope_theta = getattr(config, "rope_theta", None) or rope_scaling["rope_theta"]

        # Vision tower + multimodal token ids (from the top-level multimodal config).
        vc = getattr(top, "vision_config", None)
        vision_config = None
        if vc is not None:
            vision_config = VisionConfig(
                depth=vc.depth,
                hidden_size=vc.hidden_size,
                num_heads=vc.num_heads,
                intermediate_size=vc.intermediate_size,
                in_channels=getattr(vc, "in_channels", 3),
                patch_size=vc.patch_size,
                temporal_patch_size=vc.temporal_patch_size,
                spatial_merge_size=vc.spatial_merge_size,
                out_hidden_size=vc.out_hidden_size,
                num_position_embeddings=vc.num_position_embeddings,
                hidden_act=getattr(vc, "hidden_act", "gelu_pytorch_tanh"),
            )

        return ModelConfig(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            # Sparse Qwen3.5-MoE layers have no dense ``intermediate_size``.
            intermediate_size=getattr(config, "intermediate_size", 0),
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                scaling=rope_scaling,
            ),
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            model_type=model_type,
            architectures=architectures,
            partial_rotary_factor=partial_rotary_factor,
            attn_output_gate=getattr(config, "attn_output_gate", False),
            mrope_section=mrope_section,
            vision_config=vision_config,
            image_token_id=getattr(top, "image_token_id", -1),
            video_token_id=getattr(top, "video_token_id", -1),
            vision_start_token_id=getattr(top, "vision_start_token_id", -1),
            vision_end_token_id=getattr(top, "vision_end_token_id", -1),
            weight_block_size=(getattr(top, "quantization_config", None) or {}).get(
                "weight_block_size", [1, 1]
            )[0],
        )


@dataclass(frozen=True, kw_only=True)
class MSglQwen3_5Config(ModelConfig):
    layer_types: tuple[str, ...] | None = None
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0

    @property
    def is_hybrid(self) -> bool:
        return self.layer_types is not None and "linear_attention" in self.layer_types

    @property
    def num_kv_layers(self) -> int:
        """Number of layers that own a real KV cache (full-attention layers)."""
        if self.layer_types is None:
            return self.num_layers
        return sum(t in ("full_attention", "indexed_attention") for t in self.layer_types)

    @property
    def num_linear_layers(self) -> int:
        if self.layer_types is None:
            return 0
        return sum(t == "linear_attention" for t in self.layer_types)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @classmethod
    def _from_hf(cls, config: PreTrainedConfig) -> MSglQwen3_5Config:
        base = super()._from_hf(config)
        config = getattr(config, "text_config", None) or config
        layer_types = getattr(config, "layer_types", None)
        return MSglQwen3_5Config(
            **vars(base),
            layer_types=tuple(layer_types) if layer_types is not None else None,
            linear_num_key_heads=getattr(config, "linear_num_key_heads", 0),
            linear_num_value_heads=getattr(config, "linear_num_value_heads", 0),
            linear_key_head_dim=getattr(config, "linear_key_head_dim", 0),
            linear_value_head_dim=getattr(config, "linear_value_head_dim", 0),
            linear_conv_kernel_dim=getattr(config, "linear_conv_kernel_dim", 0),
        )
