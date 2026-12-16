"""Checkpoint parameters shared by Flash-Next and Qwen4 MoE."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedConfig

from .config import MSglQwen3_5Config


@dataclass(frozen=True, kw_only=True)
class Qwen4Config(MSglQwen3_5Config):
    hc_count: int
    hc_lowrank: int
    output_gate_type: str
    quant_method: str | None

    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int

    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    eos_token_id: int | None

    @classmethod
    def _from_hf(cls, config: PreTrainedConfig) -> Qwen4Config:
        base = super()._from_hf(config)
        text = getattr(config, "text_config", None) or config
        quantization = getattr(config, "quantization_config", None) or {}
        eos = getattr(text, "eos_token_id", None)

        # Both checkpoints serialize indexed attention as full_attention.
        layers = base.layer_types
        if layers is None:
            interval = getattr(text, "full_attention_interval", 4)
            layers = tuple(
                "indexed_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(base.num_layers)
            )
        common = vars(base).copy()
        common["layer_types"] = tuple(
            "indexed_attention" if layer == "full_attention" else layer for layer in layers
        )
        common["norm_topk_prob"] = getattr(text, "norm_topk_prob", True)
        return Qwen4Config(
            **common,
            hc_count=text.hc_count,
            hc_lowrank=text.hc_lowrank,
            output_gate_type=getattr(text, "output_gate_type", None) or base.hidden_act,
            quant_method=quantization.get("quant_method"),
            indexer_n_heads=text.indexer_n_heads,
            indexer_kv_heads=text.indexer_kv_heads,
            indexer_head_dim=text.indexer_head_dim,
            indexer_budget=text.indexer_budget,
            indexer_compress_ratio=text.indexer_compress_ratio,
            ple_layer_ids=tuple(sorted(set(getattr(text, "ple_layer_ids", None) or ()))),
            ple_embed_dim=getattr(text, "ple_embed_dim", None) or base.hidden_size,
            ple_conv_kernel_size=text.ple_conv_kernel_size,
            ngram_size=text.ngram_size,
            heads_per_ngram=text.heads_per_ngram,
            ngram_vocab_size_base=text.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by=text.make_ngram_vocab_size_divisible_by,
            split_ngram_parts=text.split_ngram_parts,
            eos_token_id=eos[0] if isinstance(eos, list) else eos,
        )
