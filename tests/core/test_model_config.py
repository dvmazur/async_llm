"""Configuration dispatch must also work without constructing a model."""

from collections.abc import Mapping
from dataclasses import replace
from unittest.mock import patch

import pytest
from minisgl.models import register
from minisgl.models.config import ModelConfig, MSglQwen3_5Config
from minisgl.models.qwen4_config import Qwen4Config
from minisgl.utils.hf import _RawConfig
from transformers import Qwen3Config, Qwen3_5Config, Qwen3_5TextConfig


def test_dense_config_with_layer_types():
    hf = Qwen3Config(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2)
    config = ModelConfig.from_hf(hf)
    assert type(config) is ModelConfig
    assert not config.is_hybrid
    assert (config.num_kv_layers, config.num_linear_layers) == (2, 0)


@pytest.mark.parametrize("multimodal", [False, True])
def test_hybrid_config_from_checkpoint(multimodal):
    text = Qwen3_5TextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
    )
    if multimodal:
        hf = Qwen3_5Config(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text)
    else:
        hf = text
        hf.architectures = ["Qwen3_5ForCausalLM"]

    config = ModelConfig.from_hf(hf)
    assert isinstance(config, MSglQwen3_5Config)
    assert config.architectures == hf.architectures
    assert config.is_multimodal == multimodal
    assert config.is_hybrid
    assert (config.num_kv_layers, config.num_linear_layers) == (1, 1)
    assert (config.linear_key_dim, config.linear_value_dim, config.linear_conv_dim) == (128, 512, 768)

    dense = replace(config, layer_types=("full_attention", "full_attention"))
    assert not dense.is_hybrid
    assert (dense.num_kv_layers, dense.num_linear_layers) == (2, 0)


def test_standalone_text_config_uses_explicit_class():
    text = Qwen3_5TextConfig(num_hidden_layers=1, layer_types=["linear_attention"])
    assert not text.architectures
    assert type(ModelConfig.from_hf(text)) is ModelConfig
    config = MSglQwen3_5Config.from_hf(text)
    assert config.architectures == text.architectures
    assert config.num_linear_layers == 1


def test_unknown_architecture_is_rejected_at_model_creation():
    config = ModelConfig.from_hf(Qwen3Config(architectures=["UnknownModel"]))
    with pytest.raises(ValueError, match="UnknownModel"):
        register.get_model_class(config.architectures[0], config)


@pytest.mark.parametrize(
    "architecture,model_type",
    [
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp_text"),
        ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text"),
    ],
)
def test_qwen4_raw_checkpoint_config(architecture, model_type):
    # Transformers 5.14 reads these checkpoints through Mini's raw JSON fallback.
    hf = _RawConfig(
        architectures=[architecture],
        quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
        text_config=dict(
            model_type=model_type, num_hidden_layers=2, num_attention_heads=4,
            hidden_size=64, vocab_size=256, hidden_act="silu", output_gate_type="sigmoid",
            max_position_embeddings=4096, rms_norm_eps=1e-6, num_experts=8,
            rope_parameters={"rope_theta": 10000, "partial_rotary_factor": 0.25},
            layer_types=["linear_attention", "full_attention"],
            hc_count=4, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
            ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3,
            heads_per_ngram=2, ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=4,
            split_ngram_parts=2, eos_token_id=1,
        ),
    )
    with patch.object(register, "resolve_config_class", wraps=register.resolve_config_class) as resolve:
        config = ModelConfig.from_hf(hf)
        assert Qwen4Config.from_hf(hf.text_config).quant_method is None
        resolve.assert_called_once_with(hf)

    assert isinstance(config, Qwen4Config)
    assert isinstance(config, MSglQwen3_5Config)
    assert config.layer_types == ("linear_attention", "indexed_attention")
    assert (config.num_linear_layers, config.num_kv_layers) == (1, 1)
    assert config.is_moe and config.norm_topk_prob
    assert config.quant_method == "fp8" and config.weight_block_size == 128
    assert config.partial_rotary_factor == 0.25
    assert config.ple_layer_ids == (2,)
    assert config.output_gate_type == "sigmoid"


def test_raw_config_preserves_nested_mappings():
    data = {"text_config": {"rope_parameters": {"rope_theta": 10000}, "other": [{"dim": 4}]}}
    config = _RawConfig(**data)
    assert isinstance(config.text_config, Mapping)
    assert dict(config.text_config.rope_parameters) == {"rope_theta": 10000}
    assert config["text_config"].get("other")[0].dim == 4
    assert config.to_dict() == data
