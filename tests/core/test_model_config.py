"""Configuration dispatch must also work without constructing a model."""

from collections.abc import Mapping
from dataclasses import replace

import pytest
from minisgl.models import register
from minisgl.models.config import ModelConfig, MSglQwen3_5Config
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


def test_raw_config_preserves_nested_mappings():
    data = {"text_config": {"rope_parameters": {"rope_theta": 10000}, "other": [{"dim": 4}]}}
    config = _RawConfig(**data)
    assert isinstance(config.text_config, Mapping)
    assert dict(config.text_config.rope_parameters) == {"rope_theta": 10000}
    assert config["text_config"].get("other")[0].dim == 4
    assert config.to_dict() == data
