import importlib
from dataclasses import dataclass

from transformers import PreTrainedConfig

from .base import BaseLLMModel
from .config import ModelConfig, MSglQwen3_5Config
from .qwen4_config import Qwen4Config


@dataclass(frozen=True)
class ModelEntry:
    module: str
    model_cls: str
    config_cls: type[ModelConfig]


_MODEL_REGISTRY = {
    "Qwen4ExpForConditionalGeneration": ModelEntry(".qwen4", "Qwen4ForCausalLM", Qwen4Config),
    "Qwen4MoeForConditionalGeneration": ModelEntry(".qwen4", "Qwen4ForCausalLM", Qwen4Config),
    "LlamaForCausalLM": ModelEntry(".llama", "LlamaForCausalLM", ModelConfig),
    "Qwen2ForCausalLM": ModelEntry(".qwen2", "Qwen2ForCausalLM", ModelConfig),
    "Qwen3ForCausalLM": ModelEntry(".qwen3", "Qwen3ForCausalLM", ModelConfig),
    "Qwen3MoeForCausalLM": ModelEntry(".qwen3_moe", "Qwen3MoeForCausalLM", ModelConfig),
    "Qwen3_5ForConditionalGeneration": ModelEntry(".qwen3_5", "Qwen3_5ForCausalLM", MSglQwen3_5Config),
    "Qwen3_5ForCausalLM": ModelEntry(".qwen3_5", "Qwen3_5ForCausalLM", MSglQwen3_5Config),
    "Qwen3_5MoeForCausalLM": ModelEntry(
        ".qwen3_5_moe", "Qwen3_5MoeForCausalLM", MSglQwen3_5Config
    ),
    "Qwen3_5MoeForConditionalGeneration": ModelEntry(
        ".qwen3_5_moe", "Qwen3_5MoeForCausalLM", MSglQwen3_5Config
    ),
    "MistralForCausalLM": ModelEntry(".mistral", "MistralForCausalLM", ModelConfig),
    "Mistral3ForConditionalGeneration": ModelEntry(".mistral", "MistralForCausalLM", ModelConfig),
}


def resolve_config_class(hf_config: PreTrainedConfig) -> type[ModelConfig]:
    text = getattr(hf_config, "text_config", None)
    architectures = getattr(text, "architectures", None) or getattr(hf_config, "architectures", None)
    entry = _MODEL_REGISTRY.get(architectures[0]) if architectures else None
    return entry.config_cls if entry else ModelConfig


def get_model_class(model_architecture: str, model_config: ModelConfig) -> BaseLLMModel:
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {model_architecture} not supported")
    entry = _MODEL_REGISTRY[model_architecture]
    module = importlib.import_module(entry.module, package=__package__)
    model_cls = getattr(module, entry.model_cls)
    return model_cls(model_config)


__all__ = ["get_model_class", "resolve_config_class"]
