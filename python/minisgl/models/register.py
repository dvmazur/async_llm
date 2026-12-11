import importlib

from .config import ModelConfig

_QWEN4 = (".qwen4_exp", "Qwen4ExpForCausalLM")

_MODEL_REGISTRY = {
    "Qwen4ExpForConditionalGeneration": _QWEN4,
    "Qwen4MoeForConditionalGeneration": _QWEN4,
    "LlamaForCausalLM": (".llama", "LlamaForCausalLM"),
    "Qwen2ForCausalLM": (".qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
    "Qwen3MoeForCausalLM": (".qwen3_moe", "Qwen3MoeForCausalLM"),
    "Qwen3_5ForConditionalGeneration": (".qwen3_5", "Qwen3_5ForCausalLM"),
    "Qwen3_5ForCausalLM": (".qwen3_5", "Qwen3_5ForCausalLM"),
    "Qwen3_5MoeForConditionalGeneration": (".qwen3_5_moe", "Qwen3_5MoeForCausalLM"),
    "MistralForCausalLM": (".mistral", "MistralForCausalLM"),
    "Mistral3ForConditionalGeneration": (".mistral", "MistralForCausalLM"),
}


def uses_qwen4_adapter(architecture: str | None) -> bool:
    return _MODEL_REGISTRY.get(architecture) == _QWEN4


def resolve_model_class(model_architecture: str):
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {model_architecture} not supported")
    module_path, class_name = _MODEL_REGISTRY[model_architecture]
    module = importlib.import_module(module_path, package=__package__)
    model_cls = getattr(module, class_name)
    return model_cls


def get_model_class(model_architecture: str, model_config: ModelConfig, hf_config=None):
    model_cls = resolve_model_class(model_architecture)
    if uses_qwen4_adapter(model_architecture):
        return model_cls(model_config, hf_config)
    return model_cls(model_config)


__all__ = ["get_model_class"]
