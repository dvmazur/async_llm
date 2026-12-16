"""Qwen4 and Flash-Next adapters for the common FP8 tests.

Keep imports local: the two reference workers run outside Mini's environment.
"""
from dataclasses import replace
from functools import cache
from pathlib import Path
from unittest.mock import patch


MODEL_TYPES = ("qwen4_exp", "qwen4_moe")


@cache
def checkpoint_type(model_path):
    # Raw metadata also works where AutoConfig has no registered Qwen4 class.
    from transformers import PretrainedConfig

    raw, _ = PretrainedConfig.get_config_dict(model_path)
    return raw.get("model_type")


def is_qwen4(model_path):
    return checkpoint_type(model_path) in MODEL_TYPES


def sglang_kwargs(model_path):
    model_type = checkpoint_type(model_path)
    if model_type not in MODEL_TYPES:
        return {}
    # Avoid order-dependent atomic sums in SGLang's fused_hc_mix on short batches.
    options = {"ple_offload_embedding": True, "enable_deterministic_inference": True}
    if model_type == "qwen4_moe" and Path(model_path).is_dir():
        options["trust_remote_code"] = True
    return options


def load_transformers_model(model_path, config):
    """Keep only the large FP8 n-gram tables in host memory."""
    import torch
    from transformers import AutoModelForImageTextToText
    from transformers.integrations import accelerate as hf_accelerate

    tables = [
        f"model.language_model.layers.{layer - 1}.ple.ple_embedding.ngram_embedding"
        for layer in config.text_config.ple_layer_ids
    ]
    # Accelerate's dispatch hooks would move the entire table to CUDA on every
    # lookup. The model already moves only the selected rows to the GPU.
    with patch.object(hf_accelerate, "dispatch_model", lambda model, **kwargs: model):
        model, info = AutoModelForImageTextToText.from_pretrained(
            model_path, config=config, dtype=torch.bfloat16, attn_implementation="eager",
            device_map={"": 0, **{name: "cpu" for name in tables}},
            local_files_only=True, use_kernels=False, output_loading_info=True,
        )
    for name in tables:
        weight = model.get_submodule(name).weight
        assert weight.device.type == "cpu" and weight.dtype == torch.float8_e4m3fn, name
    return model, info


def observe_grouped_mm(counts):
    """Count the FP8 grouped matmuls actually executed by Transformers 5.14 experts."""
    import torch
    from minisgl.core import get_global_ctx
    from transformers.integrations import finegrained_fp8

    kernel = finegrained_fp8.load_finegrained_fp8_kernel()

    def observed(x, weight, scale, *args, **kwargs):
        assert weight.dtype == torch.float8_e4m3fn and scale is not None
        batch = get_global_ctx().batch
        phase = "mixed" if batch.is_mixed else "prefill" if batch.is_prefill else "decode"
        counts[phase] += 1
        return kernel.grouped_matmul(x, weight, scale, *args, **kwargs)

    instrumented = replace(kernel, grouped_matmul=observed)
    return patch.object(finegrained_fp8, "load_finegrained_fp8_kernel", new=lambda: instrumented)
