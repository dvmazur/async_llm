"""Stock Transformers reference. Keep only the lexical embedding on CPU."""
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText

from .qwen38_forward import CASES


@torch.inference_mode()
def load_transformers(model_path):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    # Accelerate's CPU-offload hooks would move the *entire* table to CUDA per
    # call. Load with an explicit map, then leave the model's own n-gram lookup
    # to route the hashed IDs to CPU and move just the embeddings back.
    cpu_module = f"model.language_model.layers.{config.text_config.ple_layer_ids[0] - 1}.ple.ple_embedding.ngram_embedding"
    from unittest.mock import patch
    from transformers.integrations import accelerate as hf_accelerate

    with patch.object(hf_accelerate, "dispatch_model", lambda model, **kwargs: model):
        model, info = AutoModelForImageTextToText.from_pretrained(
            model_path, config=config, dtype=torch.bfloat16, attn_implementation="eager",
            device_map={"": 0, cpu_module: "cpu"}, local_files_only=True, use_kernels=False,
            output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("mismatched_keys"), info
    embedding = model.get_submodule(cpu_module)
    assert embedding.weight.device.type == "cpu" and embedding.weight.dtype == torch.float8_e4m3fn
    return model


@torch.inference_mode()
def run_transformers(model_path, output):
    model = load_transformers(model_path)
    for i, (prompt, teacher) in enumerate(CASES):
        out = model(input_ids=torch.tensor([prompt], device="cuda"), use_cache=True, logits_to_keep=1)
        values = [out.logits[0, -1].float().cpu()]
        for token in teacher[:-1]:
            out = model(input_ids=torch.tensor([[token]], device="cuda"),
                        past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            values.append(out.logits[0, -1].float().cpu())
        torch.save(torch.stack(values), Path(output) / f"transformers-{i}.pt")
