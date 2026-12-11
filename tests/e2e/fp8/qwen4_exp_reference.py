"""Stock Transformers reference. Keep only the lexical embedding on CPU."""
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText

from .qwen4_exp_forward import CASES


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
def _teacher_forced(model, ids, teacher, prefix_length=0):
    cache = None
    if prefix_length:
        # Dangerous! Compute the shared prefix once before forking. Running
        # even identical prefixes as a batch can change the FP8 forward.
        prefix = ids[:1, :prefix_length]
        assert torch.equal(ids[:, :prefix_length], prefix.expand(len(ids), -1))
        cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        if len(ids) > 1:
            beam = torch.zeros(len(ids), device=ids.device, dtype=torch.long)
            cache.reorder_cache(beam)
        ids = ids[:, prefix_length:]
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    values = [out.logits[:, -1].float().cpu()]
    for tokens in teacher[:, :-1].unbind(dim=1):
        out = model(input_ids=tokens[:, None], past_key_values=out.past_key_values,
                    use_cache=True, logits_to_keep=1)
        values.append(out.logits[:, -1].float().cpu())
    return torch.stack(values, dim=1)


def run_transformers(model_path, output):
    model = load_transformers(model_path)
    output = Path(output)
    for i, (prompt, teacher) in enumerate(CASES):
        ids = torch.tensor([prompt], device="cuda")
        tokens = torch.tensor([teacher], device="cuda")
        torch.save(_teacher_forced(model, ids, tokens)[0], output / f"transformers-{i}.pt")
        torch.save(_teacher_forced(model, ids, tokens, 5)[0], output / f"transformers-split-{i}.pt")

    prompts, teachers = zip(*CASES[2:])
    rows = _teacher_forced(model, torch.tensor(prompts, device="cuda"),
                           torch.tensor(teachers, device="cuda"), 2)
    for i, logits in enumerate(rows, start=2):
        torch.save(logits.clone(), output / f"transformers-branched-{i}.pt")
