"""Stock Transformers reference. Keep only the lexical embedding on CPU."""
from pathlib import Path

import torch
from transformers import AutoConfig

from .qwen4_forward import BRANCHES


@torch.inference_mode()
def load_transformers(model_path):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    from .qwen4 import load_transformers_model

    model, info = load_transformers_model(model_path, config)
    assert not info.get("missing_keys") and not info.get("mismatched_keys"), info
    return model.eval()


@torch.inference_mode()
def _teacher_forced(model, ids, teacher, prefix_length=0):
    cache = None
    if prefix_length:
        # Compute the shared prefix once before forking. Running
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


def run_transformers(model_path, output, cases):
    model = load_transformers(model_path)
    output = Path(output)
    for i, (prompt, teacher) in cases.items():
        ids = torch.tensor([prompt], device="cuda")
        tokens = torch.tensor([teacher], device="cuda")
        torch.save(_teacher_forced(model, ids, tokens)[0], output / f"transformers-{i}.pt")
        torch.save(_teacher_forced(model, ids, tokens, 5)[0], output / f"transformers-split-{i}.pt")

    prompts, teachers = zip(*(cases[name] for name in BRANCHES), strict=True)
    rows = _teacher_forced(model, torch.tensor(prompts, device="cuda"),
                           torch.tensor(teachers, device="cuda"), 2)
    for i, logits in zip(BRANCHES, rows, strict=True):
        torch.save(logits.clone(), output / f"transformers-branched-{i}.pt")
