from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

import safetensors
import torch


_LORA_SUFFIX = re.compile(r"\.lora_([AB])(?:\.[^.]+)?\.weight$")


def load_lora_deltas(adapter_path: str) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Load a standard PEFT LoRA adapter as base-weight deltas (B, A, scale)."""
    path = Path(os.path.expanduser(adapter_path))
    if not path.is_dir():
        raise ValueError(f"LoRA adapter path must be a local directory: {adapter_path}")
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing LoRA adapter config: {config_path}")
    config = json.loads(config_path.read_text())
    if config.get("peft_type", "LORA").upper() != "LORA":
        raise ValueError("Only PEFT LoRA adapters are supported")
    if config.get("use_dora", False) or config.get("fan_in_fan_out", False):
        raise ValueError("DoRA and fan_in_fan_out adapters are not supported")
    if config.get("bias", "none") != "none" or config.get("modules_to_save"):
        raise ValueError("LoRA bias and modules_to_save are not supported")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if type(rank) is not int or rank <= 0 or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("LoRA adapter config requires positive integer r and positive lora_alpha")
    if config.get("use_rslora", False):
        raise ValueError("Rank-stabilized LoRA is not supported")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Per-module rank or alpha patterns are not supported")

    index_path = path / "adapter_model.safetensors.index.json"
    if index_path.is_file():
        shard_names = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
        files = [path / name for name in shard_names]
    else:
        files = sorted(path.glob("adapter_model*.safetensors"))
    if not files or any(not file.is_file() for file in files):
        raise ValueError(f"No adapter_model safetensors found in {path}")

    factors: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for file in files:
        with safetensors.safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = _LORA_SUFFIX.search(key)
                if match is None:
                    raise ValueError(f"Unsupported LoRA adapter tensor: {key}")
                slot = match.group(1)
                base_name = key[: match.start()]
                if base_name.startswith("base_model.model."):
                    base_name = base_name[len("base_model.model."):]
                elif base_name.startswith("base_model."):
                    base_name = base_name[len("base_model."):]
                base_name = base_name.replace("model.language_model.", "model.", 1)
                if base_name.startswith("layers."):
                    base_name = "model." + base_name
                if base_name in factors and slot in factors[base_name]:
                    raise ValueError(f"Duplicate LoRA {slot} weights for {base_name}")
                factors[base_name][slot] = handle.get_tensor(key)

    if not factors:
        raise ValueError(f"No LoRA A/B weights found in {path}")
    result = {}
    for name, pair in factors.items():
        if pair.keys() != {"A", "B"}:
            raise ValueError(f"LoRA adapter has incomplete A/B weights for {name}")
        a, b = pair["A"].float(), pair["B"].float()
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"Invalid LoRA A/B shapes for {name}: {tuple(a.shape)}, {tuple(b.shape)}")
        result[name + ".weight"] = (b, a, float(alpha) / rank)
    return result

