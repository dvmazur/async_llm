from __future__ import annotations

import glob
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, Iterator, Tuple

import safetensors
import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import cached_load_hf_config, div_ceil, download_hf_weight
from tqdm import tqdm

_SPLIT_DIM_0 = [".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".up_proj"]
_SPLIT_DIM_1 = [".o_proj", ".down_proj"]

# Merge groups: individual projections -> fused projection
_MERGE_GROUPS = {
    ".q_proj": (".qkv_proj", ("q", "k", "v")),
    ".k_proj": (".qkv_proj", ("q", "k", "v")),
    ".v_proj": (".qkv_proj", ("q", "k", "v")),
    ".gate_proj": (".gate_up_proj", ("gate", "up")),
    ".up_proj": (".gate_up_proj", ("gate", "up")),
}
_SLOT_NAMES = {
    ".q_proj": "q",
    ".k_proj": "k",
    ".v_proj": "v",
    ".gate_proj": "gate",
    ".up_proj": "up",
}
_EXPERT_PATTERN = re.compile(r"^(?P<prefix>.+\.experts)\.(?P<idx>\d+)\.(?P<name>.+)$")


def _shard_tensor(key: str, value: torch.Tensor, r: int, n: int, config):
    """Extract rank r's shard from a single tensor. Returns a contiguous copy."""
    if n == 1 or key.startswith("model.visual."):
        return value
    if ".linear_attn." in key:
        leaf = key.split(".linear_attn.", 1)[1]
        if leaf.startswith(("in_proj_qkv.", "conv1d.")):
            dims = [config.linear_key_dim, config.linear_key_dim, config.linear_value_dim]
            if key.endswith("_scale_inv"):
                dims = [d // 128 for d in dims]
            return torch.cat([part.chunk(n, dim=0)[r]
                              for part in value.split(dims, dim=0)], dim=0).contiguous()
        if leaf.startswith(("in_proj_z.", "in_proj_a.", "in_proj_b.", "A_log", "dt_bias")):
            return value.chunk(n, dim=0)[r].clone()
        if leaf.startswith("out_proj."):
            return value.chunk(n, dim=1)[r].clone()
        return value
    packed_key = key.removesuffix("_scale_inv").removesuffix(".weight")
    if packed_key.endswith(".experts.gate_up_proj"):
        # Qwen3.5-MoE checkpoints already pack all experts and both projections:
        # [experts, gate + up, hidden].  Shard gate and up independently so every
        # rank retains the fused [local_gate, local_up] layout expected by MoELayer.
        gate, up = value.chunk(2, dim=1)
        gate_shard = gate.chunk(n, dim=1)[r]
        up_shard = up.chunk(n, dim=1)[r]
        return torch.cat((gate_shard, up_shard), dim=1).contiguous()
    elif packed_key.endswith(".experts.down_proj"):
        # [experts, hidden, intermediate] is row-parallel over intermediate.
        return value.chunk(n, dim=2)[r].clone()
    elif any(key.count(sub) for sub in _SPLIT_DIM_0):
        is_kv_proj = any(key.count(sub) for sub in (".k_proj", ".v_proj"))
        num_kv_heads = config.num_kv_heads if is_kv_proj else None
        if is_kv_proj and num_kv_heads < n:
            head_dim = value.shape[0] // num_kv_heads
            head_idx = r * num_kv_heads // n
            return value[head_idx * head_dim : (head_idx + 1) * head_dim].clone()
        return value.chunk(n, dim=0)[r].clone()
    elif any(key.count(sub) for sub in _SPLIT_DIM_1):
        return value.chunk(n, dim=1)[r].clone()
    elif key.count("lm_head") or key.count("embed_tokens"):
        num_embeddings = value.shape[0]
        num_embeddings_per_partition = div_ceil(num_embeddings, n)
        vocab_start_idx = r * num_embeddings_per_partition
        vocab_end_idx = min((r + 1) * num_embeddings_per_partition, num_embeddings)
        shard = value[vocab_start_idx:vocab_end_idx, :].clone()
        # Equal shapes are required by all_gather, including a partial last shard.
        if shard.shape[0] < num_embeddings_per_partition:
            shard = torch.cat((shard, value.new_zeros(
                num_embeddings_per_partition - shard.shape[0], value.shape[1]
            )), dim=0)
        return shard
    else:
        return value


def _get_merge_info(key: str):
    """If key belongs to a merge group, return (merged_key, slot, all_slots). Else None."""
    for suffix, (fused_suffix, slots) in _MERGE_GROUPS.items():
        if key.count(suffix):
            return key.replace(suffix, fused_suffix), _SLOT_NAMES[suffix], slots
    return None


def _is_plus_one_norm(name: str) -> bool:
    """Identify raw Qwen3.5 ``(1 + weight)`` RMSNorm weights for diagnostics.
    The +1 is evaluated in FP32 by the layer, never folded into stored BF16.
    The gated ``linear_attn.norm`` keeps plain weights and is excluded."""
    return (
        name.endswith(".input_layernorm.weight")
        or name.endswith(".post_attention_layernorm.weight")
        or name.endswith(".q_norm.weight")
        or name.endswith(".k_norm.weight")
        or name == "model.norm.weight"
    )


def _get_expert_stack_info(key: str) -> tuple[str, int] | None:
    """Map an expert-scoped checkpoint key to the packed runtime key."""
    match = _EXPERT_PATTERN.match(key)
    if match is None:
        return None

    packed_name = match.group("name")
    if packed_name.endswith(".weight_scale_inv"):
        packed_name = packed_name.removesuffix(".weight_scale_inv") + "_scale_inv"
    elif packed_name.endswith(".weight"):
        packed_name = packed_name.removesuffix(".weight")
    return f"{match.group('prefix')}.{packed_name}", int(match.group("idx"))


def load_lora_deltas(
    adapter_path: str, device: torch.device
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Read standard PEFT factors as base weight name -> (B, A, scale)."""
    path = Path(adapter_path).expanduser()
    config = json.loads((path / "adapter_config.json").read_text())
    rank = config["r"]
    if type(rank) is not int or rank <= 0:
        raise ValueError(f"Invalid LoRA rank: {rank}")
    scale = config["lora_alpha"] / rank
    index = path / "adapter_model.safetensors.index.json"
    if index.is_file():
        files = sorted({path / name for name in json.loads(index.read_text())["weight_map"].values()})
    else:
        files = sorted(path.glob("adapter_model*.safetensors"))
    if not files or any(not file.is_file() for file in files):
        raise FileNotFoundError(f"Missing LoRA weights in {path}")

    factors: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for file in files:
        with safetensors.safe_open(str(file), framework="pt", device=str(device)) as handle:
            for key in handle.keys():
                match = re.fullmatch(r"(.+)\.lora_([AB])(\.[^.]+)?\.weight", key)
                if not match:
                    continue
                name, slot, adapter = match.groups("")
                name = name.removeprefix("base_model.model.").removeprefix("base_model.")
                name = name.replace("model.language_model.", "model.", 1)
                if name.startswith("layers."):
                    name = "model." + name
                pair = factors.setdefault((name + ".weight", adapter), {})
                if slot in pair:
                    raise ValueError(f"Duplicate LoRA factor: {key}")
                pair[slot] = handle.get_tensor(key).float()

    deltas = {}
    for (name, adapter), pair in factors.items():
        if len(pair) != 2:
            raise ValueError(f"Incomplete LoRA A/B pair for {name} (adapter {adapter or 'default'})")
        if name in deltas:
            raise ValueError(f"Multiple LoRA pairs target {name}")
        a, b = pair["A"], pair["B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"Invalid LoRA shapes for {name}: A={tuple(a.shape)}, B={tuple(b.shape)}, r={rank}")
        deltas[name] = (b, a, scale)
    if not deltas:
        raise ValueError(f"No LoRA A/B pairs found in {path}")
    return deltas


def load_weight(model_path: str, device: torch.device, *,
                quantization: str | None = None,
                lora_adapter_path: str | None = None) -> Iterator[Tuple[str, torch.Tensor]]:
    """Streaming weight loader. Yields (name, tensor) pairs already sharded, merged,
    and on device. Peak CPU memory: one full tensor + a small merge buffer."""
    from .config import ModelConfig
    from .qwen4_config import Qwen4Config

    if lora_adapter_path is not None and quantization is not None:
        raise ValueError("LoRA merge requires unquantized base weights")

    lora_deltas = load_lora_deltas(lora_adapter_path, device) if lora_adapter_path else {}
    model_folder = download_hf_weight(model_path)
    hf_config = cached_load_hf_config(model_path)
    config = ModelConfig.from_hf(hf_config)
    quant_config = getattr(hf_config, "quantization_config", None)
    if quantization not in (None, "fp8"):
        raise ValueError(f"Unsupported quantization: {quantization}")
    if quant_config and quantization is None:
        raise ValueError("Quantized checkpoint requires explicit quantization='fp8'")
    if quantization == "fp8":
        if (not isinstance(quant_config, Mapping)
                or quant_config.get("quant_method") != "fp8"
                or quant_config.get("fmt", "e4m3") != "e4m3"
                or quant_config.get("activation_scheme") != "dynamic"
                or quant_config.get("weight_block_size") != [128, 128]):
            raise ValueError("Expected serialized dynamic E4M3 weights with 128x128 block scales")
    files = glob.glob(f"{model_folder}/*.safetensors")
    files = [f for f in files if not f.endswith("consolidated.safetensors")] or files
    tp_info = get_tp_info()

    # Buffer for merge groups: merged_key -> {slot: tensor}
    merge_buf: Dict[str, Dict[str, torch.Tensor]] = {}
    expert_buf: Dict[str, Dict[int, torch.Tensor]] = {}
    host_shards = set()
    if isinstance(config, Qwen4Config):
        from .qwen4_weights import load_ram_tables

        yield from load_ram_tables(model_folder, config, consumed_shards=host_shards)
        files.sort()  # Pack adjacent expert shards before advancing to later layers.
    for file in tqdm(files, desc="Loading weights", disable=not tp_info.is_primary()):
        with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
            for name in f.keys():
                # Strip multimodal wrapper prefix, skip vision/projector weights
                if name.startswith(("vision_tower.", "multi_modal_projector.")):
                    continue
                # Qwen3.5 nests the LM under `model.language_model.` (flatten to `model.`),
                # keeps the vision tower under `model.visual.` (loaded into the vision tower
                # for multimodal builds, else skipped), and an MTP head `mtp.` (always skipped).
                if config.is_hybrid:
                    if name.startswith("mtp."):
                        continue
                    if name.startswith("model.visual.") and not config.is_multimodal:
                        continue
                if name in host_shards:
                    continue
                raw = f.get_tensor(name)
                if raw.dtype == torch.float8_e4m3fn and quantization != "fp8":
                    raise ValueError(f"FP8 weight requires quantization='fp8': {name}")
                if config.is_hybrid:
                    name = name.replace("model.language_model.", "model.", 1)
                name = name.removeprefix("language_model.")
                if name in lora_deltas:
                    b, a, scale = lora_deltas.pop(name)
                    if raw.shape != (b.shape[0], a.shape[1]):
                        raise ValueError(
                            f"LoRA shape mismatch for {name}: A={tuple(a.shape)}, "
                            f"B={tuple(b.shape)}, base={tuple(raw.shape)}"
                        )
                    delta = torch.matmul(b, a) * scale
                    raw = (raw.float() + delta).to(raw.dtype)
                tensor = _shard_tensor(name, raw, tp_info.rank, tp_info.size, config)
                del raw
                if (info := _get_merge_info(name)) is None:
                    out = (name, tensor)
                else:
                    merged_key, slot, all_slots = info
                    merge_buf.setdefault(merged_key, {})[slot] = tensor
                    if not all(s in merge_buf[merged_key] for s in all_slots):
                        continue
                    parts = [merge_buf[merged_key][s] for s in all_slots]
                    del merge_buf[merged_key]
                    out = (merged_key, torch.cat(parts, dim=0))

                if config.is_moe and (expert_info := _get_expert_stack_info(out[0])) is not None:
                    packed_key, expert_idx = expert_info
                    slots = expert_buf.setdefault(packed_key, {})
                    slots[expert_idx] = out[1]
                    if len(slots) != config.num_experts:
                        continue
                    experts = [slots[idx] for idx in range(config.num_experts)]
                    del expert_buf[packed_key]
                    yield packed_key, torch.stack(experts, dim=0)
                else:  # Normal dense model
                    yield out[0], out[1]

    if lora_deltas:
        raise ValueError(f"LoRA targets missing from base model: {sorted(lora_deltas)}")
    assert not merge_buf, f"Incomplete merge groups in checkpoint: {list(merge_buf.keys())}"
    assert not expert_buf, f"Incomplete expert tensors in checkpoint: {list(expert_buf.keys())}"
