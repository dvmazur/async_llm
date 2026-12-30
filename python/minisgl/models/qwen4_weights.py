"""Assemble the FP8 lexical table in host RAM directly from the indexed shards."""
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open


def load_ram_tables(directory, config, *, consumed_shards=None, pin_memory=False):
    directory = Path(directory)
    mapping = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    tables = {}
    for name, file in mapping.items():
        match = re.fullmatch(r"(model\.language_model\..*\.ngram_embedding)\.shard_(\d+)\.weight", name)
        if match:
            tables.setdefault(match[1], []).append((int(match[2]), file, name))
    if len(tables) != len(config.ple_layer_ids):
        raise ValueError("Missing Flash-Next lexical table")
    for prefix, parts in tables.items():
        parts.sort()
        if [p[0] for p in parts] != list(range(config.split_ngram_parts)):
            raise ValueError(f"Incomplete n-gram shards for {prefix}")
        shapes = []
        for _, file, name in parts:
            with safe_open(directory / file, framework="pt", device="cpu") as f:
                shapes.append(f.get_slice(name).get_shape())
        table = torch.empty(sum(s[0] for s in shapes), shapes[0][1],
                            device="cpu", dtype=torch.float8_e4m3fn, pin_memory=pin_memory)
        offset = 0
        for _, file, name in parts:
            with safe_open(directory / file, framework="pt", device="cpu") as f:
                rows = f.get_tensor(name)
                if rows.dtype != table.dtype:
                    raise ValueError(f"Expected E4M3 PLE weights in {name}")
                table[offset:offset + len(rows)].copy_(rows)
                offset += len(rows)
        if consumed_shards is not None:
            consumed_shards.update(name for _, _, name in parts)
        yield prefix.replace("model.language_model.", "model.", 1) + ".weight", table
