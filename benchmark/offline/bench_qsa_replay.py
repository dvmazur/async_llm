"""Time one BF16 Qwen4 attention layer on a prepared replay, including autograd.

Inputs are a local Hugging Face config, the state_dict of self_attn (without
the layer prefix) and a tensor of layer inputs [T, hidden] in trace.order.
The optional JSON trace must be in Trace.from_dict format. Default is causal.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from minisgl.training.attention.qsa import QSAReplayPlan, build_qsa_replay_plan
from minisgl.training.attention.qsa_indexer import IndexBackend, select_qsa_groups
from minisgl.training.attention.qsa_layer import replay_qsa
from minisgl.training.trace import ForwardBatch, ForwardRequest, Trace
from safetensors.torch import load_file
from torch import Tensor, nn


def load_layer(config_dir: Path, weights: Path) -> tuple[nn.Module, Tensor]:
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextAttention,
        Qwen4MoeTextRotaryEmbedding,
    )

    config = AutoConfig.from_pretrained(config_dir, local_files_only=True).text_config
    with torch.device("meta"):
        layer = Qwen4MoeTextAttention(config, config.layer_types.index("indexed_attention"))
    layer.load_state_dict(load_file(weights, device="cuda:0"), assign=True)
    layer.indexer.requires_grad_(False)
    return layer, Qwen4MoeTextRotaryEmbedding(config).inv_freq.cuda()


def text_trace(n: int, fork: bool = False) -> Trace:
    """Use a deliberately unaligned common prefix for the two-worker case."""
    prefix = n // 2 + 1 if fork else n
    prompt = ForwardRequest((1,) * prefix, 0, 0, ((0, 0),))
    batches = [ForwardBatch(0, "prefill", (prompt,))]
    if fork:
        left = (n - prefix) // 2
        branches = tuple(
            ForwardRequest((1,) * size, block, 0, ((0, prefix), (block, 0)))
            for block, size in enumerate((left, n - prefix - left), start=1)
        )
        batches.append(ForwardBatch(1, "prefill", branches))
    return Trace(batches=batches, steps=len(batches))


def measure_qsa(
    layer: nn.Module,
    x: Tensor,
    plan: QSAReplayPlan,
    inv_freq: Tensor,
    backend: IndexBackend,
    *,
    warmup: int = 3,
    repeats: int = 15,
    mrope_section: tuple[int, int, int] | None = None,
) -> dict[str, object]:
    """Time consecutive phases of the same training step, without an optimizer."""
    if warmup < 1 or repeats < 1:
        raise ValueError("Expected positive warmup and repeats")
    x = x.detach().requires_grad_()
    grad = torch.randn(
        x.shape,
        dtype=x.dtype,
        device=x.device,
        generator=torch.Generator(device=x.device).manual_seed(471),
    )
    parameters = tuple(p for p in layer.parameters() if p.requires_grad)
    indexer = layer.get_submodule("indexer")
    samples: dict[str, list[float]] = {
        "indexer": [],
        "attention_forward": [],
        "backward": [],
        "forward": [],
        "step": [],
    }
    start, indexed, forward, finish = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    for i in range(-warmup, repeats):
        torch.cuda.synchronize()
        if i == 0:
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start.record()
        groups = select_qsa_groups(
            indexer, x, plan, inv_freq, backend=backend, mrope_section=mrope_section
        )
        indexed.record()
        out = replay_qsa(layer, x, plan, inv_freq, groups=groups, mrope_section=mrope_section)
        forward.record()
        grads = torch.autograd.grad(out, (x, *parameters), grad)
        finish.record()
        finish.synchronize()
        if i == -1:
            if not all(torch.isfinite(t).all().item() for t in (out, *grads)):
                raise ValueError("Non-finite QSA output or gradient")
            complete = plan.visible_lengths[:, None] // plan.compress_ratio
            valid = groups >= 0
            ordered = groups.sort(dim=1).values
            assert torch.equal(valid.sum(1), complete[:, 0].clamp_max(groups.size(1)))
            assert not (groups >= complete).any()
            assert not ((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])).any()
            del valid, ordered, complete
        elif i >= 0:
            samples["indexer"].append(start.elapsed_time(indexed))
            samples["attention_forward"].append(indexed.elapsed_time(forward))
            samples["backward"].append(forward.elapsed_time(finish))
            samples["forward"].append(start.elapsed_time(forward))
            samples["step"].append(start.elapsed_time(finish))
        del groups, out, grads
    return {
        "tokens": len(x),
        "max_visible": int(plan.visible_lengths.max()),
        "index_views": len(plan.index_views),
        "partial_rows": plan.flash.q_indices.numel(),
        "backend": backend,
        "extra_peak_gib": (torch.cuda.max_memory_allocated() - baseline) / 2**30,
        "median_ms": {name: statistics.median(values) for name, values in samples.items()},
        "p90_ms": {
            name: sorted(values)[math.ceil(repeats * 0.9) - 1] for name, values in samples.items()
        },
        "samples_ms": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--hidden", type=Path, required=True)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--trace", type=Path)
    geometry.add_argument(
        "--fork",
        action="store_true",
        help="Hidden rows are ordered as a common prefix of N//2+1, left branch, then right branch",
    )
    parser.add_argument("--backend", choices=("torch", "cudnn"), default="cudnn")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    layer, inv_freq = load_layer(args.config_dir, args.weights)
    x = torch.load(args.hidden, map_location="cpu", weights_only=True).cuda()
    trace = (
        Trace.from_dict(json.loads(args.trace.read_text()))
        if args.trace
        else text_trace(len(x), args.fork)
    )
    plan = build_qsa_replay_plan(trace.to(x.device))
    section = None
    if trace.multimodal:
        t, h, w = getattr(layer, "config").rope_parameters["mrope_section"]
        section = (t, h, w)
    result = measure_qsa(
        layer, x, plan, inv_freq, args.backend, repeats=args.repeats, mrope_section=section
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
