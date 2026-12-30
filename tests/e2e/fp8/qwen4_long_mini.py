"""Exercise flat and concurrent shared histories through the public async forward."""
import asyncio
from contextlib import ExitStack
import json
from unittest.mock import patch

import torch

from .qwen4_long import read_fixtures


async def run_mini(model_path, output):
    from minisgl.llm import AsyncLLM

    # Reference operators below are observed, not replaced with a different implementation.
    llm = AsyncLLM(model_path, quantization="fp8", attention_backend="fi",
                   page_size=16, num_page_override=2700, max_seq_len_override=33024,
                   max_running_req=2, max_prefill_rows=256, cuda_graph_max_bs=0, use_pynccl=False)
    from minisgl.models.qwen4_indexer import Qwen4QSAIndexer
    from sgl_kernel import flash_attn as fa3
    layers = llm.config.model_config.num_kv_layers
    coverage = {}
    try:
        for length, pair in read_fixtures(output).items():
            for layout in ("flat", "branched"):
                groups = [[0], [1]] if layout == "flat" else [[0, 1]]
                for which in groups:
                    blocks = []
                    prefix_ids = []
                    if layout == "branched":
                        cut = length * 3 // 4 + 1
                        prefix_ids = pair[0][0][:cut]
                        assert prefix_ids == pair[1][0][:cut] and cut % 4 == 1
                        prefix = await llm.create_block()
                        blocks.append(prefix)
                        await llm.forward(prefix_ids, write_to=prefix, return_logits=False)
                    views = []
                    for _ in which:
                        tail = await llm.create_block()
                        blocks.append(tail)
                        views.append([prefix, tail] if prefix_ids else [tail])
                    first = await asyncio.gather(*(llm.forward(pair[i][0][len(prefix_ids):], view)
                                                   for i, view in zip(which, views, strict=True)))
                    values = [[row.logits.flatten().float().cpu()] for row in first]
                    with ExitStack() as stack:
                        # Count calls without retaining tensors from 96 layer invocations.
                        hits = {"fa3": 0, "selection": 0}

                        def observer(name, fn):
                            def counted(*args, **kwargs):
                                if name == "selection":
                                    # A single batched call must cover every active reader.
                                    assert args[1].size(0) == len(which)
                                hits[name] += 1
                                return fn(*args, **kwargs)
                            return counted

                        for module, name, metric in [(fa3, "flash_attn_with_kvcache", "fa3"),
                                                     (Qwen4QSAIndexer, "score_groups", "selection")]:
                            stack.enter_context(patch.object(module, name, observer(metric, getattr(module, name))))
                        for step in range(8):
                            rows = await asyncio.gather(*(llm.forward([pair[i][1][step]], view)
                                                         for i, view in zip(which, views, strict=True)))
                            for history, row in zip(values, rows, strict=True):
                                history.append(row.logits.flatten().float().cpu())
                        assert hits == {"fa3": 8 * layers, "selection": 8 * layers}, hits
                    coverage[f"{layout}-{length}-{which}"] = hits
                    for i, history in zip(which, values, strict=True):
                        torch.save(torch.stack(history), output / f"mini-{layout}-{length}-{i}.pt")
                    for block in reversed(blocks):
                        await llm.free_block(block)
                    print("Mini", layout, length, which, hits, flush=True)
        (output / "long-coverage.json").write_text(json.dumps(coverage, indent=2))
    finally:
        await llm.close()
