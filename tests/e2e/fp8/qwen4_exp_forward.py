"""Short TP1 text parity panel. Run each worker in a separate process on one GPU."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

import torch

from .sglang_capture import capture_directory, generate, install_observer

CASES = [
    ([9707, 11, 1265, 374, 330, 17, 10, 17, 1, 30], [17, 10, 17, 28]),
    ([248044, 785, 2333, 323, 279, 810, 374, 220], [16, 13, 198]),
    # "Calculate the sum/product of 17 and 28." Same two initial tokens.
    ([46270, 279, 2542, 314, 220, 16, 22, 321, 220, 17, 23, 13], [561, 4087, 369, 220, 19, 20]),
    ([46270, 279, 1918, 314, 220, 16, 22, 321, 220, 17, 23, 13], [561, 4087, 369, 220, 19, 22]),
]


def checkpoint_path():
    return os.getenv("QWEN4_MODEL") or os.getenv("QWEN38_MODEL")


def checkpoint_model_type(model):
    from transformers import PretrainedConfig

    raw, _ = PretrainedConfig.get_config_dict(model)
    return raw.get("model_type")


def trust_checkpoint_processor(model):
    # Qwen4 ships its tokenizer and processor as Python modules with the weights.
    return checkpoint_model_type(model) == "qwen4_moe"


def run_sglang(model, output):
    import sglang
    with capture_directory() as capture:
        engine = sglang.Engine(model_path=model, trust_remote_code=trust_checkpoint_processor(model), tp_size=1, dtype="bfloat16",
                               context_length=256, chunked_prefill_size=256, max_running_requests=2,
                               max_total_tokens=512, max_mamba_cache_size=8, mem_fraction_static=.96,
                               ple_offload_embedding=True, disable_cuda_graph=True, random_seed=0)
        try:
            for i, (prompt, teacher) in enumerate(CASES):
                engine.flush_cache()
                generate(engine, capture, output / f"sglang-{i}.pt", prompt, teacher)
        finally:
            engine.shutdown()


def run_mini(model, output):
    from minisgl.distributed import DistributedInfo
    from minisgl.engine import Engine, EngineConfig
    from minisgl.shared_cache import SharedCacheSession, WorkerGroup

    engine = Engine(EngineConfig(model_path=model, tp_info=DistributedInfo(0, 1),
                                 dtype=torch.bfloat16, quantization="fp8", attention_backend="fi",
                                 page_size=16, num_page_override=16, max_seq_len_override=128,
                                 max_running_req=2, cuda_graph_max_bs=0, use_pynccl=False))
    try:
        from minisgl.models import qwen3_5_delta as delta

        gdn = {"prefill": "torch" if delta._fla_chunk is None else "fla",
               "decode": "torch" if delta._fla_recurrent is None else "fla"}
        (output / "mini-gdn.json").write_text(json.dumps(gdn))
        session = SharedCacheSession(engine)
        native = engine.model.model
        tables = [layer.ple.module.ple_embedding.ngram_embedding.weight for layer in native.layers.op_list
                  if layer.ple is not None]
        assert len(tables) == 1 and tables[0].device.type == "cpu"
        assert tables[0].dtype == torch.float8_e4m3fn
        experts = native.layers.op_list[0].mlp.experts.state_dict(prefix="experts")
        assert experts["experts.gate_up_proj"].device.type == "cuda"
        assert experts["experts.gate_up_proj"].dtype == torch.float8_e4m3fn
        for i, (prompt, teacher) in enumerate(CASES):
            for layout in ("flat", "split"):
                prefix, tail = session.create_block(), session.create_block()
                ids = torch.tensor(prompt, dtype=torch.int32)
                if layout == "split":
                    session.prefill_block(prefix, ids[:5])
                    logits = session.prefill_block(tail, ids[5:], context=[prefix])
                    chain = [prefix, tail]
                else:
                    logits = session.prefill_block(tail, ids)
                    chain = [tail]
                group = WorkerGroup(cache_structure=[chain], write_to=[tail])
                values = [logits.reshape(-1, logits.shape[-1])[-1].float().cpu()]
                for token in teacher[:-1]:
                    logits = session.decode_step(group, torch.tensor([token], dtype=torch.int32))
                    values.append(logits[0].float().cpu())
                torch.save(torch.stack(values), output / f"mini-{layout}-{i}.pt")
                session.free_block(tail)
                session.free_block(prefix)
        asyncio.run(run_branched(engine, output))
    finally:
        engine.shutdown()


async def run_branched(engine, output):
    from minisgl.llm.async_llm import AsyncLLM

    llm = AsyncLLM(engine=engine)
    prefix, left, right = [await llm.create_block() for _ in range(3)]
    pair = CASES[2:]
    assert pair[0][0][:2] == pair[1][0][:2]
    try:
        await llm.forward(pair[0][0][:2], write_to=prefix)
        views = [[prefix, left], [prefix, right]]
        first = await asyncio.gather(*(llm.forward(prompt[2:], view) for (prompt, _), view
                                       in zip(pair, views, strict=True)))
        values = [[row.logits.flatten().float().cpu()] for row in first]
        for tokens in zip(*(teacher[:-1] for _, teacher in pair), strict=True):
            batch = await asyncio.gather(*(llm.forward([token], view)
                                          for token, view in zip(tokens, views, strict=True)))
            for history, row in zip(values, batch, strict=True):
                history.append(row.logits.flatten().float().cpu())
        for i, rows in enumerate(values, 2):
            torch.save(torch.stack(rows), output / f"mini-branched-{i}.pt")
    finally:
        for block in (left, right, prefix):
            await llm.free_block(block)
        await llm.close()


if __name__ in ("__main__", "__mp_main__") and "sglang" in sys.argv:
    install_observer()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["mini", "sglang", "transformers"])
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.engine == "transformers":
        from .qwen4_exp_reference import run_transformers
        run_transformers(args.model, args.output)
    else:
        {"mini": run_mini, "sglang": run_sglang}[args.engine](args.model, args.output)
