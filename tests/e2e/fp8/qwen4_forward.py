"""Short text parity panel. The Mini worker also supports torchrun for TP."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import torch

from .qwen4 import sglang_kwargs
from .sglang_capture import capture_directory, generate, install_observer

BRANCHES = ("sum", "product")


def short_cases(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Keep both branches at six teacher positions so they decode in lockstep.
    cases = {
        "addition": (encode('Hello, what is "2+2"?'), encode("2+2=")),
        "subtraction": (encode("What is 4 minus 3?"), encode("1.\n")),
        "sum": (encode("Calculate the sum of 17 and 28."), encode(" The answer is 45")),
        "product": (
            encode("Calculate the product of 17 and 28."),
            encode(" The answer is 476")[:6],
        ),
    }
    assert all(len(prompt) > 5 for prompt, _ in cases.values())
    assert [len(teacher) for _, teacher in cases.values()] == [4, 3, 6, 6]
    assert cases["sum"][0][:2] == cases["product"][0][:2]
    return cases


def checkpoint_path():
    return os.getenv("QWEN4_MODEL") or os.getenv("QWEN38_MODEL")


def trust_checkpoint_processor(model):
    return sglang_kwargs(model).get("trust_remote_code", False)


def run_sglang(model, output, cases):
    import sglang

    with capture_directory() as capture:
        engine = sglang.Engine(
            model_path=model,
            tp_size=1,
            dtype="bfloat16",
            context_length=256,
            chunked_prefill_size=256,
            max_running_requests=2,
            max_total_tokens=512,
            max_mamba_cache_size=8,
            mem_fraction_static=0.96,
            disable_cuda_graph=True,
            random_seed=0,
            **sglang_kwargs(model),
        )
        try:
            for i, (prompt, teacher) in cases.items():
                engine.flush_cache()
                generate(engine, capture, output / f"sglang-{i}.pt", prompt, teacher)
        finally:
            engine.shutdown()


def run_mini(model, output, cases):
    from minisgl.distributed import DistributedInfo
    from minisgl.engine import Engine, EngineConfig
    from minisgl.shared_cache import SharedCacheSession, WorkerGroup

    tp_info = DistributedInfo(int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1")))
    engine = Engine(
        EngineConfig(
            model_path=model,
            tp_info=tp_info,
            dtype=torch.bfloat16,
            quantization="fp8",
            attention_backend="fi",
            page_size=16,
            num_page_override=16,
            max_seq_len_override=128,
            max_running_req=2,
            cuda_graph_max_bs=0,
            use_pynccl=False,
            distributed_addr="env://" if tp_info.size > 1 else "tcp://127.0.0.1:2333",
        )
    )
    try:
        from minisgl.models import qwen3_5_delta as delta

        gdn = {
            "prefill": "torch" if delta._fla_chunk is None else "fla",
            "decode": "torch" if delta._fla_recurrent is None else "fla",
        }
        if tp_info.is_primary():
            (output / "mini-gdn.json").write_text(json.dumps(gdn))
        session = SharedCacheSession(engine)
        native = engine.model.model
        tables = [
            layer.ple.ple_embedding.ngram_embedding.weight
            for layer in native.layers.op_list
            if layer.ple is not None
        ]
        assert len(tables) == 1 and tables[0].device.type == "cpu"
        assert tables[0].dtype == torch.float8_e4m3fn
        experts = native.layers.op_list[0].mlp.state_dict()
        assert experts["experts.gate_up_proj"].device.type == "cuda"
        assert experts["experts.gate_up_proj"].dtype == torch.float8_e4m3fn
        for i, (prompt, teacher) in cases.items():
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
                if tp_info.is_primary():
                    torch.save(torch.stack(values), output / f"mini-{layout}-{i}.pt")
                session.free_block(tail)
                session.free_block(prefix)
        asyncio.run(run_branched(engine, output, cases))
    finally:
        engine.shutdown()


async def run_branched(engine, output, cases):
    from minisgl.llm.async_llm import AsyncLLM

    llm = AsyncLLM(engine=engine)
    prefix, left, right = [await llm.create_block() for _ in range(3)]
    pair = [cases[name] for name in BRANCHES]
    assert pair[0][0][:2] == pair[1][0][:2]
    try:
        await llm.forward(pair[0][0][:2], write_to=prefix)
        views = [[prefix, left], [prefix, right]]
        first = await asyncio.gather(
            *(llm.forward(prompt[2:], view) for (prompt, _), view in zip(pair, views, strict=True))
        )
        values = [[row.logits.flatten().float().cpu()] for row in first]
        for tokens in zip(*(teacher[:-1] for _, teacher in pair), strict=True):
            batch = await asyncio.gather(
                *(llm.forward([token], view) for token, view in zip(tokens, views, strict=True))
            )
            for history, row in zip(values, batch, strict=True):
                history.append(row.logits.flatten().float().cpu())
        if engine.config.tp_info.is_primary():
            for i, rows in zip(BRANCHES, values, strict=True):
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
    cases = json.loads((args.output / "short-fixtures.json").read_text())
    if args.engine == "transformers":
        from .qwen4_reference import run_transformers

        run_transformers(args.model, args.output, cases)
    else:
        {"mini": run_mini, "sglang": run_sglang}[args.engine](args.model, args.output, cases)
