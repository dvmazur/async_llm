"""Record native two-worker Hogwild trajectories for HF trace SFT."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from minisgl.core import SamplingParams
from minisgl.llm import AsyncLLM
from minisgl.training import RecordedAsyncLLM

from minisgl_examples.training.recording import build_training_example
from minisgl_examples.training.student import save_example

from .native_workers import run_native_workers
from .rollout import PROBLEM


async def record_hogwild(llm, *, problem, max_steps, answer_steps, sampling):
    samples = {}
    with RecordedAsyncLLM(llm) as recorder:
        result = await run_native_workers(
            recorder,
            problem=problem,
            max_steps=max_steps,
            answer_steps=answer_steps,
            sampling=sampling,
            samples=samples,
        )
        example = build_training_example(recorder, samples)
    # Keep the protocol metadata separate from the replayable MiniSGL Trace.
    details = result.pop("trace")
    expected = sum(result["generated_tokens"].values()) + len(
        details["finisher"]["sampled_token_ids"]
    )
    if sum(t != -100 for t in example["targets"]) != expected:
        raise ValueError("Missing or duplicate Hogwild targets")
    return {
        **example,
        "scenario": "hogwild",
        "prompt_ids": result["prompt_ids"],
        "rollout": result,
        "hogwild": details,
    }


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--problem", default=PROBLEM)
    source.add_argument("--problems", type=Path, help='JSONL with a "problem" string per row')
    parser.add_argument("--max-steps", type=int, default=1024, help="Rounds per worker")
    parser.add_argument("--answer-steps", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--memory-ratio", type=float, default=0.65)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)


async def collect(args):
    problems = [args.problem]
    if args.problems is not None:
        with args.problems.open() as stream:
            problems = [json.loads(line)["problem"] for line in stream if line.strip()]
    if not problems or any(not isinstance(p, str) or not p.strip() for p in problems):
        raise ValueError("Expected non-empty problem strings")
    if min(args.max_steps, args.answer_steps) < 1:
        raise ValueError("Generation budgets must be positive")
    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0
        or not 0 < args.top_p <= 1
        or args.top_k < -1
    ):
        raise ValueError("Invalid sampling parameters")
    if args.temperature == 0 and args.top_p != 1:
        raise ValueError("Use top_p=1 for greedy decoding")
    sampling = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=1
    )
    config = {
        "model": args.model,
        "problems": problems,
        "max_steps": args.max_steps,
        "answer_steps": args.answer_steps,
        "sampling": asdict(sampling),
        "seed": args.seed,
        "precision": args.precision,
        "max_seq_len": args.max_seq_len,
        "cuda_graphs": args.cuda_graphs,
    }
    traces = args.output / "traces"
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Different run configuration in {config_path}")
    else:
        if traces.exists():
            raise ValueError(f"Missing run configuration for {traces}")
        args.output.mkdir(parents=True, exist_ok=True)
        with config_path.open("x") as stream:
            json.dump(config, stream, indent=2)
    traces.mkdir(exist_ok=True)
    pending = [(i, traces / f"hogwild-{i:05d}.json") for i in range(len(problems))]
    pending = [(i, path) for i, path in pending if not path.exists()]
    if not pending:
        return {"collected": 0, "skipped": len(problems)}
    llm = AsyncLLM(
        args.model,
        dtype=getattr(torch, args.precision),
        memory_ratio=args.memory_ratio,
        max_running_req=4,
        max_seq_len_override=args.max_seq_len,
        max_prefill_rows=256,
        cuda_graph_bs=[1, 2] if args.cuda_graphs else [],
        cuda_graph_max_bs=2 if args.cuda_graphs else 0,
        shared_cuda_graph_max_depth=4,
        shared_cuda_graph_prefill_rows=[32, 256] if args.cuda_graphs else [],
        distributed_addr="tcp://127.0.0.1:0",
    )
    try:
        for index, path in pending:
            torch.manual_seed(args.seed + index)
            example = await record_hogwild(
                llm,
                problem=problems[index],
                max_steps=args.max_steps,
                answer_steps=args.answer_steps,
                sampling=sampling,
            )
            example["dataset_index"] = index
            with TemporaryDirectory(dir=traces) as tmp:
                temp = save_example(example, Path(tmp) / path.name, model=args.model)
                temp.replace(path)
            print(
                json.dumps(
                    {
                        "trace": str(path),
                        "rounds": example["rollout"]["rounds"],
                        "answer": example["hogwild"]["boxed_answer"],
                        "targets": sum(t != -100 for t in example["targets"]),
                    }
                ),
                flush=True,
            )
    finally:
        await llm.close()
    return {"collected": len(pending), "skipped": len(problems) - len(pending)}


def main(args):
    print(json.dumps(asyncio.run(collect(args))))
