"""Mine short AsyncLLM trajectories and overfit their sampled-token targets."""

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from minisgl.training import RecordedAsyncLLM, Trace
from minisgl.training.gdn import _core_dtypes
from minisgl.training.trace import _validate_replay_options
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

from minisgl_examples.training.loss import compute_supervised_loss, evaluate


async def mine(args: argparse.Namespace) -> None:
    from minisgl.llm import AsyncLLM
    from minisgl.shared_cache import AsyncContext

    llm = AsyncLLM(
        args.model,
        dtype=torch.float16,
        attention_backend="fi",
        cuda_graph_max_bs=0,
        num_page_override=4096 if args.stress else 1024,
        max_running_req=8,
        max_seq_len_override=1024 if args.stress else 512,
        max_prefill_rows=8 if args.stress else 32,
    )
    examples = []
    try:
        problems = ["What is 17 + 26?", "What is 9 * 7?", "What is 45 - 18?"]
        for index, problem in enumerate(problems[:2] if args.stress else problems):
            with RecordedAsyncLLM(llm) as recorded:
                trace = recorded.get_trace()
                blocks = [await recorded.create_block() for _ in range(7 if args.stress else 3)]
                prompt, *writers = blocks
                a, b = writers[:2]
                targets, logprobs = {}, {}
                operations = Counter()

                async def seed(block, text, context):
                    ids = recorded.tokenizer.encode(text, add_special_tokens=False)
                    if len(ids) > 1:
                        await recorded.forward(
                            ids[:-1], cache_view=[*context, block], write_to=block
                        )
                    return ids[-1]

                async def sample(block, view, pending, generator):
                    cursor, batch_cursor = trace.num_tokens, len(trace.batches)
                    context = AsyncContext(
                        cache_view=view, output_block=block, next_input_id=pending
                    )
                    output = await recorded.forward(cache_view=context)
                    rows, start = [], cursor
                    for batch in trace.batches[batch_cursor:]:
                        for request in batch.requests:
                            end = start + len(request.input_ids)
                            if request.write_to == block.block_id:
                                rows.extend(range(start, end))
                            start = end
                    if len(rows) != 1:
                        raise RuntimeError("Sampling requires exactly one writer per block")
                    row = rows[0]
                    values, ids = output.logits.float().topk(20)
                    choice = torch.multinomial(
                        (values / args.temperature).softmax(-1), 1, generator=generator
                    )
                    token = int(ids[choice].item())
                    targets[row] = token
                    logprobs[row] = output.logits.float().log_softmax(-1)[token].item()
                    return token

                async def generate(block, view, pending, stream):
                    generator = torch.Generator(device="cuda").manual_seed(
                        args.seed + 10 * index + stream
                    )
                    sampled = []
                    for _ in range(args.max_tokens):
                        pending = await sample(block, view, pending, generator)
                        sampled.append(pending)
                        if pending == recorded.tokenizer.eos_token_id:
                            break
                    await recorded.forward(
                        [pending], cache_view=view, write_to=block, return_logits=False
                    )
                    return recorded.tokenizer.decode(sampled, skip_special_tokens=False)

                published = list(writers)

                def view(worker, turn, include_self=True):
                    width = 2 + (worker + turn) % 5
                    context = [
                        prompt,
                        *(published[(worker + j) % len(writers)] for j in range(width)),
                    ]
                    context = list(
                        {
                            block.block_id: block
                            for block in context
                            if block is not writers[worker]
                        }.values()
                    )
                    offset = turn % len(context)
                    context = context[offset:] + context[:offset]
                    return context + ([writers[worker]] if include_self else [])

                async def stress_worker(worker, pending):
                    block = writers[worker]
                    generator = torch.Generator(device="cuda").manual_seed(
                        args.seed + 10 * index + worker
                    )
                    sampled = []
                    for turn in range(args.max_tokens):
                        for _ in range((worker + turn) % 3):
                            await asyncio.sleep(0)
                        if turn and (worker + turn) % 4 == 0:
                            await recorded.forward(
                                [pending],
                                cache_view=view(worker, turn),
                                write_to=block,
                                return_logits=False,
                            )
                            merged = await recorded.merge_blocks(
                                block, writers[(worker + 1) % len(writers)]
                            )
                            copied = await recorded.create_block()
                            blocks.extend([merged, copied])
                            await recorded.append_block(copied, merged)
                            operations.update(["merge", "copy"])
                            if worker % 2 == 0:
                                await recorded.append_block(copied, copied)
                                operations["self_append"] += 1
                            published[worker] = copied
                            while recorded.async_engine._block_in_use(block):
                                await asyncio.sleep(0)
                            await recorded.free_block(block)
                            await recorded.free_block(merged)
                            operations["clear_reuse"] += 1
                            pending = await seed(
                                block, f"\nPhase {turn}: ", view(worker, turn)[:-1]
                            )
                        elif turn == worker % 3 + 1:
                            await recorded.forward(
                                [pending],
                                cache_view=view(worker, turn),
                                write_to=block,
                                return_logits=False,
                            )
                            pending = await seed(block, "\nNote: ", view(worker, turn)[:-1])
                            operations["prefill_extension"] += 1
                        pending = await sample(
                            block, view(worker, turn, turn % 4 != 2), pending, generator
                        )
                        sampled.append(pending)
                    await recorded.forward(
                        [pending],
                        cache_view=view(worker, args.max_tokens),
                        write_to=block,
                        return_logits=False,
                    )
                    return recorded.tokenizer.decode(sampled, skip_special_tokens=False)

                prompt_ids = recorded.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": "Solve the arithmetic problem. Keep the answer brief.",
                        },
                        {"role": "user", "content": problem},
                    ],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                await recorded.forward(prompt_ids, write_to=prompt, return_logits=False)
                seeds = await asyncio.gather(
                    *(seed(block, f"Worker {i}: ", [prompt]) for i, block in enumerate(writers))
                )
                if args.stress:
                    workers = await asyncio.gather(
                        *(stress_worker(i, pending) for i, pending in enumerate(seeds))
                    )
                    answer = None
                else:
                    workers = await asyncio.gather(
                        generate(a, [prompt, b, a], seeds[0], 0),
                        generate(b, [prompt, a, b], seeds[1], 1),
                    )
                    merged = await recorded.merge_blocks(a, b)
                    copied = await recorded.create_block()
                    blocks.extend([merged, copied])
                    await recorded.append_block(copied, merged)
                    for block in (a, b, merged):
                        await recorded.free_block(block)
                    pending = await seed(a, "\nFinal answer: ", [prompt, copied])
                    answer = await generate(a, [prompt, copied, a], pending, 2)
                for block in blocks:
                    await recorded.free_block(block)
                tokens = trace.tokens
                batches = Counter(t.step for t in tokens if t.kind == "decode")
                coverage = {
                    "blocks": len(blocks),
                    "operations": dict(operations),
                    "ordered_views": len({tuple(b for b, _ in t.view) for t in tokens}),
                    "max_view_depth": max(len(t.view) for t in tokens),
                    "prefill_steps": len({t.step for t in tokens if t.kind == "prefill"}),
                    "decode_batch_sizes": dict(sorted(Counter(batches.values()).items())),
                }
                examples.append(
                    {
                        "prompt": problem,
                        "workers": workers,
                        "answer": answer,
                        "trace": asdict(trace),
                        "targets": [targets.get(i, -100) for i in range(trace.num_tokens)],
                        "logprobs": [logprobs.get(i) for i in range(trace.num_tokens)],
                        "coverage": coverage,
                    }
                )
                print(
                    f"{problem} inputs={trace.num_tokens} targets={len(targets)} answer={answer!r}",
                    flush=True,
                )
                print(f"coverage={coverage}", flush=True)
    finally:
        await llm.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "model": args.model,
                "seed": args.seed,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "stress": args.stress,
                "examples": examples,
            },
            indent=2,
        )
    )


def _checkpoint_gdn_layers(model: torch.nn.Module, every: int) -> None:
    kinds = getattr(model.config.get_text_config(), "layer_types", None)
    if not kinds:
        return
    gdn = 0
    for layer, kind in zip(model.get_decoder().layers, kinds, strict=True):
        if kind == "linear_attention":
            layer.gradient_checkpointing = every > 0 and gdn % every == 0
            gdn += 1


def _report_gdn_core(
    gdn_read_backend: str, gdn_tape_dtype: str, gdn_precision: str, inputs: torch.dtype
) -> None:
    if gdn_read_backend != "triton" or "auto" not in {gdn_tape_dtype, gdn_precision}:
        return
    tape = None if gdn_tape_dtype == "auto" else getattr(torch, gdn_tape_dtype)
    precision, *dtypes = _core_dtypes(gdn_precision, tape, None, inputs)
    source, tape_name, inverse = (str(x).removeprefix("torch.") for x in (inputs, *dtypes))
    print(
        f"GDN core for {source} inputs: precision {precision}, tape {tape_name}, inverse {inverse}",
        flush=True,
    )


def train(args: argparse.Namespace) -> None:
    query_chunk_size = getattr(args, "query_chunk_size", Trace.query_chunk_size)
    gdn_checkpoint_every = getattr(args, "gdn_checkpoint_every", 1)
    expandable_segments = getattr(args, "expandable_segments", False)
    if gdn_checkpoint_every < 0:
        raise ValueError("GDN checkpoint frequency must be nonnegative")
    replay_attention_backend = getattr(args, "replay_attention_backend", Trace.attention_backend)
    loss_chunk_size = getattr(args, "loss_chunk_size", 128)
    attention_checkpointing = getattr(
        args, "attention_checkpointing", Trace.attention_checkpointing
    )
    loss_checkpointing = getattr(args, "loss_checkpointing", True)
    cache_replay_plans = getattr(args, "cache_replay_plans", Trace.cache_plans)
    gdn_segment_size = getattr(args, "gdn_segment_size", Trace.gdn_segment_size)
    gdn_read_mode = getattr(args, "gdn_read_mode", Trace.gdn_read_mode)
    gdn_cache_reused = getattr(args, "gdn_cache_reused", Trace.gdn_cache_reused)
    gdn_read_backend = getattr(args, "gdn_read_backend", Trace.gdn_read_backend)
    gdn_tape_dtype = getattr(args, "gdn_tape_dtype", Trace.gdn_tape_dtype)
    gdn_precision = getattr(args, "gdn_precision", Trace.gdn_precision)
    gdn_heads_per_pass = getattr(args, "gdn_heads_per_pass", Trace.gdn_heads_per_pass)
    _validate_replay_options(
        query_chunk_size,
        gdn_segment_size,
        gdn_read_mode,
        gdn_read_backend,
        replay_attention_backend,
        gdn_tape_dtype,
        gdn_precision,
        gdn_heads_per_pass,
    )
    _report_gdn_core(gdn_read_backend, gdn_tape_dtype, gdn_precision, torch.float32)
    data = json.loads(args.data.read_text())
    examples = []
    for example in data["examples"]:
        trace = Trace.from_dict(example["trace"])
        targets = torch.tensor(example["targets"])
        if len(targets) != trace.num_tokens or not (targets != -100).any():
            raise ValueError("Each trace needs aligned, nonempty supervision")
        plan = trace.to(
            "cpu",
            query_chunk_size=query_chunk_size,
            attention_backend=replay_attention_backend,
            attention_checkpointing=attention_checkpointing,
            cache_plans=cache_replay_plans,
            gdn_segment_size=gdn_segment_size,
            gdn_read_mode=gdn_read_mode,
            gdn_cache_reused=gdn_cache_reused,
            gdn_read_backend=gdn_read_backend,
            gdn_tape_dtype=gdn_tape_dtype,
            gdn_precision=gdn_precision,
            gdn_heads_per_pass=gdn_heads_per_pass,
        )
        examples.append((plan, targets))
    multimodal = any(
        request.pixel_values is not None
        for plan, _ in examples
        for batch in plan.batches
        for request in batch.requests
    )
    config = AutoConfig.from_pretrained(data["model"])
    model_class = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    if not multimodal:
        config = config.get_text_config()
    if expandable_segments:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    model = model_class.from_pretrained(data["model"], config=config, dtype=torch.float32).cuda()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        _checkpoint_gdn_layers(model, gdn_checkpoint_every)
    initial = evaluate(model.eval(), examples, loss_chunk_size)
    errors = [
        abs(nll + lp)
        for result, example in zip(initial["examples"], data["examples"])
        for nll, lp in zip(
            result["nll"], (p for p in example["logprobs"] if p is not None), strict=True
        )
    ]
    max_error = max(errors)
    if max_error > 0.1:
        raise RuntimeError(f"Inference/replay target logprob mismatch: {max_error:.6f}")
    print(
        f"initial loss={initial['loss']:.6f} accuracy={initial['accuracy']:.2%} "
        f"max logprob error={max_error:.6f}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    count = sum(int((targets != -100).sum()) for _, targets in examples)
    history = [{"step": 0, "loss": initial["loss"], "accuracy": initial["accuracy"]}]
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for plan, targets in examples:
            loss = (
                compute_supervised_loss(
                    model, plan, targets, loss_chunk_size, checkpointing=loss_checkpointing
                )
                / count
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 5 == 0 or step == args.steps:
            final = evaluate(model.eval(), examples, loss_chunk_size)
            history.append({"step": step, "loss": final["loss"], "accuracy": final["accuracy"]})
            print(
                f"step {step}: loss={final['loss']:.6f} accuracy={final['accuracy']:.2%}",
                flush=True,
            )
            if all(r["accuracy"] == 1.0 and r["loss"] < 0.01 for r in final["examples"]):
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor = AutoProcessor if multimodal else AutoTokenizer
    processor.from_pretrained(data["model"]).save_pretrained(args.output)
    metrics = {
        "model": data["model"],
        "data": str(args.data),
        "seed": args.seed,
        "lr": args.lr,
        "steps": step,
        "supervised_tokens": count,
        "gradient_checkpointing": args.gradient_checkpointing,
        "gdn_checkpoint_every": gdn_checkpoint_every,
        "expandable_segments": expandable_segments,
        "attention_checkpointing": attention_checkpointing,
        "loss_checkpointing": loss_checkpointing,
        "cache_replay_plans": cache_replay_plans,
        "query_chunk_size": query_chunk_size,
        "replay_attention_backend": replay_attention_backend,
        "loss_chunk_size": loss_chunk_size,
        "gdn_segment_size": gdn_segment_size,
        "gdn_read_mode": gdn_read_mode,
        "gdn_cache_reused": gdn_cache_reused,
        "gdn_read_backend": gdn_read_backend,
        "gdn_tape_dtype": gdn_tape_dtype,
        "gdn_precision": gdn_precision,
        "gdn_heads_per_pass": gdn_heads_per_pass,
        "max_logprob_error": max_error,
        "initial": initial,
        "final": final,
        "history": history,
        "torch": torch.__version__,
    }
    (args.output.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved checkpoint to {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mining = commands.add_parser("mine")
    mining.add_argument("--model", default="Qwen/Qwen3-0.6B")
    mining.add_argument("--stress", action="store_true")
    mining.add_argument("--max-tokens", type=int, default=16)
    mining.add_argument("--temperature", type=float, default=0.8)
    mining.add_argument("--seed", type=int, default=7)
    mining.add_argument(
        "--output", type=Path, default=Path("training_runs/qwen3_sft/trajectories.json")
    )
    training = commands.add_parser("train")
    training.add_argument(
        "--data", type=Path, default=Path("training_runs/qwen3_sft/trajectories.json")
    )
    training.add_argument("--output", type=Path, default=Path("training_runs/qwen3_sft/checkpoint"))
    training.add_argument("--steps", type=int, default=80)
    training.add_argument("--lr", type=float, default=3e-5)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--gradient-checkpointing", action="store_true")
    training.add_argument(
        "--gdn-checkpoint-every",
        type=int,
        default=1,
        help="With --gradient-checkpointing, checkpoint every N-th GDN layer; 0 checkpoints none",
    )
    training.add_argument(
        "--expandable-segments",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use expandable CUDA allocator segments to curb fragmentation",
    )
    training.add_argument(
        "--attention-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=Trace.attention_checkpointing,
        help="Recompute attention chunks during backward to reduce saved activations",
    )
    training.add_argument(
        "--loss-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recompute vocabulary projections during backward to reduce saved logits",
    )
    training.add_argument(
        "--cache-replay-plans",
        action=argparse.BooleanOptionalAction,
        default=Trace.cache_plans,
        help="Keep replay plans between forwards; disable to save device memory and recompile each time",
    )
    training.add_argument("--query-chunk-size", type=int, default=Trace.query_chunk_size)
    training.add_argument(
        "--replay-attention-backend",
        choices=("auto", "torch", "torch_optimized", "fa4"),
        default=Trace.attention_backend,
        help="Replay attention implementation; auto selects FA4 on supported Hopper inputs",
    )
    training.add_argument("--loss-chunk-size", type=int, default=128)
    training.add_argument(
        "--gdn-segment-size",
        type=int,
        default=Trace.gdn_segment_size,
        help="Maximum compact GDN segment length; 1 disables short-segment compaction",
    )
    training.add_argument(
        "--gdn-read-mode",
        choices=("expanded", "factorized"),
        default=Trace.gdn_read_mode,
        help="Apply compact GDN reads token by token or through segment factors",
    )
    training.add_argument(
        "--gdn-cache-reused",
        action=argparse.BooleanOptionalAction,
        default=Trace.gdn_cache_reused,
        help="Cache dense transforms for heavily reused GDN summaries",
    )
    training.add_argument(
        "--gdn-read-backend",
        choices=("torch", "triton"),
        default=Trace.gdn_read_backend,
        help="Use Torch or fused Triton kernels for GDN reads",
    )
    training.add_argument(
        "--gdn-tape-dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default=Trace.gdn_tape_dtype,
        help="Dtype of GDN core tensors saved for backward: auto follows the resolved "
        "--gdn-precision (float32 for default, float16 for tf32, fp16 and mixed, bfloat16 for "
        "bf16); explicit float16 and bfloat16 need the Triton backend",
    )
    training.add_argument(
        "--gdn-precision",
        choices=("auto", "default", "tf32", "bf16", "fp16", "mixed"),
        default=Trace.gdn_precision,
        help="GDN core dot precision: auto follows the GDN input dtype on the Triton backend "
        "(default for FP32, bf16 for BF16, fp16 for FP16 inputs); default (FP32-accurate), "
        "single-pass tf32, bf16 or fp16, or mixed (default forward, tf32 backward); all but auto "
        "and default need the Triton backend",
    )
    training.add_argument(
        "--gdn-heads-per-pass",
        type=int,
        default=Trace.gdn_heads_per_pass,
        help="GDN heads the core replays at a time, recomputing each group in backward: less peak "
        "memory on long traces, more time; 0 replays all heads at once; needs the Triton backend",
    )
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    if not args.output.resolve().is_relative_to(Path.cwd()):
        parser.error("Outputs must be inside the working directory")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.command == "mine" and (args.max_tokens < 1 or args.temperature <= 0):
        parser.error("--max-tokens and --temperature must be positive")
    if args.command == "train" and (
        args.steps < 1
        or args.lr <= 0
        or args.query_chunk_size < 1
        or args.loss_chunk_size < 1
        or args.gdn_segment_size < 1
    ):
        parser.error(
            "--steps, --lr, --query-chunk-size, --loss-chunk-size and --gdn-segment-size "
            "must be positive"
        )
    if args.command == "train" and args.gdn_checkpoint_every < 0:
        parser.error("--gdn-checkpoint-every must be nonnegative")
    if args.command == "train" and args.gdn_checkpoint_every != 1:
        if not args.gradient_checkpointing:
            parser.error("--gdn-checkpoint-every needs --gradient-checkpointing")
    if args.command == "train" and args.gdn_tape_dtype in {"float16", "bfloat16"}:
        if args.gdn_read_backend != "triton":
            parser.error("--gdn-tape-dtype float16 or bfloat16 needs --gdn-read-backend triton")
    if args.command == "train" and args.gdn_precision not in {"auto", "default"}:
        if args.gdn_read_backend != "triton":
            parser.error(
                "--gdn-precision other than auto or default needs --gdn-read-backend triton"
            )
    if args.command == "train" and args.gdn_heads_per_pass < 0:
        parser.error("--gdn-heads-per-pass must be nonnegative")
    if args.command == "train" and args.gdn_heads_per_pass:
        if args.gdn_read_backend != "triton":
            parser.error("--gdn-heads-per-pass needs --gdn-read-backend triton")
    torch.manual_seed(args.seed)
    if args.command == "mine":
        asyncio.run(mine(args))
    else:
        train(args)


if __name__ == "__main__":
    main()
