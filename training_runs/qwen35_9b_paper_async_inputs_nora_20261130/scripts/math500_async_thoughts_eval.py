"""Math-500 sharded eval with concurrent thinker/writer AsyncLLM streams.

At ``k_steps`` thinker tokens, route the real shard to the prompt and thinker
blocks and append a short new-input reminder to the writer block. Persistent
cache layouts remain [prompt, thinker] and [prompt, thinker, writer].
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import torch
from paper_dataset import load_from_disk
from paper_grading import grade_text
from minisgl.llm import AsyncLLM
from minisgl.shared_cache import AsyncContext
from transformers import AutoTokenizer

ASYNC_THOUGHTS = Path(__file__).resolve().parents[1] / "async_thoughts"
sys.path.insert(0, str(ASYNC_THOUGHTS))
from async_thoughts.demo import Prompting  # noqa: E402
from async_thoughts.engine import (  # noqa: E402
    ModeSwitchProbe,
    encode,
    ends_with_double_newline,
    single_token_id,
    vocab_id_or_none,
)
from math500_async_eval import check_equality, find_last_boxed_answer  # noqa: E402

WRITER_REMINDER = " ... [SYSTEM: additional user input detected]\n"


def _tokens_with_pending(block, context):
    tokens = list(block.token_ids)
    if context.next_input_id is not None:
        tokens.append(context.next_input_id)
    return tokens


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_path", required=True)
    p.add_argument("--model-name", default="Qwen/Qwen3-8B")
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--k-steps", type=int, required=True)
    p.add_argument("--path-to-results", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--probe-period", type=int, default=30)
    p.add_argument("--defer-writer-reminder", action="store_true",
                   help="Append the writer reminder at its next paragraph boundary")
    p.add_argument("--memory-ratio", type=float, default=.8)
    p.add_argument("--page-size", type=int, default=1)
    p.add_argument("--distributed-port", type=int, default=2360)
    p.add_argument("--temperature", type=float, default=.6)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-tokens", type=int, default=98304)
    p.add_argument("--max-prefill-rows", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=65536)
    a = p.parse_args()
    if not -1 <= a.k_steps < a.budget or a.budget <= 0 or a.probe_period <= 0:
        p.error('Require budget>0, probe-period>0, and -1 <= k-steps < budget')
    return a


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def run_config(args):
    dataset = Path(args.dataset_path)
    files = [Path(__file__), Path(__file__).with_name('math500_async_eval.py'),
             ASYNC_THOUGHTS / 'async_thoughts/demo.py', ASYNC_THOUGHTS / 'async_thoughts/engine.py']
    return {'arguments': vars(args), 'protocol': 'text_live_blocks_c6b2721',
            'dataset_files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(dataset.iterdir()) if p.is_file()},
            'source_files': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'packages': {p: importlib.metadata.version(p) for p in
                         ('torch', 'transformers', 'pyarrow', 'math-verify')},
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'hf_home': os.environ.get('HF_HOME')}


def forbidden(tokenizer, names):
    return [i for i in (vocab_id_or_none(tokenizer, n) for n in names) if i is not None]


def sample_token(logits, forbid_ids, temperature, top_p, top_k):
    """Qwen-recommended temperature/top-k/top-p multinomial sampling."""
    scores = logits.float().clone()
    if forbid_ids:
        scores[forbid_ids] = float("-inf")
    scores /= temperature
    if top_k > 0 and top_k < scores.numel():
        cutoff = torch.topk(scores, top_k).values[-1]
        scores[scores < cutoff] = float("-inf")
    if top_p < 1:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[sorted_indices[remove]] = float("-inf")
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1))


async def append_to_stream(llm, ctx, block, ids, forbid_ids, sampling):
    """Commit a pending sampled token, append text in-place, and reseed decode."""
    if ctx.next_input_id is not None:
        await llm.forward(cache_view=ctx)
        ctx.next_input_id = None
    out = await llm.forward(ids, cache_view=ctx.cache_view, write_to=block)
    logits = out.logits
    if forbid_ids:
        logits[forbid_ids] = float("-inf")
    ctx.next_input_id = sample_token(logits, forbid_ids, *sampling)


async def generate(llm, tokenizer, first, second, k_steps, budget, probe_period,
                   defer_writer_reminder, sampling):
    problem = first + second if k_steps == 0 else first
    prompting = Prompting(
        "Please reason step by step, and put your final answer within \\boxed{}.\n\n" + problem
    )
    prompt, thinker, writer = await asyncio.gather(
        llm.create_block(), llm.create_block(), llm.create_block()
    )
    await llm.forward(encode(prompting.input_prompt, tokenizer), write_to=prompt,
                      return_logits=False)
    await llm.forward(encode(prompting.thinker_output_prefix, tokenizer),
                      [prompt, thinker], return_logits=False)
    await llm.forward(encode(prompting.writer_output_prefix, tokenizer),
                      [prompt, thinker, writer], return_logits=False)

    nn = single_token_id("\n\n", tokenizer)
    eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
    thinker_ctx = AsyncContext([prompt, thinker], next_input_id=nn)
    writer_ctx = AsyncContext([prompt, thinker, writer], next_input_id=nn)
    thinker_forbid = forbidden(tokenizer, ["</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    writer_forbid = forbidden(tokenizer, ["</think>", "<|im_start|>", "<|endoftext|>"])
    probe = ModeSwitchProbe(llm, tokenizer, prompting.mode_switching_prompt,
                            prompting.mode_switching_question,
                            prompting.yes_token, prompting.no_token)
    done, thinker_done = asyncio.Event(), asyncio.Event()
    writer_run, probe_due = asyncio.Event(), asyncio.Event()
    injection_done = asyncio.Event(); injection_done.set()
    injected = k_steps <= 0
    writer_reminder_pending = False
    started = time.monotonic()
    timing = {
        "injection_phase": "initial_prefill" if k_steps == 0 else None,
        "thinker_tokens_at_injection": 0 if k_steps == 0 else None,
        "writer_tokens_at_injection": 0 if k_steps == 0 else None,
        "thinker_tokens": 0,
        "writer_tokens": 0,
        "writer_stopped_reason": None,
        "writer_finished_before_injection": False,
    }

    def progress(stream, steps):
        if steps % 256 == 0:
            print(f"progress {stream}={steps} elapsed={time.monotonic()-started:.1f}s", flush=True)

    async def inject(thinker_steps):
        nonlocal injected, writer_reminder_pending
        injection_done.clear()
        timing.update(
            injection_phase="mid_reasoning",
            thinker_tokens_at_injection=thinker_steps,
            writer_tokens_at_injection=timing["writer_tokens"],
        )
        shard = encode(f"\n\nADDITIONAL INFORMATION: {second}\n\n", tokenizer)
        await llm.forward(shard, cache_view=[prompt], write_to=prompt, return_logits=False)
        await append_to_stream(llm, thinker_ctx, thinker, shard, thinker_forbid, sampling)
        if defer_writer_reminder:
            writer_reminder_pending = True
        else:
            await append_to_stream(llm, writer_ctx, writer,
                                   encode(WRITER_REMINDER, tokenizer), writer_forbid, sampling)
        injected = True
        injection_done.set()

    async def thinker_loop():
        nonlocal injected
        steps = 0
        try:
            while steps < budget and not done.is_set():
                if not injected and k_steps > 0 and steps >= k_steps:
                    await inject(steps)
                out = await llm.forward(cache_view=thinker_ctx)
                thinker_ctx.next_input_id = sample_token(out.logits, thinker_forbid, *sampling)
                steps += 1
                timing["thinker_tokens"] = steps
                progress("thinker", steps)
                if steps % probe_period == 0 or ends_with_double_newline(
                    _tokens_with_pending(thinker, thinker_ctx), tokenizer
                ): probe_due.set()
        finally:
            thinker_done.set(); probe_due.set(); writer_run.set(); injection_done.set()

    async def writer_loop():
        nonlocal writer_reminder_pending
        steps = 0
        while not done.is_set():
            await writer_run.wait(); await injection_done.wait()
            if done.is_set(): return
            out = await llm.forward(cache_view=writer_ctx)
            token = sample_token(out.logits, writer_forbid, *sampling)
            writer_ctx.next_input_id = token
            timing["writer_tokens"] = steps + 1
            if token == eos:
                timing["writer_stopped_reason"] = "eos"
                timing["writer_finished_before_injection"] = k_steps > 0 and not injected
                done.set()
                return
            steps += 1
            progress("writer", steps)
            boundary = token == nn or ends_with_double_newline(
                _tokens_with_pending(writer, writer_ctx), tokenizer
            )
            if boundary and writer_reminder_pending:
                await append_to_stream(llm, writer_ctx, writer,
                                       encode(WRITER_REMINDER, tokenizer), writer_forbid, sampling)
                writer_reminder_pending = False
            if steps >= budget:
                timing["writer_stopped_reason"] = "length"
                timing["writer_finished_before_injection"] = k_steps > 0 and not injected
                done.set(); return
            if boundary and not thinker_done.is_set(): writer_run.clear()

    async def probe_loop():
        while not done.is_set() and not thinker_done.is_set():
            await probe_due.wait(); probe_due.clear(); await injection_done.wait()
            if done.is_set() or thinker_done.is_set(): return
            should_write, _, _ = await probe.check_continue_writing(
                thinker, writer)
            (writer_run.set if should_write else writer_run.clear)()

    try:
        await asyncio.gather(thinker_loop(), writer_loop(), probe_loop())
        thinker_ids = _tokens_with_pending(thinker, thinker_ctx)
        writer_ids = _tokens_with_pending(writer, writer_ctx)
        return (tokenizer.decode(writer_ids, skip_special_tokens=True),
                tokenizer.decode(thinker_ids, skip_special_tokens=True), injected, timing)
    finally:
        await probe.close()
        for block in (prompt, thinker, writer): await llm.free_block(block)


async def run(args):
    data = load_from_disk(args.dataset_path)
    end = args.end if args.end is not None else len(data)
    if not 0 <= args.start < end <= len(data):
        raise ValueError('Invalid sample range')
    out_dir = Path(args.path_to_results) / f"k_{args.k_steps}"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = run_config(args)
    if (out_dir / 'config.json').exists() and json.loads((out_dir / 'config.json').read_text()) != config:
        raise ValueError('Run configuration changed; choose a fresh output directory')
    if list(out_dir.glob('*.error.json')):
        raise ValueError('Saved sample errors require investigation before resuming')
    save(out_dir / 'config.json', config)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    llm = AsyncLLM(args.model_name, dtype=torch.float16, max_running_req=4,
                   cuda_graph_bs=[], cuda_graph_max_bs=0, shared_cuda_graph_prefill_rows=[],
                   memory_ratio=args.memory_ratio, page_size=args.page_size,
                   # Probe input includes both live streams plus its own prompt,
                   # so it can be longer than either stream's generation budget.
                   max_seq_len_override=args.max_seq_len,
                   num_page_override=args.kv_tokens, max_prefill_rows=args.max_prefill_rows,
                   distributed_addr=f"tcp://127.0.0.1:{args.distributed_port}")
    correct = total = 0
    try:
        for idx in range(args.start, end):
            path = out_dir / f"sample_{idx}.json"
            if path.exists():
                old = json.loads(path.read_text()); correct += int(old["is_equal"]); total += 1
                continue
            item = data[idx]
            try:
                started = time.monotonic()
                print(f'[{idx}] starting', flush=True)
                torch.manual_seed(args.seed + idx)
                torch.cuda.manual_seed_all(args.seed + idx)
                response, thoughts, injected, timing = await generate(
                    llm, tokenizer, *item["problem_shards"], args.k_steps,
                    args.budget, args.probe_period, args.defer_writer_reminder,
                    (args.temperature, args.top_p, args.top_k))
                predicted = find_last_boxed_answer(response)
                equal = check_equality(predicted, str(item["answer"]))
                result = {"idx": idx, "k_steps": args.k_steps, "is_equal": equal,
                          "probe_mode": "reuse_live_blocks",
                          "predicted_answer": predicted, "correct_answer": str(item["answer"]),
                          "generated_text": response, "thinker_text": thoughts,
                          "shard_injected": injected,
                          "timing": timing,
                          "answer_evaluation": grade_text(response, str(item["answer"])),
                          "routing": {"prompt": "shard", "thinker": "shard",
                                      "writer": "deferred_reminder" if args.defer_writer_reminder else "reminder"},
                          "sampling": {"temperature": args.temperature, "top_p": args.top_p,
                                       "top_k": args.top_k, "seed": args.seed + idx}}
                result['elapsed_seconds'] = time.monotonic() - started
                save(path, result)
                correct += int(equal); total += 1
                print(f"[{idx}] correct={equal} accuracy={correct/total:.3f}", flush=True)
            except Exception as exc:
                print(f"ERROR sample {idx}: {exc}", flush=True)
                save(out_dir / f'sample_{idx}.error.json', {'idx': idx, 'error': repr(exc)})
                raise
    finally:
        await llm.close()
    summary = {"k_steps": args.k_steps, "accuracy": correct / total if total else 0,
               "probe_mode": "reuse_live_blocks",
               "correct": correct, "total": total, "model": args.model_name,
               "routing": {"prompt": "shard", "thinker": "shard",
                           "writer": "deferred_reminder" if args.defer_writer_reminder else "reminder"}}
    save(out_dir / "summary.json", summary)


if __name__ == "__main__":
    asyncio.run(run(arguments()))
