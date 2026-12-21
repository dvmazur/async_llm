import asyncio
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from minisgl.llm import AsyncLLM
from minisgl.shared_cache import AsyncContext
from minisgl.training import RecordedAsyncLLM

from minisgl_examples.training.recording import build_training_example, record_sample
from minisgl_examples.training.scaled_runs import asyncllm_run as run
from minisgl_examples.training.scaled_runs.math500_common import (
    ARROW_FILE,
    DATASET,
    INPUTS,
    INSTRUCTIONS,
    KS,
    OUT,
    REVISION,
    TOKEN_CAP,
    load_dataset,
    save,
    score,
)

# Nirvana: edit only this path. The file must be readable on the after worker.
# Set to None to run the original teacher -> small -> SFT -> after workflow.
LORA_SWEEP_ARCHIVE = "/mnt/lora-sweep.tar"


def boxed_answers(text: str) -> list[str]:
    """Extract complete ``\\boxed{...}`` expressions, including nested braces."""
    prefix = r"\boxed{"
    answers: list[str] = []
    cursor = 0
    while True:
        start = text.find(prefix, cursor)
        if start < 0:
            return answers
        depth = 1
        position = start + len(prefix)
        while position < len(text) and depth:
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
            position += 1
        if depth == 0:
            answers.append(text[start + len(prefix) : position - 1].strip())
            cursor = position
        else:
            cursor = start + len(prefix)


def _symbolically_equal(reference: str, candidate: str) -> bool:
    from math_verify import parse, verify

    try:
        return bool(
            verify(parse(r"\boxed{" + reference + "}"), parse(r"\boxed{" + candidate + "}"))
        )
    except Exception:
        return False


def grade_text(
    text: str,
    reference: str,
    *,
    equivalent: Callable[[str, str], bool] = _symbolically_equal,
) -> dict[str, Any]:
    """Return correct/incorrect/mixed while retaining every individual decision."""
    decisions = [
        {"answer": answer, "correct": equivalent(reference, answer)}
        for answer in boxed_answers(text)
    ]
    correct = sum(decision["correct"] for decision in decisions)
    incorrect = len(decisions) - correct
    label = "mixed" if correct and incorrect else "correct" if correct else "incorrect"
    return {
        "label": label,
        "answers": decisions,
        "correct_answers": correct,
        "incorrect_answers": incorrect,
        "has_answer": bool(decisions),
    }


INJECTION_PREFIX = "\n\nADDITIONAL INFORMATION: "
CORRECTION_PROTOCOL = "prompt_only"
TWO_WRITE_PROTOCOL = "prompt_and_output"


def problem_shards(item: Mapping[str, Any]) -> tuple[str, str]:
    """Return the two nonempty shards required by the correction protocol."""
    shards = item.get("problem_shards")
    if (
        not isinstance(shards, (list, tuple))
        or len(shards) != 2
        or not all(isinstance(value, str) and value for value in shards)
    ):
        raise ValueError("Expected exactly two nonempty problem_shards")
    return shards[0], shards[1]


def _encode(tokenizer: Any, text: str) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)


async def collect_correction_example(
    llm: AsyncLLM,
    item: Mapping[str, Any],
    *,
    dataset: str,
    dataset_revision: str,
    dataset_split: str,
    dataset_index: int,
    k_steps: int,
    max_tokens: int,
    precision: str,
    correction_protocol: str = CORRECTION_PROTOCOL,
    stop_at_first_eos: bool = False,
    record_training: bool = True,
) -> dict[str, Any]:
    """Collect one format-v2 trace while reusing a caller-owned inference engine."""
    if not -1 <= k_steps < max_tokens:
        raise ValueError("Require 0 <= k_steps < max_tokens")
    if correction_protocol not in (CORRECTION_PROTOCOL, TWO_WRITE_PROTOCOL):
        raise ValueError(f"Unknown correction protocol: {correction_protocol}")
    write_to_output = correction_protocol == TWO_WRITE_PROTOCOL
    correction_in_prefill = k_steps == 0 and not write_to_output
    first_shard, correction_shard = problem_shards(item)
    tokenizer = llm.tokenizer
    if tokenizer is None:
        raise ValueError("The inference engine has no tokenizer")

    user_prompt = INSTRUCTIONS + first_shard
    if correction_in_prefill:
        user_prompt += correction_shard
    initial = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    correction = (
        correction_shard if correction_in_prefill else INJECTION_PREFIX + correction_shard + "\n\n"
    )
    correction_ids = _encode(tokenizer, correction)
    if correction_ids.numel() == 0:
        raise ValueError("The correction encoded to no tokens")
    prompt_ids = _encode(tokenizer, initial)
    if prompt_ids.numel() < 2:
        raise ValueError("Expected a complete rendered chat prompt")
    # Leave only the final template token pending for the first decode. In
    # historical two-write K=0 mode, the live correction supplies that decode.
    prefill_ids = prompt_ids if k_steps == 0 and write_to_output else prompt_ids[:-1]

    prompt = output = None
    samples: dict[int, tuple[int, float]] = {}
    generated: list[int] = []
    eos_token_positions: list[int] = []
    injection_trace_step = None
    try:
        # Evaluation only needs the answer. Avoid storing a replay and computing
        # a full-vocabulary log_softmax per token across the checkpoint sweep.
        recorder = RecordedAsyncLLM(llm) if record_training else None
        with recorder if recorder is not None else nullcontext(llm) as recorded:
            prompt = await recorded.create_block()
            output = await recorded.create_block()
            if correction_in_prefill and recorder is not None:
                injection_trace_step = recorder.get_trace().steps
            await recorded.forward(prefill_ids, write_to=prompt, return_logits=False)
            context = AsyncContext([prompt, output], next_input_id=int(prompt_ids[-1]))

            for generation_step in range(max_tokens):
                inject_now = generation_step == k_steps and not correction_in_prefill
                inject_in_output = inject_now
                if inject_now:
                    if inject_in_output and generated:
                        # Commit the last sampled token before appending live input.
                        await recorded.forward(cache_view=context, return_logits=False)
                    if recorder is not None:
                        injection_trace_step = recorder.get_trace().steps
                    await recorded.forward(
                        correction_ids,
                        cache_view=[prompt],
                        write_to=prompt,
                        return_logits=False,
                    )
                if recorder is not None:
                    trace = recorder.get_trace()
                    batch_cursor, row_cursor = len(trace.batches), trace.num_tokens
                if inject_in_output:
                    live_ids = (
                        correction_ids
                        if write_to_output
                        else _encode(tokenizer, " ... [SYSTEM: additional user input detected]\n")
                    )
                    write_end = output.num_tokens + live_ids.numel()
                    result = await recorded.forward(
                        live_ids, cache_view=[prompt, output], write_to=output
                    )
                else:
                    write_end = output.num_tokens + 1
                    result = await recorded.forward(cache_view=context)
                token = int(result.logits.argmax().item())
                if recorder is not None:
                    record_sample(
                        recorder,
                        samples,
                        block_id=output.block_id,
                        write_end=write_end,
                        batch_cursor=batch_cursor,
                        row_cursor=row_cursor,
                        token=token,
                        logits=result.logits,
                    )

                generated.append(token)
                context.next_input_id = token
                if token == tokenizer.eos_token_id:
                    eos_token_positions.append(len(generated) - 1)
                    if stop_at_first_eos or generation_step >= k_steps:
                        break

            training = build_training_example(recorder, samples) if recorder is not None else {}

        pre_correction_tokens = generated[:k_steps] if k_steps >= 0 else generated[:]
        output_text = tokenizer.decode(generated, skip_special_tokens=True)
        pre_correction_text = tokenizer.decode(pre_correction_tokens, skip_special_tokens=True)
        reference = str(item.get("answer", ""))
        pre_correction_evaluation = grade_text(pre_correction_text, reference)
        example = {
            "prompt": initial,
            "problem_shards": [first_shard, correction_shard],
            "answer": reference,
            "dataset": dataset,
            "dataset_revision": dataset_revision,
            "dataset_split": dataset_split,
            "dataset_index": dataset_index,
            "k_steps": k_steps,
            "precision": precision,
            "correction_protocol": correction_protocol,
            "injection_trace_step": injection_trace_step,
            "correction_delivered": 0 <= k_steps < len(generated),
            "correction_tokens": correction_ids.tolist(),
            "pre_correction_tokens": pre_correction_tokens,
            "pre_correction_text": pre_correction_text,
            "output_text": output_text,
            "pre_correction_evaluation": pre_correction_evaluation,
            "answer_evaluation": grade_text(output_text, reference),
            "answer_before_correction": bool(pre_correction_evaluation["answers"]),
            "eos_before_correction": any(position < k_steps for position in eos_token_positions),
            "eos_token_positions": eos_token_positions,
            "stopped_reason": "eos" if generated[-1] == tokenizer.eos_token_id else "length",
            "stop_at_first_eos": stop_at_first_eos,
            **training,
            "output_tokens": generated,
        }
        example["live_reminder"] = " ... [SYSTEM: additional user input detected]\n"
        return example
    finally:
        # Free outside the recording scope: resource cleanup is not part of the
        # trajectory that the student must replay.
        if output is not None:
            await llm.free_block(output)
        if prompt is not None:
            await llm.free_block(prompt)


def merge(base, adapter, destination):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        base, config=AutoConfig.from_pretrained(base).get_text_config(), dtype=torch.float32
    )
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    merged.to(torch.float16).save_pretrained(destination)
    AutoTokenizer.from_pretrained(base).save_pretrained(destination)


def rollout_cache(role, policy, k):
    tp_size = int(os.environ.get("MATH500_TP_SIZE", "1"))
    namespace = "chat-boundary-v1" if tp_size == 1 else f"chat-boundary-v1-tp{tp_size}"
    return Path(run.state_dir) / namespace / str(TOKEN_CAP) / policy / role / str(k)


def split_manifest(role):
    if role != "after":
        return {}
    return json.loads(
        Path(os.environ.get("MATH500_SPLIT", INPUTS / "trained/split.json")).read_text()
    )


def export_rollouts(role, policy, count):
    manifest = split_manifest(role)
    train_ids = set(manifest.get("train", []))
    strict, final = {}, {}
    for k in KS:
        folder = OUT / str(k)
        folder.mkdir(exist_ok=True)
        archive = (
            gzip.open(folder / "traces.jsonl.gz", "wt", compresslevel=1)
            if role != "after"
            else nullcontext()
        )
        results = []
        with archive as traces:
            for start in range(0, count, CHECKPOINT_ROWS):
                chunk = rollout_cache(role, policy, k) / f"{start:04d}.jsonl.gz"
                with gzip.open(chunk, "rt") as saved:
                    for idx, line in zip(
                        range(start, min(start + CHECKPOINT_ROWS, count)), saved, strict=True
                    ):
                        entry = json.loads(line)
                        answer = entry["answer"]
                        if (answer["index"], answer["k"]) != (idx, k):
                            raise ValueError(f"Unexpected answer in {chunk} at {idx}")
                        results.append(answer)
                        if traces is not None:
                            trace = entry["trace"]
                            if (trace["dataset_index"], trace["k_steps"]) != (idx, k):
                                raise ValueError(f"Unexpected trace in {chunk} at {idx}")
                            traces.write(json.dumps(trace, ensure_ascii=False) + "\n")
        save(folder / "answers.json", results)
        for field, summary in (("correct", strict), ("final_box_correct", final)):
            summary[k] = (
                score(results, train_ids, field)
                if manifest
                else {"all": {"correct": sum(x[field] for x in results), "total": count}}
            )
        print(
            json.dumps(
                {
                    "event": "rollout_complete",
                    "role": role,
                    "k": k,
                    "strict": strict[k],
                    "final_box": final[k],
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    save(
        OUT / "metrics.json",
        {
            "role": role,
            "scores": strict,
            "final_box_scores": final,
            "baseline_final_box": manifest.get("baseline_final_box"),
            "eos_policy": policy,
            "max_tokens": TOKEN_CAP,
            "seed": 42,
            "baseline": manifest.get("baseline"),
            "eligible_pairs": manifest.get("eligible_pairs"),
            "tensor_parallel_size": int(os.environ.get("MATH500_TP_SIZE", "1")),
        },
    )


# Four is the checkpoint file format. Scheduling may span several files or
# finish a single file across several batches.
CHECKPOINT_ROWS = 4
ROLLOUT_CONTEXT = TOKEN_CAP + 4096


def rollout_memory(model, tp_size):
    """Estimate rank-local weights, KV for one full context, and recurrent state."""
    root = Path(model)
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    index = root / "model.safetensors.index.json"
    weights = (
        json.loads(index.read_text()).get("metadata", {}).get("total_size")
        if index.is_file()
        else None
    )
    if not weights:
        weights = sum(path.stat().st_size for path in root.glob("*.safetensors") if path.is_file())
    if not weights:
        raise ValueError(f"No safetensors weights found in {root}")
    layers = text.get("layer_types", ["full_attention"] * text["num_hidden_layers"])
    heads = max(1, text["num_key_value_heads"] // tp_size)
    dim = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
    kv = 2 * 2 * heads * dim * layers.count("full_attention") * ROLLOUT_CONTEXT
    key_dim = text.get("linear_key_head_dim", 0)
    value_dim = text.get("linear_value_head_dim", 0)
    values = text.get("linear_num_value_heads", 0) // tp_size
    # Both prompt and output blocks retain FP32 A and B summaries. Include
    # additional space for composing their states and per-worker decode buffers.
    affine = layers.count("linear_attention") * 4 * values * key_dim * (key_dim + value_dim)
    workspace = 6 * affine + 32 * 1024**2
    return int(weights) // tp_size, kv, workspace


async def run_replica(rank, group, model, slots):
    """Restart the whole TP group at lower concurrency after a CUDA OOM."""

    async def worker(tp_rank):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(group),
            MATH500_WORKER=str(rank),
            MATH500_TP_RANK=str(tp_rank),
            ASYNCLLM_MODEL_DIR=model,
            ROLLOUT_SLOTS=str(slots),
        )
        proc = await asyncio.create_subprocess_exec(sys.executable, sys.argv[0], env=env)
        try:
            return await proc.wait()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    while True:
        tasks = [asyncio.create_task(worker(tp_rank)) for tp_rank in range(len(group))]
        try:
            for task in asyncio.as_completed(tasks):
                code = await task
                if code == 75 and slots > 1:
                    slots = max(1, slots // 2)
                    print(
                        json.dumps({"event": "rollout_oom_retry", "replica": rank, "slots": slots}),
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                if code:
                    raise RuntimeError(
                        f"Rollout replica {rank} exited with code {code}, slots={slots}"
                    )
            else:
                return
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def measure(role):
    import torch

    if "MATH500_WORKER" in os.environ:
        try:
            return await measure_worker(role, int(os.environ["MATH500_WORKER"]))
        except torch.OutOfMemoryError as error:
            print(f"CUDA allocation failed: {error}", file=sys.stderr, flush=True)
            raise SystemExit(75) from error
    if role in ("teacher", "small") and LORA_SWEEP_ARCHIVE is not None:
        save(OUT / "metrics.json", {"role": role, "sweep_only": True})
        print(f"Skipping {role} generation for the existing LoRA bundle", flush=True)
        return
    if role == "after" and "MATH500_ADAPTER" not in os.environ:
        if LORA_SWEEP_ARCHIVE is not None:
            archive = Path(os.path.expandvars(LORA_SWEEP_ARCHIVE))
            if not archive.is_file():
                raise FileNotFoundError(
                    f"Set LORA_SWEEP_ARCHIVE in math500_eval.py to a local file on after: {archive}"
                )
            arrows = list(run.input_dir.rglob(ARROW_FILE))
            if len(arrows) != 1:
                raise ValueError(f"Attach one {ARROW_FILE} under extra_data")
            root = run.work_dir / "adapters"
            with tarfile.open(archive) as source:
                for member in source:
                    if not member.isfile():
                        raise ValueError(f"Expected regular files in {archive}")
                    source.extract(member, root, filter="data")
            return evaluate_adapters(root, arrows[0])
        if (INPUTS / "trained/sweep-only.json").is_file() and not (
            INPUTS / "trained/checkpoint"
        ).is_dir():
            raise ValueError("SFT skipped. Use the same LORA_SWEEP_ARCHIVE setting on every node.")

    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        devices.split(",")
        if devices is not None
        else list(map(str, range(torch.cuda.device_count())))
    )
    tp_size = int(os.environ.get("MATH500_TP_SIZE", "1"))
    if (
        not devices
        or len(devices) != torch.cuda.device_count()
        or tp_size < 1
        or len(devices) % tp_size
    ):
        raise ValueError(f"Cannot divide {devices} into TP groups of size {tp_size}")
    groups = [devices[start : start + tp_size] for start in range(0, len(devices), tp_size)]
    model = run.model
    if role == "after":
        model = str(Path(run.work_dir) / "merged")
        subprocess.run(
            [
                sys.executable,
                sys.argv[0],
                "merge",
                run.model,
                os.environ.get("MATH500_ADAPTER", str(INPUTS / "trained/checkpoint")),
                model,
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            check=True,
        )
    weights, kv, workspace = rollout_memory(model, tp_size)
    os.environ["MATH500_GROUP_COUNT"] = str(len(groups))
    problem_count = len(load_dataset(None))
    async with asyncio.TaskGroup() as tasks:
        for rank, group in enumerate(groups):
            free = min(
                torch.cuda.mem_get_info(rank * tp_size + local)[0] for local in range(tp_size)
            )
            slots = max(1, (int(0.8 * free) - weights) // (kv + workspace))
            slots = min(slots, problem_count, 256)  # prefill query-row capacity
            tasks.create_task(run_replica(rank, group, model, slots))
    export_rollouts(
        role, os.environ.get("MATH500_EOS_POLICY", "after_delivery"), len(load_dataset(None))
    )


async def measure_worker(role, rank):
    from dataclasses import asdict

    import torch
    from minisgl.llm import AsyncLLM

    rows = load_dataset(None)
    model = run.model
    precision = "bfloat16" if role == "teacher" else "float16"
    from minisgl.distributed import DistributedInfo

    groups = int(os.environ["MATH500_GROUP_COUNT"])
    tp_rank = int(os.environ["MATH500_TP_RANK"])
    tp_size = int(os.environ.get("MATH500_TP_SIZE", "1"))
    engine = AsyncLLM(
        model,
        tp_info=DistributedInfo(tp_rank, tp_size),
        dtype=getattr(torch, precision),
        attention_backend="fi",
        max_running_req=int(os.environ["ROLLOUT_SLOTS"]),
        cuda_graph_max_bs=0,
        memory_ratio=0.8,
        max_seq_len_override=ROLLOUT_CONTEXT,
        max_prefill_rows=256,
        page_size=1,
        distributed_addr=f"tcp://127.0.0.1:{2361 + rank}",
    )
    # num_pages already reflects model loading and the smallest KV pool across TP ranks.
    capacity = engine.engine.num_pages * engine.config.page_size
    if capacity < ROLLOUT_CONTEXT:
        raise RuntimeError(
            f"KV pool has {capacity} tokens; one full rollout reserves {ROLLOUT_CONTEXT}"
        )
    free, _ = torch.cuda.mem_get_info(tp_rank)
    _, _, workspace = rollout_memory(model, tp_size)
    available = torch.tensor([free], dtype=torch.int64)
    if tp_size > 1:
        torch.distributed.all_reduce(
            available, op=torch.distributed.ReduceOp.MIN, group=engine.engine.tp_cpu_group
        )
    concurrency = min(
        engine.config.max_running_req,
        capacity // ROLLOUT_CONTEXT,
        max(1, int(0.75 * available.item()) // workspace),
    )
    if tp_rank == 0:
        print(
            json.dumps(
                {
                    "event": "rollout_capacity",
                    "replica": rank,
                    "tp_size": tp_size,
                    "device": torch.cuda.get_device_name(tp_rank),
                    "free_bytes": available.item(),
                    "kv_tokens": capacity,
                    "reserved_tokens_per_rollout": ROLLOUT_CONTEXT,
                    "concurrency": concurrency,
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    vocab = json.dumps(engine.tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False).encode()
    if rank == 0 and tp_rank == 0:
        (OUT / "vocab.sha256").write_text(hashlib.sha256(vocab).hexdigest())
    manifest = split_manifest(role)
    train_ids = set(manifest.get("train", []))
    eos_policy = os.environ.get("MATH500_EOS_POLICY", "after_delivery")
    if eos_policy not in {"after_delivery", "first_eos"}:
        raise ValueError(f"Unknown MATH500_EOS_POLICY: {eos_policy}")
    print(
        f"Starting {role} group {rank}/{groups}, TP rank {tp_rank}/{tp_size} on {torch.cuda.get_device_name(tp_rank)}",
        flush=True,
    )
    try:
        for k in KS:
            cache = rollout_cache(role, eos_policy, k)
            cache.mkdir(parents=True, exist_ok=True)
            completed = strict_correct = final_correct = 0

            def report(answers, resumed):
                nonlocal completed, strict_correct, final_correct
                completed += len(answers)
                strict_correct += sum(row["correct"] for row in answers)
                final_correct += sum(row["final_box_correct"] for row in answers)
                print(
                    json.dumps(
                        {
                            "event": "rollout_progress",
                            "role": role,
                            "k": k,
                            "replica": rank,
                            "replicas": groups,
                            "completed": completed,
                            "resumed": resumed,
                            "strict_correct": strict_correct,
                            "final_box_correct": final_correct,
                            "accuracy": strict_correct / completed,
                            "final_box_accuracy": final_correct / completed,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )

            missing = []
            for start in range(CHECKPOINT_ROWS * rank, len(rows), CHECKPOINT_ROWS * groups):
                chunk = cache / f"{start:04d}.jsonl.gz"
                complete = False
                if tp_rank == 0 and chunk.exists():
                    try:
                        with gzip.open(chunk, "rt") as saved:
                            cached = [json.loads(line)["answer"] for line in saved]
                            indices = [row["index"] for row in cached]
                        if indices == list(range(start, min(start + CHECKPOINT_ROWS, len(rows)))):
                            complete = True
                    except (EOFError, OSError, ValueError):
                        pass
                if tp_size > 1:
                    decision = [complete]
                    torch.distributed.broadcast_object_list(decision, src=0)
                    complete = decision[0]
                if complete:
                    if tp_rank == 0:
                        report(cached, True)
                    continue
                missing.extend(range(start, min(start + CHECKPOINT_ROWS, len(rows))))
            entries = []
            for offset in range(0, len(missing), concurrency):
                indices = missing[offset : offset + concurrency]
                batch = await asyncio.gather(
                    *(
                        collect_correction_example(
                            engine,
                            rows[i],
                            dataset=DATASET,
                            dataset_revision=REVISION,
                            dataset_split="train",
                            dataset_index=i,
                            k_steps=k,
                            max_tokens=TOKEN_CAP,
                            precision=precision,
                            stop_at_first_eos=eos_policy == "first_eos",
                            record_training="MATH500_ADAPTER" not in os.environ,
                        )
                        for i in indices
                    )
                )
                if tp_rank != 0:
                    continue
                for x in batch:
                    i = x["dataset_index"]
                    split = ("train" if i in train_ids else "test") if manifest else "unassigned"
                    ok = x["answer_evaluation"]["label"] == "correct"
                    answer = {
                        "index": i,
                        "k": k,
                        "split": split,
                        "correct": ok,
                        "answer": x["answer"],
                        "generated_answer": x["output_text"],
                        "label": x["answer_evaluation"]["label"],
                        "correction_delivered": x["correction_delivered"],
                        "final_box_correct": bool(
                            x["answer_evaluation"]["answers"]
                            and x["answer_evaluation"]["answers"][-1]["correct"]
                        ),
                    }
                    if role != "after":
                        ids = x["output_tokens"]
                        eos = engine.tokenizer.eos_token_id
                        x["ended_with_eos"] = ids[-1] == eos
                        visible = ids[:-1] if x["ended_with_eos"] else ids
                        decode = lambda seq: engine.tokenizer.decode(
                            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        full = decode(visible)
                        pre = decode(visible[:k]) if k > 0 else ""
                        while pre and not full.startswith(pre):
                            pre = pre[:-1]
                        x.update(
                            split=split,
                            correct=ok,
                            text_before_delivery=pre,
                            text_after_delivery=full[len(pre) :],
                            trace=asdict(x["trace"]),
                        )
                    entries.append({"answer": answer, "trace": x if role != "after" else None})
                    start = i - i % CHECKPOINT_ROWS
                    if i + 1 == min(start + CHECKPOINT_ROWS, len(rows)):
                        chunk = cache / f"{start:04d}.jsonl.gz"
                        temporary = chunk.with_suffix(".pending")
                        with gzip.open(temporary, "wt", compresslevel=1) as saved:
                            for entry in entries:
                                saved.write(
                                    json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
                                )
                        temporary.replace(chunk)
                        report([entry["answer"] for entry in entries], False)
                        entries.clear()
    finally:
        await engine.close()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_adapters(root, model, arrow):
    spec = json.loads((root / "sweep.json").read_text())
    if spec["model"] != model or spec["dataset_sha256"] != sha256(arrow):
        raise ValueError(f"Expected {spec['model']} and the original Sharded MATH-500 Arrow file")
    split = json.loads((root / "split.json").read_text())
    train, test = set(split["train"]), set(split["test"])
    if not train or not test or train & test or not (train | test) <= set(range(500)):
        raise ValueError("Invalid train/test IDs")
    adapters = spec["adapters"]
    if not adapters:
        raise ValueError("Empty sweep")
    for name, hashes in adapters.items():
        if not re.fullmatch(r"checkpoint-[0-9]+", name):
            raise ValueError(f"Invalid checkpoint name {name}")
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            path = root / "checkpoints" / name / filename
            if sha256(path) != hashes[filename]:
                raise ValueError(f"Checksum mismatch: {path}")
    return spec, split


def summarize_adapter(name, results, ks, split):
    """Rank by strict accuracy on the full grid. Keep unseen and held-out IDs separate."""
    train, test = set(split["train"]), set(split["test"])
    row = {
        "checkpoint": name,
        "correct": 0,
        "total": 0,
        "final_box_correct": 0,
        "unseen_correct": 0,
        "unseen_total": 0,
        "held_out_correct": 0,
        "held_out_total": 0,
    }
    for k in ks:
        answers = json.loads((results / str(k) / "answers.json").read_text())
        if [(a["index"], a["k"]) for a in answers] != [(i, k) for i in range(500)]:
            raise ValueError(f"Incomplete or unordered answers for {name}, K={k}")
        row[f"k_{k}"] = sum(a["correct"] for a in answers)
        row["correct"] += row[f"k_{k}"]
        row["total"] += len(answers)
        row["final_box_correct"] += sum(a["final_box_correct"] for a in answers)
        for key, ids in (("unseen", set(range(500)) - train), ("held_out", test)):
            row[f"{key}_correct"] += sum(answers[i]["correct"] for i in ids)
            row[f"{key}_total"] += len(ids)
    row["accuracy"] = row["correct"] / row["total"]
    return row


def publish_ranking(out, rows, expected):
    ranking = sorted(rows, key=lambda x: (-x["correct"], x["checkpoint"]))
    leaders = [r["checkpoint"] for r in ranking if r["correct"] == ranking[0]["correct"]]
    report = {
        "completed": len(rows),
        "expected": expected,
        "best": leaders if len(rows) == expected else [],
        "ranking": ranking,
    }
    if report["best"]:
        # Keep the ordinary after outputs at their original paths for consumers.
        winner = out / report["best"][0]
        report.update(json.loads((winner / "metrics.json").read_text()))
        for k in KS:
            shutil.copytree(winner / str(k), out / str(k), dirs_exist_ok=True)
        shutil.copyfile(winner / "vocab.sha256", out / "vocab.sha256")
    with (out / "ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ranking[0].keys())
        writer.writeheader()
        writer.writerows(ranking)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({"event": "sweep_progress", "completed": len(rows), "leaders": leaders}),
        flush=True,
    )


def evaluate_adapters(root, arrow):
    model, work, state, out = Path(run.model), run.work_dir, run.state_dir, OUT
    rollout = Path(sys.argv[0]).resolve()
    spec, split = validate_adapters(root, os.environ["ASYNCLLM_MODEL"], arrow)
    settings = {
        "engine": os.environ["ASYNCLLM_ENGINE_COMMIT"],
        "base_config": sha256(model / "config.json"),
        "tp": os.getenv("MATH500_TP_SIZE", "1"),
        "eos_policy": os.getenv("MATH500_EOS_POLICY", "after_delivery"),
        "ks": KS,
        "max_tokens": TOKEN_CAP,
        "split": split,
        "bundle": spec,
    }
    encoded = json.dumps(settings, sort_keys=True).encode()
    cache = state / "sweep" / hashlib.sha256(encoded).hexdigest()
    (out / "sweep.json").write_bytes(encoded)
    names = sorted(spec["adapters"])
    rows = []
    for name in names:
        saved = cache / name
        results = saved / "results"
        done = saved / "complete"
        print(
            f"Evaluating {name} ({len(rows) + 1}/{len(names)}), resumed={done.exists()}", flush=True
        )
        if not done.exists():
            results.mkdir(parents=True, exist_ok=True)
            # One CPU merge and one FP16 model on disk at a time. Each evaluation
            # launches a fresh process, including its own TP groups and CUDA state.
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                env = dict(
                    os.environ,
                    ASYNCLLM_WORK_DIR=scratch,
                    ASYNCLLM_OUTPUT_DIR=str(results),
                    ASYNCLLM_STATE_DIR=str(saved),
                    MATH500_ADAPTER=str(root / "checkpoints" / name),
                    MATH500_SPLIT=str(root / "split.json"),
                )
                subprocess.run([sys.executable, str(rollout)], env=env, check=True)
        row = summarize_adapter(name, results, KS, split)
        done.touch()
        shutil.copytree(results, out / name, dirs_exist_ok=True)
        rows.append(row)
        publish_ranking(out, rows, len(names))
