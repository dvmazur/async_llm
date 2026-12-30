"""Hogwild with two synchronized workers and a native thinking prompt.

Adapted from w33rew/AsyncLLM-Verl at bdca440064b0d40df25f9972023be24474099af4,
async_llm/scripts/minisgl_examples/training/parallel_thinking/native_workers.py.
"""

from __future__ import annotations

import math
import sys
import time
from contextlib import aclosing
from dataclasses import asdict

from minisgl.core import SamplingParams
from minisgl.shared_cache import AsyncContext

from minisgl_examples.training import recording

from .rollout import WORKERS, MathFormatting, one_token, together

# The native protocol is from dvmazur/async_llm at 643decd1.
PUBLICATION_POLICY = "encoded_separator_v1"
ANSWER_POLICY = "eos_worker_last_box_v1"

ANSWER_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def last_box(text: str, *, numeric_only: bool = False) -> str | None:
    marker = "\\boxed{"
    end = len(text)
    while (start := text.rfind(marker, 0, end)) >= 0:
        content = start + len(marker)
        depth, escaped = 1, False
        for index in range(content, len(text)):
            char = text[index]
            if char == "\\":
                escaped = not escaped
                continue
            if not escaped and char == "{":
                depth += 1
            elif not escaped and char == "}":
                depth -= 1
                if not depth:
                    answer = text[content:index].strip()
                    if answer:
                        if not numeric_only:
                            return answer
                        try:
                            if math.isfinite(float(answer)):
                                return answer
                        except ValueError:
                            pass
                    break
            escaped = False
        end = start
    return None


def _eos_ids(tokenizer, config):
    ids = set()
    hf_config = getattr(config, "hf_config", None)
    model_config = hf_config.get_text_config() if hf_config is not None else None
    generation_config = getattr(config, "generation_config", None)
    for value in (
        tokenizer.eos_token_id,
        getattr(generation_config, "eos_token_id", None),
        getattr(model_config, "eos_token_id", None),
    ):
        if value is not None:
            ids.update([value] if isinstance(value, int) else value)
    return ids


async def run_native_workers(
    llm,
    *,
    problem,
    max_steps,
    answer_steps,
    sampling=None,
    samples=None,
):
    if max_steps < 1 or answer_steps < 1:
        raise ValueError("Native Hogwild requires positive generation budgets")
    tokenizer = llm.tokenizer
    config = getattr(llm, "config", None)
    max_context_tokens = getattr(config, "max_seq_len", None)
    fmt = MathFormatting(tokenizer, WORKERS)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{ANSWER_INSTRUCTION}\n\n{problem}"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="xhigh",
    )
    prompt_ids = encode(prompt)
    eos = _eos_ids(tokenizer, config)
    try:
        vocab = tokenizer.get_vocab()
        opening, closing = (vocab[tag] for tag in ("<think>", "</think>"))
    except KeyError as exc:
        raise ValueError("Native Hogwild requires <think> and </think> tokens") from exc
    cue = "\n\nThe final answer is \\boxed{"
    cues = {False: (cue, encode(cue)), True: ("</think>" + cue, encode("</think>" + cue))}
    separator = encode(fmt.sep)
    reserve = max(len(ids) for _, ids in cues.values()) + 2 * len(separator) + answer_steps
    if max_context_tokens is not None and len(prompt_ids) + reserve + 2 > max_context_tokens:
        raise ValueError("Context must fit the prompt, one parallel round and the final answer")

    names = fmt.workers
    history, current, sampled = [], [[], []], [[], []]
    merge_events, publications = [], []
    blocks = []
    try:
        for _ in range(4):
            blocks.append(await llm.create_block())
        common, alice, bob, answer_block = blocks
        workers = (alice, bob)
        contexts = [
            AsyncContext(cache_view=[common, bob, alice]),
            AsyncContext(cache_view=[common, alice, bob]),
        ]
        rates = sampling or SamplingParams(temperature=0.0, max_tokens=1)
        initial_tokens = []

        async def sample_first(block):
            if samples is not None:
                trace = llm.get_trace()
                batch_cursor, row_cursor = len(trace.batches), trace.num_tokens
            logits = (await llm.forward(prompt_ids, write_to=block, return_logits=True)).logits
            token = int((await llm.sample(logits, **asdict(rates))).item())
            if samples is not None:
                recording.record_sample(
                    llm,
                    samples,
                    block_id=block.block_id,
                    write_end=len(prompt_ids),
                    batch_cursor=batch_cursor,
                    row_cursor=row_cursor,
                    token=token,
                    logits=logits,
                )
            return token, logits

        first, logits = await sample_first(common)
        initial_tokens.append(first)
        if samples is not None:
            # Both actions sample the same prompt distribution. Replay needs a separate row per action.
            second, _ = await sample_first(answer_block)
            await llm.free_block(answer_block)
        else:
            second = int((await llm.sample(logits, **asdict(rates))).item())
        initial_tokens.append(second)
        del logits
        ready = []
        step_indices = [1, 1]
        rounds = 0
        stop_reason, eos_worker, eos_id = "max_steps", None, None
        started = time.perf_counter()

        async def advance(i):
            if rounds == 0:
                token = initial_tokens[i]
                contexts[i].next_input_id = token
            else:
                token = await one_token(llm, contexts[i], (), sampling, samples=samples)
            sampled[i].append(token)
            if token in eos:
                contexts[i].next_input_id = None
            else:
                current[i].append(token)
            return token

        async def publish(i):
            block = workers[i]
            encoded = block.num_tokens
            paragraph = current[i][:encoded]
            assert block.token_ids == paragraph
            assert len(current[i]) - encoded == int(contexts[i].next_input_id is not None)
            if not paragraph:
                return
            await llm.append_block(common, block)
            history.extend(paragraph)
            assert common.token_ids == prompt_ids + history
            local_step = step_indices[i]
            publications.append(
                {
                    "round": rounds,
                    "worker": names[i],
                    "step": local_step,
                    "committed_token_count": encoded,
                    "next_prefix_ids": [],
                }
            )
            merge_events.append(
                {
                    "worker": names[i],
                    "step": local_step,
                    "tokens": encoded,
                    "generated": tuple(map(len, sampled)),
                    "text": tokenizer.decode(paragraph),
                }
            )
            await llm.free_block(block)
            step_indices[i] += 1
            current[i] = current[i][encoded:]

        for _ in range(max_steps):
            context_size = len(prompt_ids) + len(history) + sum(map(len, current))
            if max_context_tokens is not None and context_size + 2 + reserve > max_context_tokens:
                stop_reason = "context_limit"
                break
            emitted = await together(advance(0), advance(1))
            rounds += 1
            for i in ready:
                await publish(i)
            # A paragraph boundary is published after its separator has passed through decode.
            ready = [
                i
                for i in range(2)
                if contexts[i].next_input_id is not None and fmt.is_end_of_step(current[i])
            ]
            for name, token in zip(names, emitted):
                if token in eos:
                    stop_reason, eos_worker, eos_id = "eos", name, token
                    break
            if eos_worker is not None:
                break
        await together(
            *(
                llm.forward(cache_view=ctx, return_logits=False)
                for ctx in contexts
                if ctx.next_input_id is not None
            )
        )
        for i, block in enumerate(workers):
            assert block.token_ids == current[i]
        parallel_seconds = time.perf_counter() - started
        streams = dict(zip(names, sampled, strict=True))
        unfinished_steps = [
            {"worker": name, "text": tokenizer.decode(ids, skip_special_tokens=True)}
            for name, ids in zip(names, current, strict=True)
            if ids
        ]
        terminal = streams[eos_worker][:-1] if eos_worker is not None else []
        chosen = last_box(tokenizer.decode(terminal), numeric_only=True) if terminal else None
        selection = {
            "policy": ANSWER_POLICY,
            "worker": eos_worker,
            "reason": "no_eos"
            if eos_worker is None
            else "terminal_final_box"
            if chosen
            else "missing_final_box",
            "answer_token_start": 0 if eos_worker else None,
            "answer_token_end": len(terminal) if eos_worker else None,
            "selected_answer": chosen,
        }
        used_finisher = chosen is None
        suffix_ids, answer_tokens = [], []
        finisher_eos = None
        finisher_stop = "max_steps" if used_finisher else "existing_answer"
        answer_text = f"\\boxed{{{chosen}}}" if not used_finisher else ""
        if used_finisher:
            view = [common]
            for block in workers:
                view.append(block)
                await llm.forward(separator, cache_view=view, return_logits=False)
            last_tag = next(
                (
                    t
                    for block in reversed(view)
                    for t in reversed(block.token_ids)
                    if t in (opening, closing)
                ),
                None,
            )
            suffix, suffix_ids = cues[last_tag == opening]
            answer_ctx = AsyncContext(cache_view=[*view, answer_block])
            await llm.forward(suffix_ids[:-1], cache_view=answer_ctx, return_logits=False)
            answer_ctx.next_input_id = suffix_ids[-1]
            async with aclosing(
                recording.generate_with_targets(
                    llm,
                    answer_ctx,
                    samples,
                    max_steps=answer_steps,
                    sampling_params=SamplingParams(temperature=0.0, max_tokens=answer_steps),
                )
            ) as stream:
                async for token in stream:
                    if token in eos:
                        finisher_eos, finisher_stop = token, "eos"
                        break
                    answer_tokens.append(token)
                    if fmt.get_final_answer(suffix + tokenizer.decode(answer_tokens)) is not None:
                        finisher_stop = "answer"
                        break
            answer_text = suffix + tokenizer.decode(answer_tokens)
        answer = fmt.get_final_answer(answer_text)
        if answer is not None and not math.isfinite(answer):
            answer = None
        trace = {
            "prompt_ids": prompt_ids,
            "worker_token_ids": streams,
            "publications": publications,
            "decode_rounds": rounds,
            "reasoning_stop_reason": stop_reason,
            "eos_worker": eos_worker,
            "eos_token_id": eos_id,
            "answer_selection": selection,
            "boxed_answer": last_box(answer_text),
            "publication_policy": PUBLICATION_POLICY,
            "finisher": {
                "used": used_finisher,
                "mode": "cached",
                "suffix_ids": suffix_ids,
                "worker_marker_ids": separator if used_finisher else [],
                "sampled_token_ids": answer_tokens
                + ([] if finisher_eos is None else [finisher_eos]),
                "stop_reason": finisher_stop,
                "eos_token_id": finisher_eos,
            },
        }
        return {
            "problem": problem,
            "prompt_ids": prompt_ids,
            "rounds": rounds,
            "decode_rounds": rounds,
            "answer": answer,
            "answer_text": answer_text,
            "answer_ids": answer_tokens,
            "generated_tokens": {name: len(ids) for name, ids in streams.items()},
            "generated_text": {name: tokenizer.decode(ids) for name, ids in streams.items()},
            "completed_steps": len(merge_events),
            "merge_events": merge_events,
            "unfinished_steps": unfinished_steps,
            "parallel_seconds": parallel_seconds,
            "max_token_gap": 1 if rounds else 0,
            "transcript": tokenizer.decode(history) + fmt.sep.join(map(tokenizer.decode, current)),
            "trace": trace,
        }
    finally:
        # A failed engine call invalidates the recorder. Preserve the original
        # exception if the same recorder subsequently rejects cleanup.
        failed = sys.exc_info()[0] is not None
        for block in blocks:
            try:
                await llm.free_block(block)
            except RuntimeError:
                if not failed:
                    raise
