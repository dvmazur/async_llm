"""Four-block async image correction evaluation. No OpenRouter calls.

Persistent views: thinker=[prompt,image,thinker], writer=[prompt,image,thinker,writer].
Text-only probes read the existing thinker/writer caches and prefill only a suffix.
All mutations happen between completed decode rounds, never while a reader is live.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from math import ceil
from pathlib import Path

import torch
from minisgl.llm import AsyncLLM
from minisgl.parquet_images import image_inputs, pixel_digest
from minisgl.shared_cache import AsyncContext
from minisgl.training import RecordedAsyncLLM
from transformers import AutoProcessor

from minisgl_examples.demos.async_thoughts.demo import Prompting
from minisgl_examples.demos.async_thoughts.engine import (
    encode,
    ends_with_double_newline,
    single_token_id,
    vocab_id_or_none,
)
from minisgl_examples.training.recording import build_training_example, record_sample

from . import pause
from .dataset import DATASET_FILE, DATASET_REPO, DATASET_REVISION, DATASET_SHA256, dataset_path

REMINDER = ' ... [SYSTEM: additional user input detected; recheck the updated image]\n'
PROTOCOL = 'four_blocks_image_replace_suffix_probe_v2'


def arguments(argv=None, *, default_k_steps=64):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, help='Local pinned Parquet (default: DATASET or Hugging Face)')
    p.add_argument('--model-name', default='Qwen/Qwen3.8-27B')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--k-steps', type=int, default=default_k_steps, help='Thinker tokens before replacement; 0=corrected from start, -1=never')
    p.add_argument('--pause', action='store_true',
                   help='Hold an early writer answer until the image changes; resume with a reminder')
    p.add_argument('--budget', type=int, help='Per-stream cap (default 16384 total, or 8192 after replacement with --pause)')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int)
    p.add_argument('--unrecorded', action='store_true', help='Run the same loop without collecting a training trace')
    p.add_argument('--shard-to-prompt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--shard-to-thinker', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--writer-reminder', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--defer-writer-reminder', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--probe-period', type=int, default=30)
    p.add_argument('--temperature', type=float, default=.6)
    p.add_argument('--top-p', type=float, default=.95)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--memory-ratio', type=float, default=.8)
    p.add_argument('--kv-tokens', type=int, default=98304, help='Explicit KV capacity; 0 uses memory-ratio')
    p.add_argument('--max-prefill-rows', type=int, default=256)
    p.add_argument('--max-seq-len', type=int, default=65536)
    p.add_argument('--max-image-pixels', type=int, default=1048576)
    p.add_argument('--distributed-port', type=int, default=2371)
    p.add_argument('--prepare-only', action='store_true', help='CPU processor/parity checks only')
    a = p.parse_args(argv)
    if a.budget is None:
        a.budget = pause.POST_BUDGET if a.pause else 16384
    if a.pause and (a.k_steps == -1 or not a.writer_reminder):
        p.error('--pause requires an image correction and a writer reminder')
    if a.budget <= 0 or a.probe_period <= 0 or (
        a.k_steps is not None and (a.k_steps < -1 or (not a.pause and a.k_steps >= a.budget))
    ):
        p.error('Invalid K, per-stream budget or probe period')
    if a.temperature < 0 or not 0 < a.top_p <= 1 or a.top_k < 0:
        p.error('Invalid sampling parameters')
    if a.kv_tokens < 0 or a.max_prefill_rows < 1 or a.max_image_pixels < 65536:
        p.error('Invalid cache/prefill/image limits')
    return a


def sample(logits, forbidden, a):
    scores = logits.flatten().float().clone()
    scores[forbidden] = -float('inf')
    if a.temperature == 0:
        return int(scores.argmax())
    scores /= a.temperature
    if 0 < a.top_k < scores.numel():
        scores[scores < torch.topk(scores, a.top_k).values[-1]] = -float('inf')
    if a.top_p < 1:
        values, order = scores.sort(descending=True)
        remove = values.softmax(-1).cumsum(-1) > a.top_p
        remove[1:] = remove[:-1].clone(); remove[0] = False
        scores[order[remove]] = -float('inf')
    return int(torch.multinomial(scores.softmax(-1), 1))


def prepare_pair(processor, row, a):
    pair = {s: image_inputs(processor, row['inputs']['image_'+s], a.max_image_pixels)
            for s in ('before', 'after')}
    for field in ('input_ids', 'image_grid_thw', 'mm_token_type_ids'):
        if not torch.equal(pair['before'][field], pair['after'][field]):
            raise ValueError(f'Image processor parity mismatch: {row["id"]}/{field}')
    return pair


def serialize_trace(trace, image_blocks, source):
    """Keep request order and replay metadata, referring each image prefill to its dataset input."""
    data = asdict(replace(trace, batches=[]))
    data["parquet_images"] = source
    for batch in trace.batches:
        requests = []
        for req in batch.requests:
            pixels = req.pixel_values
            if pixels is None:
                requests.append(asdict(req))
                continue
            request = asdict(replace(req, pixel_values=None))
            request["pixel_values"] = {
                "column": image_blocks[req.write_to],
                "shape": pixels.shape,
                "dtype": pixels.dtype,
                "sha256": pixel_digest(pixels.to_tensor()),
            }
            requests.append(request)
        data["batches"].append({"step": batch.step, "kind": batch.kind, "requests": requests})
    return data


async def replace_image(llm, old_image, prompt, prepared, contexts):
    """Caller guarantees no active forward/probe. Retain text caches unchanged."""
    await llm.free_block(old_image)
    new_image = await llm.create_block()
    try:
        await llm.prefill_block(**prepared, cache_view=[prompt], write_to=new_image)
    except BaseException:
        await llm.free_block(new_image)
        raise
    for ctx in contexts:
        ctx.cache_view = [new_image if b is old_image else b for b in ctx.cache_view]
    return new_image


async def append_note(llm, ctx, block, ids):
    # Preserve the last emitted token before inserting a control/input fragment.
    if ctx.next_input_id is not None:
        await llm.forward(cache_view=ctx)
        ctx.next_input_id = None
    out = await llm.forward(ids, cache_view=ctx.cache_view, write_to=block)
    return out.logits  # sampled and counted on the next normal decode round


class SuffixProbe:
    """Read live text KV without replaying history or mutating either stream.

    This is deliberately a new protocol: cached stream representations retain
    their original conditioning, unlike the v1 text replay under a new prefix.
    The image and prompt blocks are NOT in the probe view. Pending tokens live
    in temporary blocks, in thinker-before-writer order, so the stream contexts
    and their next_input_id values stay untouched. Only the fixed decision
    suffix and at most two pending tokens are processed per probe.
    """

    def __init__(self, llm, tokenizer, prompting):
        self.llm = llm
        instruction = prompting.mode_switching_prompt.replace(
            'thoughts and response below', 'thoughts and response above')
        self.suffix = encode('\n' + instruction + prompting.mode_switching_question, tokenizer)
        self.yes_id = single_token_id('yes', tokenizer)
        self.no_id = single_token_id('no', tokenizer)
        self.calls = self.input_tokens = self.pending_tokens = 0
        self.elapsed_seconds = 0.0

    async def check(self, thinker, writer):
        started = time.monotonic()
        temporary = []
        pending_count = 0
        view = [thinker.output_block]
        try:
            if thinker.next_input_id is not None:
                tail = await self.llm.create_block()
                temporary.append(tail)
                # Explicit prefill avoids the decode path's unused sampler,
                # so probing does not consume generation RNG state.
                await self.llm.prefill_block(
                    input_ids=torch.tensor([thinker.next_input_id], dtype=torch.int32),
                    cache_view=view, write_to=tail, return_logits=False)
                view.append(tail)
                pending_count += 1
            view.append(writer.output_block)
            ids = self.suffix
            if writer.next_input_id is not None:
                ids = torch.cat([torch.tensor([writer.next_input_id], dtype=torch.int32), ids])
                pending_count += 1
            block = await self.llm.create_block()
            temporary.append(block)
            out = await self.llm.prefill_block(
                input_ids=ids, cache_view=view, write_to=block, return_logits=True)
            yes = float(out.logits[self.yes_id])
            no = float(out.logits[self.no_id])
            self.calls += 1
            self.pending_tokens += pending_count
            self.input_tokens += len(self.suffix) + pending_count
            return yes > no, yes, no
        finally:
            for block in reversed(temporary):
                await self.llm.free_block(block)
            self.elapsed_seconds += time.monotonic() - started

    def stats(self):
        return {'calls': self.calls, 'suffix_tokens': len(self.suffix),
                'input_tokens': self.input_tokens, 'pending_tokens': self.pending_tokens,
                'elapsed_seconds': self.elapsed_seconds}


async def generate(llm, tokenizer, inputs, pair, a, samples=None, *, image_blocks=None):
    # Only the input subrecord enters generation, never labels or provenance.
    question = inputs['text_shard_1']
    if a.k_steps == 0:
        question += '\n\n' + inputs['text_shard_2']
    prompting = Prompting('Reason step by step and put the final answer in \\boxed{}.\n\n'+question)
    probe = SuffixProbe(llm, tokenizer, prompting)
    blocks = [await llm.create_block() for _ in range(4)]
    prompt, image, thinker, writer = blocks
    emitted = {'thinker': [], 'writer': []}
    events = []
    injected = a.k_steps == 0
    use_pause = getattr(a, "pause", False)
    was_paused = False
    stopped_on_box = False
    cut = 0
    thinker_limit = a.budget + (a.k_steps if use_pause else 0)
    writer_limit = thinker_limit
    pending_reminder = False
    writer_active = False
    hit_eos = False
    queued = {}
    try:
        await llm.forward(encode(prompting.input_prompt, tokenizer), write_to=prompt, return_logits=False)
        await llm.prefill_block(**pair['after' if injected else 'before'], cache_view=[prompt], write_to=image)
        if image_blocks is not None:
            image_blocks[image.block_id] = "image_after" if injected else "image_before"
        await llm.forward(encode(prompting.thinker_output_prefix, tokenizer), [prompt,image,thinker], return_logits=False)
        await llm.forward(encode(prompting.writer_output_prefix, tokenizer), [prompt,image,thinker,writer], return_logits=False)
        nn = single_token_id('\n\n', tokenizer)
        contexts = {'thinker': AsyncContext([prompt,image,thinker], next_input_id=nn),
                    'writer': AsyncContext([prompt,image,thinker,writer], next_input_id=nn)}
        forbid = {role: [i for name in names if (i := vocab_id_or_none(tokenizer,name)) is not None]
                  for role,names in [('thinker',['</think>','<|im_start|>','<|im_end|>','<|endoftext|>']),
                                     ('writer',['</think>','<|im_start|>','<|endoftext|>'])]}
        def cursor():
            if samples is not None:
                trace = llm.get_trace()
                return len(trace.batches), trace.num_tokens

        async def note(role, ids):
            ctx = contexts[role]
            pos = cursor()
            logits = await append_note(llm, ctx, ctx.output_block, ids)
            return logits, pos

        async def tick(role):
            ctx = contexts[role]
            if role in queued:
                logits, pos = queued.pop(role)
            else:
                pos = cursor()
                logits = (await llm.forward(cache_view=ctx)).logits
            token = sample(logits, forbid[role], a)
            if use_pause and role == "writer" and not injected and token == tokenizer.eos_token_id:
                # This sample is intercepted by the scheduler. It is neither
                # an emitted token nor a target on the preceding logit row.
                ctx.next_input_id = None
                return token
            if samples is not None:
                record_sample(llm, samples, block_id=ctx.output_block.block_id,
                              write_end=ctx.output_block.num_tokens, batch_cursor=pos[0],
                              row_cursor=pos[1], token=token, logits=logits)
            ctx.next_input_id = token
            emitted[role].append(token)
            if len(emitted[role]) % 128 == 0:
                print(f"  {role}: {len(emitted[role])} tokens",flush=True)
            return token

        while len(emitted['writer']) < writer_limit:
            n = len(emitted['thinker'])
            if not injected and a.k_steps > 0 and n >= a.k_steps:
                # No pending engine requests at this boundary. Image sees the
                # updated prompt; historical thinker/writer KV is not replayed.
                if a.shard_to_prompt:
                    await llm.forward(encode('\n\n'+inputs['text_shard_2']+'\n',tokenizer),
                                      [prompt], write_to=prompt, return_logits=False)
                blocks.remove(image)  # replace_image owns freeing the old block
                image = await replace_image(llm,image,prompt,pair['after'],contexts.values())
                if image_blocks is not None:
                    image_blocks[image.block_id] = "image_after"
                blocks.append(image)
                cut = len(emitted["writer"])
                change = {"event": "image_replaced", "thinker_tokens": n, "writer_tokens": cut}
                if use_pause:
                    writer_limit = cut + a.budget
                    events.append(change)
                if a.shard_to_thinker:
                    queued['thinker'] = await note('thinker',
                        encode('\n\n'+inputs['text_shard_2']+'\n',tokenizer))
                if a.writer_reminder:
                    if a.defer_writer_reminder and not was_paused:
                        pending_reminder = True
                    else:
                        queued['writer'] = await note('writer',encode(REMINDER,tokenizer))
                        events.append({'event':'writer_reminder','deferred':False,
                                       'thinker_tokens':n,'writer_tokens':len(emitted['writer'])})
                if was_paused:
                    writer_active = True
                    events.append({"event": "writer_resumed", "thinker_tokens": n, "writer_tokens": cut})
                injected = True
                if not use_pause:
                    events.append(change)  # Preserve legacy event ordering.
                print(f"  image replaced at thinker={n}, writer={len(emitted['writer'])}",flush=True)
            thinker_done = n >= thinker_limit
            if thinker_done:
                writer_active = True
            roles = ([] if thinker_done else ['thinker']) + (['writer'] if writer_active else [])
            # Barrier waits for BOTH decodes before any shared-cache mutation.
            tokens = await asyncio.gather(*(tick(role) for role in roles), return_exceptions=True)
            for token in tokens:
                if isinstance(token, BaseException):
                    raise token
            for role, token in zip(roles,tokens):
                if role == 'writer':
                    eos = token == tokenizer.eos_token_id
                    if use_pause and (not injected or was_paused):
                        closed = False
                        if not eos and "}" in tokenizer.decode([token]):
                            text = tokenizer.decode(emitted["writer"][cut:], skip_special_tokens=True)
                            closed = pause.last_answer(text) is not None
                        if not injected and (eos or closed):
                            was_paused = True
                            writer_active = False
                            events.append({
                                "event": "writer_paused", "reason": "eos" if eos else "box",
                                "thinker_tokens": len(emitted["thinker"]),
                                "writer_tokens": len(emitted["writer"]),
                            })
                            continue
                        if injected and closed:
                            stopped_on_box = True
                            break
                    if eos:
                        hit_eos = True
                        break
                    boundary = token == nn or ends_with_double_newline(emitted['writer'],tokenizer)
                    if boundary and pending_reminder:
                        queued['writer'] = await note('writer',encode(REMINDER,tokenizer))
                        pending_reminder = False
                        events.append({'event':'writer_reminder','thinker_tokens':len(emitted['thinker']),
                                       'writer_tokens':len(emitted['writer'])})
                    if boundary and not thinker_done:
                        writer_active = False
            if hit_eos or stopped_on_box:
                break
            if was_paused and not injected:
                continue  # A probe must not wake the writer before the switch.
            n = len(emitted['thinker'])
            if not thinker_done and (n % a.probe_period == 0 or ends_with_double_newline(emitted['thinker'],tokenizer)):
                writer_active, yes, no = await probe.check(contexts['thinker'], contexts['writer'])
                events.append({'event':'probe','thinker_tokens':n,'writer_tokens':len(emitted['writer']),
                               'write':writer_active,'yes_logit':yes,'no_logit':no})
        extra = {}
        if use_pause:
            suffix = emitted["writer"][cut:]
            extra = {
                "writer_after": tokenizer.decode(suffix, skip_special_tokens=True),
                "post_writer_tokens": len(suffix),
                "stop_reason": "post_box" if stopped_on_box else "eos" if hit_eos else "writer_limit",
            }
        return {**extra, 'role_blocks': {'thinker': thinker.block_id, 'writer': writer.block_id}, 'generated_text':tokenizer.decode(emitted['writer'],skip_special_tokens=True),
                'thinker_text':tokenizer.decode(emitted['thinker'],skip_special_tokens=True),
                'token_ids':emitted,'events':events,'image_replaced':any(e['event']=='image_replaced' for e in events),
                'final_image':'after' if injected else 'before','hit_eos':hit_eos,
                'writer_reminder_pending':pending_reminder, 'probe_stats':probe.stats()}
    finally:
        for block in reversed(blocks):
            await llm.free_block(block)



def sample_ids(a):
    import pyarrow.parquet as pq
    a.dataset = dataset_path(a.dataset)
    if hashlib.sha256(a.dataset.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Expected the pinned diverse_corrections_v3 Parquet")
    indices = pq.read_table(a.dataset, columns=["id"]).column("id").to_pylist()
    end = len(indices) if a.end is None else a.end
    if not 0 <= a.start < end <= len(indices):
        raise ValueError("Invalid sample range")
    return indices


async def run(a):
    indices = sample_ids(a)
    a.output.mkdir(parents=True, exist_ok=False)
    end = len(indices) if a.end is None else a.end
    await run_jobs(a, indices, ((idx, a.k_steps, a.output) for idx in range(a.start, end)))


def cache_pages(a):
    # TRTLLM overrides single-token pages to 64 on these GPUs. The engine
    # takes a page count, whereas the CLI specifies capacity in tokens.
    size = 1
    if a.pause and torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (10, 0), (10, 3), (10, 7)
    ):
        size = 64
    return size, ceil(a.kv_tokens / size) or None


async def run_jobs(a, indices, jobs, *, teacher=None):
    """Use the same engine for recorded rollouts and independent fixed50 evaluation."""
    import pyarrow.parquet as pq

    processor = AutoProcessor.from_pretrained(a.model_name)
    previous_idx = None
    llm = None
    try:
        for idx, k, output in jobs:
            a = argparse.Namespace(**(vars(a) | {"k_steps": k, "output": output}))
            print(f"row={idx} id={indices[idx]} k={k} output={output}", flush=True)
            if idx != previous_idx:
                row, = pq.read_table(a.dataset, filters=[("id", "=", indices[idx])]).to_pylist()
                pair = prepare_pair(processor, row, a)
                previous_idx = idx
            if a.prepare_only:
                continue
            prompt_length = len(encode(row["inputs"]["text_shard_1"], processor.tokenizer))
            cap = a.budget + (k if a.pause else 0)
            if prompt_length + len(pair["before"]["input_ids"]) + 2 * cap + 2048 > a.max_seq_len:
                raise ValueError("Context budget unsafe; increase --max-seq-len")
            if llm is None:
                page_size, pages = cache_pages(a)
                llm = AsyncLLM(a.model_name,dtype=torch.bfloat16,max_running_req=4,
                               cuda_graph_bs=[1,2],cuda_graph_max_bs=2,memory_ratio=a.memory_ratio,
                               page_size=page_size,max_seq_len_override=a.max_seq_len,
                               num_page_override=pages,max_prefill_rows=a.max_prefill_rows,
                               distributed_addr=f'tcp://127.0.0.1:{a.distributed_port}')

            seed = a.seed + idx
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            samples = None if a.unrecorded else {}
            image_blocks = None if a.unrecorded else {}
            with (nullcontext(llm) if a.unrecorded else RecordedAsyncLLM(llm)) as engine:
                result = await generate(engine, processor.tokenizer, row["inputs"], pair, a, samples,
                                        image_blocks=image_blocks)
                if samples is not None:
                    example = build_training_example(engine, samples)
                    trace = example.pop("trace")
                    by_block = {block: [] for block in result["role_blocks"].values()}
                    for i, token in enumerate(trace.tokens):
                        if i in samples:
                            by_block[token.block].append(samples[i][0])
                    for role, block in result["role_blocks"].items():
                        if by_block[block] != result["token_ids"][role]:
                            raise ValueError(f"Misaligned targets for {role}")
                    source = {
                        "repo": DATASET_REPO, "revision": DATASET_REVISION, "file": DATASET_FILE,
                        "sha256": DATASET_SHA256, "id": row["id"],
                        "processor": a.model_name,
                        "processor_revision": processor.tokenizer.init_kwargs.get("_commit_hash"),
                        "max_image_pixels": a.max_image_pixels,
                    }
                    if teacher is not None:
                        # Keep training records portable across HF cache locations.
                        source["processor"], source["processor_revision"] = teacher
                        result["model_id"], result["model_revision"] = teacher
                    result.update(trace=serialize_trace(trace, image_blocks, source), **example)
            result.update(model=a.model_name, sample_seed=seed, id=row["id"], idx=idx,
                          protocol=pause.PROTOCOL if a.pause else PROTOCOL, dataset_sha256=DATASET_SHA256,
                          config=vars(a), labels=row["labels"])
            if a.pause:
                pause.prediction(result)  # Check pause, replacement and resume before writing.
            path = a.output / (row["id"] + ".json")
            temp = path.with_suffix(".tmp")
            with temp.open("w") as f:
                json.dump(result, f, default=str)
            temp.replace(path)
    finally:
        if llm is not None:
            await llm.close()


if __name__ == "__main__":
    asyncio.run(run(arguments()))
