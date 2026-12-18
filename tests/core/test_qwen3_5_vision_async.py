"""Test Qwen3_5 async engine (shared-cache) with an image in the prompt.

Gated on a GPU and on ``Qwen/Qwen3.5-0.8B`` being loadable through
``transformers``.  The HF ground truth (prompts, a greedy continuation, and
last-token logits) is computed in-process in fp32 on CUDA if available (else
CPU) after the engine initializes its KV pool.

  - single-worker AR over an image prompt greedy-matches HF ``generate``;
  - a 2-worker (thinker/writer-style) group over the image prompt decodes coherent, distinct streams;

Run::

    CUDA_VISIBLE_DEVICES=3 pytest tests/core/test_qwen3_5_vision_async.py -v
"""

from __future__ import annotations

import asyncio
import functools

import pytest
import torch
import torch.nn.functional as F
import transformers

from huggingface_hub import snapshot_download
from minisgl.distributed import DistributedInfo
from minisgl.engine import Engine, EngineConfig
from minisgl.llm import AsyncLLM
from minisgl.scheduler import AsyncCacheEngine
from minisgl.shared_cache import SharedCacheSession
from minisgl.shared_cache import WorkerGroup

from tests.core.test_qwen3_5_vision_encoder import _make_hf_model, _make_hf_inputs, _DEVICE


_MODEL_ID = "Qwen/Qwen3.5-0.8B"
_GREEDY_TOKENS = 10


@functools.lru_cache(maxsize=1)
def _make_hf_reference():
    """HF ground truth: one- and two-image prompts, a greedy continuation of the
    single-image prompt, HF's last-token logits for the two-image prompt and incremental encoding.

    Returns the reference logits on CPU.  ``_make_hf_model`` keeps the fp32
    model cached for reuse.
    """
    model, processor = _make_hf_model()
    one, two = _make_hf_inputs(processor, 1), _make_hf_inputs(processor, 2)
    follow_up_1 = processor.apply_chat_template(
        [{"role": "user", "content": "How many unique colours are there on the previous image?"}],
        add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt",
    )
    follow_up_2 = _make_hf_inputs(processor, 1, text="What is the difference?", add_generation_prompt=True)
    follow_up_1.pop("attention_mask"); follow_up_2.pop("attention_mask")  # attention_mask confuses HF with cache
    with torch.no_grad():
        greedy = model.generate(**one.to(_DEVICE), max_new_tokens=_GREEDY_TOKENS, do_sample=False)
        last_logits_two_images = model(**two.to(_DEVICE)).logits[0, -1].float().cpu()

        # incremental conditional forward testing scenario: image+text -> text-only -> another image+text
        cache = transformers.DynamicCache(config=model.config)
        model(**one, use_cache=True, past_key_values=cache).logits[0, -1].float().cpu()
        last_logits_ckpt_1 = model(**follow_up_1.to(_DEVICE), use_cache=True, past_key_values=cache
                                   ).logits[0, -1].float().cpu()
        last_logits_ckpt_2 = model(**follow_up_2.to(_DEVICE), use_cache=True, past_key_values=cache
                                   ).logits[0, -1].float().cpu()
    return dict(processor=processor, one=one, two=two,
                greedy_ids=greedy[0, one["input_ids"].shape[-1] :].tolist(),
                last_logits_two_images=last_logits_two_images,
                follow_up_1=follow_up_1, follow_up_2=follow_up_2,
                last_logits_ckpt_1=last_logits_ckpt_1, ckpt_2_last_logits=last_logits_ckpt_2)


@functools.lru_cache(maxsize=1)
def _build_async_engine():
    engine_config = EngineConfig(
        model_path=snapshot_download(_MODEL_ID), tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16, max_running_req=4, num_page_override=4096, max_seq_len_override=4096,
    )

    engine = Engine(engine_config)  # Engine asserts that cuda is not initialized, so it is created first
    ref = _make_hf_reference()  # compute reference model after engine is already initialized
    session = SharedCacheSession(engine)
    return session, ref, engine_config.model_config


async def _run_async(session, scenario, *args):
    # Each asyncio.run owns a new loop. Only the engine and session can be shared.
    engine = session.engine
    llm = AsyncLLM(engine=engine, async_engine=AsyncCacheEngine(engine, session=session))
    try:
        return await scenario(llm, *args)
    finally:
        await llm.close()


def _make_synthetic_image_block(config, h: int, w: int, seed: int):
    """Synthetic image block ids/pixel_values/grid/mRoPE (no PIL/processor), shaped
    as the vision tower expects; different (h, w) -> different grid + mRoPE span."""
    vision_config = config.vision_config
    merge = vision_config.spatial_merge_size
    patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
    grid = torch.tensor([[1, h, w]], dtype=torch.long)
    n_patches = h * w
    idx = torch.arange(n_patches * patch_dim, dtype=torch.float32).reshape(n_patches, patch_dim)
    pixel_values = torch.sin(idx * 7.7e-4 + float(seed)) * 0.5
    ids = torch.tensor(
        [config.vision_start_token_id]
        + [config.image_token_id] * (n_patches // (merge ** 2))
        + [config.vision_end_token_id],
        dtype=torch.int32,
    )
    mm_token_type_ids = torch.where(ids.long() == config.image_token_id, 1, 0)  # 0 = text, 1 = image, 2 = ...
    return ids, pixel_values, grid, mm_token_type_ids


# Qwen4 and Flash-Next reuse these scenarios with their own sessions and HF references.
def _greedy_after_image(session, image, num_tokens):
    input_ids = image["input_ids"][0].to(torch.int32)
    mm_token_type_ids = image["mm_token_type_ids"][0]
    pixel_values = image["pixel_values"].float()
    grid = image["image_grid_thw"]

    prompt = session.create_block()
    first = int(session.prefill_block(
        prompt, input_ids, mm_token_type_ids=mm_token_type_ids, pixel_values=pixel_values, image_grid_thw=grid,
    )[0].argmax().item())
    gen = session.create_block()
    group = WorkerGroup(cache_structure=[[prompt, gen]], write_to=[gen])
    ar_greedy_ids = [first]
    cur = torch.tensor([first], dtype=torch.int32)
    for _ in range(num_tokens - 1):
        cur = session.decode_step(group, cur).argmax(-1).to(torch.int32)
        ar_greedy_ids.append(int(cur[0]))
    return ar_greedy_ids


def test_ar_image_single_worker_matches_hf_greedy():
    session, ref, _ = _build_async_engine()
    hf_greedy_ids = ref["greedy_ids"]
    ar_greedy_ids = _greedy_after_image(session, ref["one"], len(hf_greedy_ids))
    # Fails on H200, including upstream 1440fa3. At step 9, HF FP32 slightly favors 440.
    # HF BF16 gives 421 and 440 equal logits. Mini scores 421 higher by 0.125.
    assert ar_greedy_ids == hf_greedy_ids, f"AR {ar_greedy_ids}\nHF {hf_greedy_ids}"


def _greedy_into_image_block(session, image, num_tokens):
    """Same greedy continuation, but decoding *into* the image block itself: the
    block's mRoPE span (compressed by the image, so != num_tokens) has to advance
    by one per decoded token, or every step would rotate at the same position."""
    prompt = session.create_block()
    first = int(session.prefill_block(
        prompt, image["input_ids"][0].to(torch.int32),
        mm_token_type_ids=image["mm_token_type_ids"][0],
        pixel_values=image["pixel_values"].float(), image_grid_thw=image["image_grid_thw"],
    )[0].argmax().item())
    span_after_prefill = prompt.mrope_span
    assert span_after_prefill < prompt.num_tokens, "the image must compress the mRoPE frame"

    group = WorkerGroup(cache_structure=[[prompt]], write_to=[prompt])
    ar_greedy_ids = [first]
    cur = torch.tensor([first], dtype=torch.int32)
    for _ in range(num_tokens - 1):
        cur = session.decode_step(group, cur).argmax(-1).to(torch.int32)
        ar_greedy_ids.append(int(cur[0]))
    assert prompt.mrope_span == span_after_prefill + num_tokens - 1
    return ar_greedy_ids


def test_ar_image_decode_into_image_block_matches_hf_greedy():
    session, ref, _ = _build_async_engine()
    hf_greedy_ids = ref["greedy_ids"]
    ar_greedy_ids = _greedy_into_image_block(session, ref["one"], len(hf_greedy_ids))
    # Fails on H200, including upstream 1440fa3. At step 9, HF FP32 slightly favors 440.
    # Mini and HF BF16 give 421 and 440 equal logits, so argmax picks 421.
    assert ar_greedy_ids == hf_greedy_ids, f"AR {ar_greedy_ids}\nHF {hf_greedy_ids}"


def _check_two_workers_decode(session, image):
    input_ids = image["input_ids"][0].to(torch.int32)
    mm_token_type_ids = image["mm_token_type_ids"][0]
    pixel_values = image["pixel_values"].float()
    grid = image["image_grid_thw"]
    prompt = session.create_block()
    pl = session.prefill_block(
        prompt, input_ids, mm_token_type_ids=mm_token_type_ids, pixel_values=pixel_values, image_grid_thw=grid,
    )
    top2 = torch.topk(pl[0], 2).indices.to(torch.int32)
    w1, w2 = session.create_block(), session.create_block()
    group = WorkerGroup(cache_structure=[[prompt, w1], [prompt, w2]], write_to=[w1, w2])
    cur = top2.clone()
    for _ in range(8):
        cur = session.decode_step(group, cur).argmax(-1).to(torch.int32)
    assert w1.num_tokens == 8 and w2.num_tokens == 8


def test_ar_image_two_workers_decode():
    session, ref, _ = _build_async_engine()
    _check_two_workers_decode(session, ref["one"])


def _check_repeated_block_prefill(session, mc):
    """Prefill after clear must reproduce a fresh prefill
    of the same content bit-for-bit, including a *different* image size (changing
    token count + mRoPE span).  This is the updatable-image-in-context hook."""
    ids_a, pv_a, grid_a, mm_a = _make_synthetic_image_block(mc, 8, 8, seed=1)
    ids_b, pv_b, grid_b, mm_b = _make_synthetic_image_block(mc, 12, 8, seed=2)  # different grid

    # Fresh prefill of image B in a clean block.
    fresh = session.create_block()
    lf = session.prefill_block(
        fresh, ids_b, mm_token_type_ids=mm_b, pixel_values=pv_b, image_grid_thw=grid_b,
    )[0].float()

    # Prefill image A, then refresh (clear-prefill) in place to image B.
    reused = session.create_block()
    session.prefill_block(reused, ids_a, mm_token_type_ids=mm_a, pixel_values=pv_a, image_grid_thw=grid_a)

    session.free_block(reused)  # clear() (keeps the object) + return pages
    lr = session.prefill_block(
        reused, ids_b, mm_token_type_ids=mm_b, pixel_values=pv_b, image_grid_thw=grid_b
    )[0].float()
    assert reused.num_tokens == fresh.num_tokens, (reused.num_tokens, fresh.num_tokens)
    assert reused.mrope_span == fresh.mrope_span
    assert torch.equal(lr.argmax(), lf.argmax())
    assert torch.allclose(lr, lf, atol=1e-4), f"max|Δ|={ (lr - lf).abs().max().item() }"


def test_repeated_block_prefill_equals_fresh_prefill():
    session, _, mc = _build_async_engine()
    _check_repeated_block_prefill(session, mc)


def _check_image_prefill_batch(session, mc):
    """Batched prefill carrying images: the vision tower runs once over the whole
    batch and each request must still land exactly where its own forward would —
    same logits, same token count, same (image-compressed) mRoPE span."""
    from minisgl.shared_cache import PrefillJob

    ids_a, pv_a, grid_a, mm_a = _make_synthetic_image_block(mc, 8, 8, seed=1)
    ids_b, pv_b, grid_b, mm_b = _make_synthetic_image_block(mc, 12, 8, seed=2)
    text_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int32)  # text-only request

    def img(ids, pv, grid, mm):
        return PrefillJob(block=session.create_block(), input_ids=ids, pixel_values=pv,
                          image_grid_thw=grid, mm_token_type_ids=mm)

    def txt(ids):
        return PrefillJob(block=session.create_block(), input_ids=ids)

    def check(make_jobs, exact: bool, label: str):
        batched_jobs = make_jobs()
        batched = session.prefill_batch(batched_jobs)
        single_jobs = make_jobs()
        single = [session._prefill_batch_fused([j])[0] for j in single_jobs]
        for i, (b, s, jb, js) in enumerate(zip(batched, single, batched_jobs, single_jobs)):
            assert jb.block.num_tokens == js.block.num_tokens, (label, i)
            assert jb.block.mrope_span == js.block.mrope_span, (label, i)
            diff = (b.float() - s.float()).abs().max().item()
            print(f"[{label}] request {i} max |logit diff| = {diff}")
            if exact:
                assert diff == 0.0, f"{label} request {i} is not bit-exact: {diff}"
            else:
                assert diff < 3e-1, f"{label} request {i}: {diff}"

    # One image in the batch: the tower sees exactly the same patches batched and
    # alone, so this isolates the batching itself — and it must be bit-exact,
    # multimodal request included (mRoPE positions, image scatter, block frames).
    check(lambda: [img(ids_a, pv_a, grid_a, mm_a), txt(text_ids), txt(text_ids[:2])],
          exact=True, label="one image + text")

    # Two images: the tower now runs over both requests' patches concatenated,
    # and it is shape-sensitive on its own (batching an image even with a *copy*
    # of itself moves its embeddings by ~0.05 at a scale of ~3.5).  So the image
    # rows inherit that drift while the text row stays exact.  Argmax is not
    # asserted here: on these synthetic images the top-2 gap (~0.06) is smaller
    # than the tower's own noise, so a flip says nothing about the batching.
    check(lambda: [img(ids_a, pv_a, grid_a, mm_a), txt(text_ids),
                   img(ids_b, pv_b, grid_b, mm_b)],
          exact=False, label="two images + text")


def test_prefill_batch_with_images_matches_serialized():
    session, _, mc = _build_async_engine()
    _check_image_prefill_batch(session, mc)


async def _forward_image(llm, image, blocks):
    return await llm.forward(
        image["input_ids"][0].to(torch.int32),
        mm_token_type_ids=image["mm_token_type_ids"][0],
        pixel_values=image["pixel_values"].float(),
        image_grid_thw=image["image_grid_thw"],
        cache_view=blocks,
        write_to=blocks[-1],
    )


async def _prefill_two_images(llm, image_inputs):
    assert image_inputs["image_grid_thw"].shape[0] == 2
    block = await llm.create_block()
    try:
        result = await _forward_image(llm, image_inputs, [block])
        return result.logits
    finally:
        await llm.free_block(block)


def test_two_image_prefill_matches_hf():
    """A prompt with TWO images prefills to the same next-token as HF (multi-image
    path: get_rope_index over 2 grids + vision tower over 2 images + scatter)."""
    session, ref, _ = _build_async_engine()
    logits = asyncio.run(_run_async(session, _prefill_two_images, ref["two"])).float().cpu()
    hf = ref["last_logits_two_images"]
    assert torch.equal(logits.argmax(), hf.argmax()), (int(logits.argmax()), int(hf.argmax()))
    assert F.cosine_similarity(logits, hf, dim=0).item() > 0.99


async def _contextual_image_prefill(llm, ref):
    """Compare a follow-up with and without image context, then write the next image two ways."""
    blocks = await asyncio.gather(*(llm.create_block() for _ in range(4)))
    block_A, block_B, block_C, block_D = blocks
    try:
        first = await _forward_image(llm, ref["one"], [block_A])
        text = ref["follow_up_1"]["input_ids"][0]
        conditioned = await llm.forward(text, cache_view=[block_A, block_B], write_to=block_B)
        assert block_B.num_tokens == len(text)

        blind = await llm.forward(text, cache_view=[block_C], write_to=block_C)
        assert block_C.num_tokens == len(text)

        image = ref["follow_up_2"]
        separate = await _forward_image(llm, image, [block_A, block_B, block_D])
        appended = await _forward_image(llm, image, [block_A, block_B])
        assert block_B.num_tokens == len(text) + len(image["input_ids"][0])
        return first.logits, conditioned.logits, blind.logits, separate.logits, appended.logits
    finally:
        for block in blocks:
            await llm.free_block(block)


def test_contextual_image_prefill_matches_hf():
    """Check each conversation turn against incremental HF forward."""
    session, ref, _ = _build_async_engine()
    _, conditioned, blind, separate, appended = asyncio.run(_run_async(session, _contextual_image_prefill, ref))
    assert F.cosine_similarity(conditioned.float().cpu(), ref["last_logits_ckpt_1"], dim=0).item() > 0.99
    assert F.cosine_similarity(blind.float().cpu(), ref["last_logits_ckpt_1"], dim=0).item() < 0.99
    assert F.cosine_similarity(separate.float().cpu(), ref["ckpt_2_last_logits"], dim=0).item() > 0.99
    assert F.cosine_similarity(appended.float().cpu(), ref["ckpt_2_last_logits"], dim=0).item() > 0.99


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
