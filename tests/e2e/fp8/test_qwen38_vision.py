"""Vision E2E on a real Qwen4-MoE or Flash-Next FP8 checkpoint and one H200.

Set QWEN4_MODEL for Qwen4-35B-A3B-FP8 or QWEN38_MODEL for Flash-Next.
QWEN4_MODEL also opts into the official checkpoint tokenizer and processor code.
HF and the standalone SGLang control run sequentially before Mini. QWEN38_VISION_REFERENCE
and QWEN38_VISION_SGLANG optionally point at their saved reference.pt and control directory.
All numerical gates compare each engine to HF on the same token history and pixels.
"""
import asyncio
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from minisgl.distributed import DistributedInfo
from minisgl.engine import Engine, EngineConfig
from minisgl.llm import AsyncLLM
from minisgl.models.qwen3_5_mrope import get_rope_index
from minisgl.scheduler import AsyncCacheEngine
from minisgl.shared_cache import PrefillJob, SharedCacheSession
from .qwen38_forward import checkpoint_path
from .comparison import ERROR_METRICS, aggregate, distances
from tests.core.test_qwen3_5_vision_async import (
    test_ar_image_single_worker_matches_hf_greedy,
    test_ar_image_decode_into_image_block_matches_hf_greedy,
    test_ar_image_two_workers_decode,
    test_repeated_block_prefill_equals_fresh_prefill,
)

pytestmark = pytest.mark.skipif(not checkpoint_path(), reason="requires Flash-Next FP8 and one H200")


@pytest.fixture(scope="module")
def runtime(tmp_path_factory, pytestconfig):
    model = checkpoint_path()
    ref_path = os.getenv("QWEN38_VISION_REFERENCE")
    if not ref_path:
        ref_path = tmp_path_factory.mktemp("qwen38-vision") / "reference.pt"
        subprocess.run([pytestconfig.getoption("--fp8-transformers-python"), "-m",
                        "tests.e2e.fp8.qwen38_vision_reference", model, str(ref_path)], check=True)
    controls = os.getenv("QWEN38_VISION_SGLANG")
    if controls is None:
        controls = tmp_path_factory.mktemp("qwen38-vision-sglang")
        subprocess.run([pytestconfig.getoption("--fp8-sglang-python"), "-m",
                        "tests.e2e.fp8.qwen38_vision_sglang", model, str(ref_path), str(controls)], check=True)
    ref = torch.load(Path(ref_path), map_location="cpu", weights_only=True)
    ref["sglang"] = {key: torch.load(Path(controls) / f"{key}.pt", map_location="cpu", weights_only=True)
                     for key in ("one", "two", "plain", "text", "last")}
    cfg = EngineConfig(model_path=model, tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
                       quantization="fp8", attention_backend="fi", page_size=16,
                       max_running_req=4, max_seq_len_override=4096, num_page_override=512,
                       cuda_graph_max_bs=0, use_pynccl=False)
    engine = Engine(cfg)
    try:
        yield engine, ref, cfg.model_config
    finally:
        engine.shutdown()


@pytest.fixture
def vision_engine(runtime):
    engine, reference, config = runtime
    session = SharedCacheSession(engine)
    llm = AsyncLLM(engine=engine, async_engine=AsyncCacheEngine(engine, session=session))
    return llm, engine, session, reference, config


@pytest.mark.parametrize("case", ["one", "two"])
def test_image_grid_matches_hf(runtime, case):
    _, ref, cfg = runtime
    data = ref[case]
    got = get_rope_index(data["input_ids"][0], data["mm_token_type_ids"][0],
                         cfg.vision_config.spatial_merge_size, data["image_grid_thw"])
    assert torch.equal(got, ref[case+"_positions"])


@torch.inference_mode()
def test_loaded_vision_tower_matches_hf(runtime):
    engine, ref, _ = runtime
    one = ref["one"]
    got = engine.model.model.visual.forward(one["pixel_values"].cuda(), one["image_grid_thw"].cuda())
    expected = ref["tower"]
    err = (got.float().cpu() - expected).norm() / expected.norm()
    assert err < .02, f"BF16 vision tower relative L2 = {err.item():.4g}"


@torch.inference_mode()
def test_vision_encoder_fp32_matches_hf(runtime):
    from minisgl.models.qwen4_exp import FlashNextVision

    engine, ref, config = runtime
    with torch.device("meta"):
        tower = FlashNextVision(config.vision_config)
    tower.load_state_dict({k: v.float() for k, v in engine.model.model.visual.state_dict().items()})
    one = ref["one"]
    got = tower.forward(one["pixel_values"].cuda().float(), one["image_grid_thw"].cuda()).cpu()
    expected = ref["tower_fp32"]
    assert (got - expected).norm() / expected.norm() < 1e-4


@torch.inference_mode()
def test_changing_one_image_leaves_other_requests_unchanged(vision_engine):
    """Hold the batch geometry fixed to detect cross-request reads exactly."""
    from minisgl.shared_cache import PrefillJob
    from tests.core.test_qwen3_5_vision_async import _make_synthetic_image_block

    _, _, session, _, config = vision_engine
    def batch(seed):
        jobs = []
        for height, image_seed in ((8, seed), (12, 3)):
            ids, pixels, grid, types = _make_synthetic_image_block(config, height, 8, image_seed)
            jobs.append(PrefillJob(block=session.create_block(), input_ids=ids, pixel_values=pixels,
                                   image_grid_thw=grid, mm_token_type_ids=types))
        jobs.append(PrefillJob(block=session.create_block(), input_ids=torch.tensor([11, 12, 13, 14])))
        try:
            return [row.clone() for row in session.prefill_batch(jobs)]
        finally:
            for job in jobs:
                session.free_block(job.block)

    before, after = batch(1), batch(2)
    assert not torch.equal(before[0], after[0])
    for idx in (1, 2):
        assert torch.equal(before[idx], after[idx])

def check_fp8(row, ref, case, output):
    target = {"plain": "plain_logits", "one": "first", "two": "last_logits_two_images",
              "text": "last_logits_ckpt_1", "last": "ckpt_2_last_logits"}[case]
    expected = ref[target]
    actual = aggregate([distances(row.float().cpu(), expected)])
    control = aggregate([distances(ref["sglang"][case], expected)])
    report = {"mini": actual, "sglang": control}
    output.write_text(json.dumps(report, indent=2))
    for metric in ERROR_METRICS:
        assert actual[metric] <= 1.5 * control[metric], (output.stem, metric, report)


def multimodal_args(turn):
    return dict(mm_token_type_ids=turn["mm_token_type_ids"][0], image_grid_thw=turn["image_grid_thw"],
                pixel_values=turn["pixel_values"])


def test_two_image_prefill_matches_hf(vision_engine, tmp_path):
    llm, _, _, ref, _ = vision_engine
    async def forward():
        block = await llm.create_block()
        try:
            two = ref["two"]
            return (await llm.forward(two["input_ids"][0], [block], **multimodal_args(two))).logits
        finally:
            await llm.free_block(block)
            await llm.close()
    row = asyncio.run(forward())
    assert row.argmax().item() == ref["last_logits_two_images"].argmax().item()
    check_fp8(row, ref, "two", tmp_path / "two.json")


def test_contextual_image_prefill_matches_hf(vision_engine, tmp_path):
    llm, _, _, ref, _ = vision_engine
    async def dialog():
        a, b, c, d = blocks = [await llm.create_block() for _ in range(4)]
        try:
            one, text, image = [ref[k] for k in ("one", "follow_up_1", "follow_up_2")]
            first = await llm.forward(one["input_ids"][0], [a], **multimodal_args(one))
            check_fp8(first.logits, ref, "one", tmp_path / "first.json")
            conditioned = await llm.forward(text["input_ids"][0], [a, b])
            blind = await llm.forward(text["input_ids"][0], [c])
            target = ref["last_logits_ckpt_1"]
            assert torch.nn.functional.cosine_similarity(blind.logits.float().cpu(), target, dim=0) < .99
            assert b.num_tokens == text["input_ids"].numel()
            check_fp8(conditioned.logits, ref, "text", tmp_path / "text.json")
            for name, view in (("separate", [a, b, d]), ("appended", [a, b])):
                row = await llm.forward(image["input_ids"][0], view, **multimodal_args(image))
                check_fp8(row.logits, ref, "last", tmp_path / f"{name}.json")
            assert b.num_tokens == text["input_ids"].numel() + image["input_ids"].numel()
        finally:
            for block in blocks:
                await llm.free_block(block)
            await llm.close()
    asyncio.run(dialog())


@pytest.mark.parametrize("cases", [("one", "plain"), ("one", "plain", "two")])
def test_fp8_prefill_batch_and_serial(vision_engine, cases, tmp_path):
    _, _, session, ref, _ = vision_engine
    def job(case):
        if case == "plain":
            return PrefillJob(block=session.create_block(), input_ids=ref["plain_ids"])
        turn = ref[case]
        return PrefillJob(block=session.create_block(), input_ids=turn["input_ids"][0], **multimodal_args(turn))
    batched, single = [job(c) for c in cases], [job(c) for c in cases]
    try:
        rows = session.prefill_batch(batched)
        for case, row, a, b in zip(cases, rows, batched, single, strict=True):
            serial = session.prefill_batch([b])[0]
            assert a.block.num_tokens == b.block.num_tokens and a.block.mrope_span == b.block.mrope_span
            check_fp8(serial, ref, case, tmp_path / f"serial-{case}.json")
            check_fp8(row, ref, case, tmp_path / f"batch-{case}.json")
    finally:
        for j in batched + single:
            session.free_block(j.block)
