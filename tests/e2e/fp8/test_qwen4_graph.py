"""Run in a fresh process with QWEN4_MODEL, optionally under torchrun for TP.
Set MINISGL_TEST_QWEN4_FA2=1 to exercise FlashInfer on FA3-capable GPUs.
"""

import os
from unittest.mock import patch

import pytest
import torch
from minisgl.shared_cache import PrefillJob, SharedCacheSession, WorkerGroup

from tests.core.e2e_model import encode, engine_kwargs
from tests.core.test_qwen3_5_vision_async import _make_synthetic_image_block

MODEL = os.getenv("QWEN4_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="requires QWEN4_MODEL and CUDA")


@pytest.fixture(scope="module")
def session():
    from minisgl.distributed import DistributedInfo
    from minisgl.engine import Engine, EngineConfig

    tp_info = DistributedInfo(int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1")))
    kwargs = engine_kwargs(
        MODEL,
        tp_info=tp_info,
        dtype=torch.bfloat16,
        max_running_req=32,
        max_seq_len_override=33792,
        num_page_override=131072,
        shared_gdn_bf16_state=True,
        max_prefill_rows=4096,
        use_pynccl=False,
    )
    kwargs.update(
        cuda_graph_bs=[1, 2, 4, 8, 16, 24],
        cuda_graph_max_bs=24,
        shared_cuda_graph_max_depth=8,
        shared_cuda_graph_prefill_rows=[12, 32, 128, 256],
    )
    if tp_info.size > 1:
        kwargs["distributed_addr"] = "env://"
    engine = Engine(EngineConfig(model_path=MODEL, **kwargs))
    try:
        with pytest.MonkeyPatch.context() as mp:
            if os.getenv("MINISGL_TEST_QWEN4_FA2") == "1":
                mp.setattr("sgl_kernel.flash_attn.is_fa3_supported", lambda device: False)
            s = SharedCacheSession(engine)
            assert s.graph_runner is not None
            yield s
    finally:
        engine.shutdown()


def test_profiles_are_captured_before_first_request(session):
    runner = session.graph_runner
    widths = [2051, 4096, 8192, 16384, 32768, 65536]
    for graphs, sizes in ((runner.decode_graphs, runner.graph_bs_list),
                          (runner.prefill_graphs, runner.prefill_graph_rows)):
        assert len(graphs) == len(sizes) * len(widths)
        assert {(s.rows, s.capacity) for s in graphs} == {(n, w) for n in sizes for w in widths}
    assert len({g.pool() for g in [*runner.decode_graphs.values(), *runner.prefill_graphs.values()]}) == 1


def prefill_graph(runner, rows, capacity):
    (graph,) = [g for shape, g in runner.prefill_graphs.items()
                if shape.rows == rows and shape.capacity == capacity]
    return graph


def snapshot(s):
    """Gather exactly the destinations overwritten before finish_decode publishes them."""
    ctx = s.engine.ctx
    p = ctx.kv_cache
    w = ctx.batch.out_loc.long()
    parts = [p.k_cache(i).flatten(0, 1)[w] for i in range(len(p.raw_index_keys))]
    parts.extend(p.v_cache(i).flatten(0, 1)[w] for i in range(len(p.raw_index_keys)))
    parts.extend(
        (p.raw_index_keys[:, w], p.index_window_keys[:, w], p.token_ids[w], p.rope_positions[w])
    )
    parts.extend(x[w] for x in p.ple_conv.values())
    buffers = s.sc_gdn.prefill_buffers if ctx.batch.is_prefill else s.sc_gdn.decode_buffers
    for tensors in buffers._current[1:4]:
        parts.extend(t.clone() for t in tensors)
    return parts


def compare(s, group, tokens):
    runner = s.graph_runner
    replay = runner.replay
    before = runner.replay_count

    def checked(batch):
        ref = s.engine.model.forward().clone()
        expected = snapshot(s)
        actual = replay(batch)
        assert torch.equal(actual, ref[:batch.size]), (actual - ref[:batch.size]).abs().max()
        assert torch.equal(runner.buffer.logits[:batch.padded_size], ref)
        for i, (x, y) in enumerate(zip(snapshot(s), expected, strict=True)):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), i
        return actual

    with patch.object(runner, "replay", checked):
        result = s.decode_step(group, tokens)
    assert runner.replay_count == before + 1
    assert len(result) == group.num_workers
    return result


@pytest.fixture
def block(session):
    blocks = []
    text = encode(
        "A circle has a radius of five. Find its diameter and explain the formula. ", MODEL
    )

    def create(n, prior=()):
        b = session.create_block()
        blocks.append(b)
        if n:
            session.prefill_block(b, text.repeat(1 + n // len(text))[:n], context=list(prior))
        return b

    yield create
    for b in reversed(blocks):
        session.free_block(b)


@torch.inference_mode()
def test_graph_reuses_new_block_pointers(session, block):
    cases = [
        ["AB", "ABC", "ABD", "ABE", "FG", "FGH"],
        ["FGH", "ABE", "ABC", "FG", "ABD", "AB"],
        ["AC", "ACB", "ACD", "ACG", "JF", "JFH"],
        ["A", "AB", "ABC", "ABD", "E", "FGEH"],
        ["AB", "ABCD", "ABCDEF", "ABCDG", "ABCDH", "JLK"],
        ["AB", "CD", "EF", "GH", "IJ", "KL"],
        ["ABC", "ACB", "EFD", "EDF", "JH", "IHG"],
        ["B", "C", "D", "E", "F", "G"],
    ]
    blocks = {c: block(24 + i % 5) for i, c in enumerate("ABCDEFGHIJKL")}
    tokens = encode("\n", MODEL)[:1].repeat(6)
    for paths in cases:
        group = WorkerGroup(cache_structure=[[blocks[c] for c in path] for path in paths])
        for _ in range(3):
            logits = compare(session, group, tokens)
            tokens = logits.argmax(-1).int().cpu()

    # The writer can also be in the middle or absent from the reader's view.
    for path in ("AB", "BC", ""):
        group = WorkerGroup(cache_structure=[[blocks[c] for c in path]], write_to=[blocks["A"]])
        compare(session, group, tokens[:1])


@pytest.mark.parametrize(
    "workers,length",
    [(1, 96), (10, 96), (20, 2046), (2, 2400), (2, 32719), (4, 3133)],
)
@torch.inference_mode()
def test_decode_graph_matches_eager(session, block, workers, length):
    chains = []
    for i in range((workers + 1) // 2):
        prompt = block(length - i % 4)
        thinker = block(0)
        chains.append([prompt, thinker])
        if workers > 1:
            writer = block(0)
            chains.append([prompt, thinker, writer])
    group = WorkerGroup(cache_structure=chains)
    tokens = encode("\n", MODEL)[:1].repeat(workers)
    first = compare(session, group, tokens)
    saved = first.clone()
    for _ in range(6):
        result = compare(session, group, tokens)
        tokens = result.argmax(-1).int().cpu()
    assert torch.equal(first, saved)


@torch.inference_mode()
def test_mixed_lengths_and_moving_boundaries(session, block):
    a, b, c, d, e, f = [block(n) for n in (32718, 22, 18, 2045, 18, 25)]
    group = WorkerGroup(cache_structure=[[a, b], [a, b, c], [d, e], [f]])
    tokens = encode("\n", MODEL)[:1].repeat(4)
    for _ in range(12):
        logits = compare(session, group, tokens)
        tokens = logits.argmax(-1).int().cpu()


@torch.inference_mode()
def test_fa3_shared_table_handles_unequal_segment_lengths(session, block):
    a = block(39)
    b = block(116, [a])
    c = block(101, [a, b])
    group = WorkerGroup(cache_structure=[[a, b, c], [a, b]])
    tokens = encode("\n", MODEL)[:1].repeat(2)
    for _ in range(5):
        tokens = compare(session, group, tokens).argmax(-1).int().cpu()


@torch.inference_mode()
def test_decode_reuses_gdn_buffers_across_depths(session, block):
    runner = session.graph_runner
    chain = [block(24), block(0)]
    group = WorkerGroup(cache_structure=[chain])
    tokens = encode("\n", MODEL)[:1]
    compare(session, group, tokens)
    io = session.graph_io
    buffers = io.gdn[1]
    assert buffers.depth == io.depth
    deep = chain + [block(0) for _ in range(io.depth - len(chain))]
    compare(session, WorkerGroup(cache_structure=[deep]), tokens)
    assert io.gdn[1] is buffers
    before = runner.replay_count
    with patch.multiple(session, graph_runner=None, graph_io=None):
        session.decode_step(group, tokens)
    assert runner.replay_count == before
    compare(session, group, tokens)


@torch.inference_mode()
def test_decode_selects_width_including_sibling_writes(session, block):
    prefix, a, b = block(2048), block(0), block(0)
    group = WorkerGroup(cache_structure=[[prefix, a, b], [a]])
    tokens = encode("\n", MODEL)[:1].repeat(2)
    io = session.graph_io
    replay = io.prepare_for_replay
    widths = []

    def checked(batch):
        shape = batch.attn_metadata.graph_buffers
        widths.append(shape.capacity)
        assert replay(batch) is shape
        return shape

    with patch.object(io, "prepare_for_replay", checked):
        compare(session, group, tokens)
        compare(session, group, tokens)
    # The first reader sees 2050, then 2052 tokens. Counting only its own write gives 2051.
    assert widths == [2051, 4096]


@torch.inference_mode()
def test_decode_rejects_overflow_before_allocating_pages(session, block):
    runner = session.graph_runner
    depth = session.graph_io.depth
    blocks = [block(0) for _ in range(max(runner.max_graph_bs, depth) + 1)]
    # Repeated occurrences of the same block count toward the logical context.
    prefix = block((session.engine.max_seq_len + depth - 1) // depth)
    pages = session.page_allocator.num_free_pages
    before = runner.replay_count

    def reject(chains, reason):
        group = WorkerGroup(cache_structure=chains)
        with pytest.raises(ValueError, match=reason):
            session.decode_step(group, torch.ones(len(chains), dtype=torch.int32))
        assert session.page_allocator.num_free_pages == pages
        assert runner.replay_count == before
        assert all(b.num_tokens == 0 for b in blocks)

    reject([[b] for b in blocks[:runner.max_graph_bs + 1]], "batch exceeds")
    reject([blocks[:depth + 1]], "depth capacity")
    reject([[prefix] * depth], "context capacity")
    # Two writes take the first reader one token beyond the limit.
    with patch.object(session.engine, "max_seq_len", prefix.num_tokens + 1):
        reject([[prefix, *blocks[:2]], [blocks[0]]], "context capacity")


@pytest.mark.parametrize(
    "workers,profile,length", [(6, 8, 8), (10, 16, 8), (20, 24, 8), (6, 8, 2400)]
)
@torch.inference_mode()
def test_decode_reuses_padded_profile(session, block, workers, profile, length):
    runner, io = session.graph_runner, session.graph_io
    blocks = [block(length) for _ in range(profile)]
    tokens = encode("\n", MODEL)[:1].repeat(profile)
    assert set(io.gdn) == set(runner.graph_bs_list)
    assert workers not in io.gdn
    # Compare against an unpadded decode of the same histories.
    reference = WorkerGroup(cache_structure=[[block(length)] for _ in range(workers)])
    with patch.multiple(session, graph_runner=None, graph_io=None):
        expected = session.decode_step(reference, tokens[:workers])
    for step, size in enumerate((workers, profile, workers)):
        group = WorkerGroup(cache_structure=[[b] for b in blocks[:size]])
        before = io.gdn[profile].prepare_count
        logits = compare(session, group, tokens[:size])
        assert io.gdn[profile].prepare_count == before + 1
        if step == 0:
            assert torch.equal(logits, expected)
            assert any(s.rows == s.readers == profile for s in runner.decode_graphs)
            captured = len(runner.decode_graphs)
        assert len(runner.decode_graphs) == captured
    assert [b.num_tokens - length for b in blocks] == [3] * workers + [1] * (profile - workers)


@torch.inference_mode()
def test_prefill_graph_reuses_ragged_rows(session, block):
    runner = session.graph_runner
    prompt = encode("A circle has a radius of five. Find its diameter.", MODEL)
    prior = [block(19), block(27)]
    targets = [block(0) for _ in range(4)]
    replay = runner.replay

    def checked(batch):
        actual = replay(batch).clone()
        state = snapshot(session)
        expected = session.engine.model.forward()
        assert torch.equal(actual, expected)
        for a, b in zip(state, snapshot(session), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        return actual

    # Keep total rows fixed while changing boundaries, slots and LM head indices.
    before = runner.prefill_replay_count
    with patch.object(runner, "replay", checked):
        for i, lengths in enumerate(((5, 7), (8, 4))):
            jobs = [
                PrefillJob(targets[2 * i + j], prompt[:n], [prior[j]])
                for j, n in enumerate(lengths)
            ]
            session.prefill_batch(jobs)
            if i == 0:
                captured = len(runner.prefill_graphs)
        assert len(runner.prefill_graphs) == captured
        assert runner.prefill_replay_count == before + 2


@torch.inference_mode()
def test_sparse_prefill_reuses_graph_across_readers(session, block):
    runner = session.graph_runner
    prefix, a, b = block(32700), block(3), block(1)
    prompt = encode("A circle has a radius of five. Find its diameter.", MODEL).repeat(2)
    captured = None
    # Change boundaries, share a prefix and mix sparse and dense readers in one graph.
    for lengths, contexts in [
        ((12,), ([prefix],)),
        ((4, 8), ([prefix, a, b], [prefix])),
        ((6, 3, 3), ([a], [prefix, b], [prefix, a])),
    ]:
        def jobs():
            return [PrefillJob(block(0), prompt[i:i + n], ctx)
                    for i, (n, ctx) in enumerate(zip(lengths, contexts, strict=True))]

        with patch.multiple(session, graph_runner=None, graph_io=None):
            expected = torch.cat(session.prefill_batch(jobs()))
        before = runner.prefill_replay_count
        actual = torch.cat(session.prefill_batch(jobs()))
        assert runner.prefill_replay_count == before + 1
        graph = prefill_graph(runner, 12, 32768)
        if captured is None:
            captured = graph
        assert graph is captured
        assert torch.equal(actual, expected), (actual - expected).abs().max()


@torch.inference_mode()
def test_long_prompt_replays_every_wave(session, block):
    runner = session.graph_runner
    before = runner.prefill_replay_count
    prompt = block(32768)
    assert prompt.num_tokens == 32768
    assert runner.prefill_replay_count == before + 128
    assert prefill_graph(runner, 256, 32768) is not None


@torch.inference_mode()
def test_graph_ple_short_history_and_eos(session, block):
    # A fresh worker, a sibling write, EOS and a padded worker share a graph.
    a, b, c = block(0), block(0), block(1)
    group = WorkerGroup(cache_structure=[[a], [a, b], [c]])
    model = session.engine.model.model
    table = model.layers.op_list[1].ple.ple_embedding.ngram_embedding
    assert table.weight.is_cpu and table.weight.is_pinned()
    tokens = encode("A circle has a radius of five.", MODEL)[:3].clone()
    for i in range(model.ple_history_len + 2):
        step = tokens.clone()
        if i in (0, 3):
            step[0] = model.config.eos_token_id
        compare(session, group, step)


@torch.inference_mode()
def test_prefill_reuses_padded_profile(session, block):
    runner = session.graph_runner
    prompt = encode("A circle has a radius of five. Find its diameter.", MODEL).repeat(4)
    prefix = block(21)
    # Different row counts, workers and segment depths must share one capture.
    graph = None
    for workers, length in ((10, 6), (10, 4), (3, 11), (1, 33), (10, 6)):
        jobs = [
            PrefillJob(block(0), prompt[i:i + length], [prefix] if i % 2 else [])
            for i in range(workers)
        ]
        # Match the FP8 GEMM shapes in eager with an independent, discarded request.
        reference = [PrefillJob(block(0), j.input_ids, j.context) for j in jobs]
        padding = torch.zeros(128 - workers * length, dtype=torch.int32)
        reference.append(PrefillJob(block(0), padding))
        before = runner.prefill_replay_count
        with patch.object(session.graph_io, "select_prefill", wraps=session.graph_io.select_prefill) as select:
            with patch.multiple(session, graph_runner=None, graph_io=None):
                expected = session.prefill_batch(reference)[:-1]
            select.assert_not_called()
            actual = session.prefill_batch(jobs)
        select.assert_called_once()
        assert runner.prefill_replay_count == before + 1
        assert session.sc_gdn.prefill_buffers is session.graph_io.prefill_gdn[128]
        current = prefill_graph(runner, 128, 2051)
        if graph is None:
            graph = current
        assert current is graph
        assert torch.equal(torch.cat(actual), torch.cat(expected))


@pytest.mark.parametrize("prefix_len", [0, 2048])
@torch.inference_mode()
def test_image_prefill_reuses_graph_with_text(session, block, prefix_len):
    runner = session.graph_runner
    prefix = [block(prefix_len)] if prefix_len else []
    visual = session.engine.model.model.visual
    text = torch.arange(13, dtype=torch.int32)
    graph = prefill_graph(runner, 32, 4096 if prefix else 2051)
    for seed in (1, 2):
        ids, pixels, grid, types = _make_synthetic_image_block(session._model_config, 8, 8, seed)

        def jobs():
            return [PrefillJob(block(0), ids, prefix, pixels, grid, types), PrefillJob(block(0), text)]

        # Match the 32-row FP8 projections in eager with one discarded text row.
        with patch.multiple(session, graph_runner=None, graph_io=None):
            reference = jobs()
            expected = session.prefill_batch(reference + [PrefillJob(block(0), text[:1])])[:2]
        before = runner.prefill_replay_count
        actual = jobs()
        with patch.object(visual, "forward", wraps=visual.forward) as tower:
            logits = session.prefill_batch(actual)
        tower.assert_called_once()
        assert runner.prefill_replay_count == before + 1
        assert prefill_graph(runner, 32, 4096 if prefix else 2051) is graph
        assert torch.equal(torch.cat(logits), torch.cat(expected))
        assert actual[0].block.mrope_span == reference[0].block.mrope_span


@torch.inference_mode()
def test_image_split_across_prefill_graphs(session, block):
    # The first wave ends inside the image. Both waves reuse the same tower output.
    ids, pixels, grid, types = _make_synthetic_image_block(session._model_config, 32, 32, 3)
    ids = torch.cat((ids, torch.arange(30, dtype=ids.dtype)))
    types = torch.nn.functional.pad(types, (0, 30))
    args = dict(pixel_values=pixels, image_grid_thw=grid, mm_token_type_ids=types)
    ref, target = block(0), block(0)
    with patch.multiple(session, graph_runner=None, graph_io=None):
        expected = session.prefill_block(ref, ids, **args)
    visual = session.engine.model.model.visual
    before = session.graph_runner.prefill_replay_count
    with patch.object(visual, "forward", wraps=visual.forward) as tower:
        actual = session.prefill_block(target, ids, **args)
    tower.assert_called_once()
    assert session.graph_runner.prefill_replay_count == before + 2
    assert torch.equal(actual, expected)
    assert target.mrope_span == ref.mrope_span
    group = WorkerGroup(cache_structure=[[ref], [target]])
    logits = compare(session, group, torch.tensor([42, 42], dtype=torch.int32))
    assert torch.equal(logits[0], logits[1])
