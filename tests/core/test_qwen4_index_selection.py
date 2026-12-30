"""Global QSA ranking, boundary group construction and GPU slot compaction."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.models.qwen4_graph import QSAGraphBuffers, QSAGraphShape
from minisgl.models.qwen4_indexer import Qwen4QSAIndexer, rotate_segments
from minisgl.models.qwen4_qsa import attend, prepare_fa3_inputs, segmented_attention
from minisgl.models.qwen4_views import (
    QSAMetadata,
    QSASegment,
    QSAView,
    QSAWrites,
    Qwen4CacheMetadata,
    build_serving_views,
)


def test_cuda_attention_merge_uses_softmax_mass_and_ignores_empty_segments():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires BF16 CUDA attention")
    # Near-equal segment scores can hide an incorrect LSE log base.
    # Constant values per segment give an exact, independent softmax reference.
    q = torch.zeros(3, 4, 128, dtype=torch.bfloat16, device="cuda")
    q[:, ::2, 0] = 2
    q[:, 1::2, 0] = -2
    k = q.new_zeros((6, 1, 128))
    v = torch.full_like(k, -1)
    k[[1, 4], :, 0] = 1
    v[[1, 4]] = 2
    # Slot 5 only occurs in padding and the empty segment.
    k[5, :, 0] = 16
    v[5] = 32
    table = torch.tensor([[0, 3, 2], [4, 1, 5], [5, 5, 5]], dtype=torch.int32, device="cuda")
    counts = torch.tensor([3, 2, 0], dtype=torch.int32, device="cuda")
    actual = segmented_attention(
        q,
        k,
        v,
        table,
        counts,
        segments=3,
        scale=1.0,
        cache_batch_idx=torch.arange(3, device=q.device, dtype=torch.int32),
        cache_leftpad=torch.zeros_like(counts),
        fa2_plans={},
    )
    mass = 2 * torch.exp(q[1, :, :1].double())
    expected = ((-3 + 2 * mass) / (3 + mass)).to(q.dtype)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)


def test_fa2_graph_reuses_plan_with_moving_segments(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires BF16 CUDA attention")
    monkeypatch.setattr("sgl_kernel.flash_attn.is_fa3_supported", lambda device: False)
    plans = {}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.zeros(3, 4, 128, dtype=torch.bfloat16, device="cuda")
        k = q.new_zeros(16, 1, 128)
        v = (
            torch.arange(16, device=q.device, dtype=q.dtype)[:, None, None]
            .expand_as(k)
            .contiguous()
        )
        table = torch.arange(16, device=q.device, dtype=torch.int32).view(2, 8)
        owner = table.new_zeros(3)
        edges = table.new_tensor([0, 1, 1, 1])

        def run():
            return segmented_attention(
                q,
                k,
                v,
                table,
                edges[1:],
                3,
                1.0,
                cache_batch_idx=owner,
                cache_leftpad=edges[:-1],
                fa2_plans=plans,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        # Uniform scores give the mean of the visible values regardless of partition.
        for reader, bounds in [(1, [0, 2, 2, 8]), (0, [0, 0, 4, 4]), (1, [0, 1, 3, 5])]:
            owner.fill_(reader)
            edges.copy_(table.new_tensor(bounds))
            graph.replay()
            expected = 8 * reader + (bounds[-1] - 1) / 2
            torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)


class IdentityRotary:
    def __call__(self, x, positions):
        shape = (1, positions.shape[-1], x.shape[-1])
        return x.new_ones(shape), x.new_zeros(shape)


def index_config(dim=4, *, budget=2048):
    return SimpleNamespace(
        hidden_size=dim,
        indexer_head_dim=dim,
        indexer_kv_heads=1,
        indexer_n_heads=1,
        indexer_compress_ratio=4,
        indexer_budget=budget,
        rms_norm_eps=1e-6,
    )


def identity_indexer(dim=4):
    indexer = Qwen4QSAIndexer(index_config(dim), 0)
    indexer.k_layernorm = torch.nn.Identity()
    return indexer


def make_pool(raw, indexer, rotary):
    n, dim = raw.shape
    buffers = {
        "kv": raw.new_empty((2, 1, n, 1, 1, 1)),
        "raw_index_keys": raw.new_empty((1, n, 1, dim)),
        "index_window_keys": raw.new_full((1, n, 1, dim), torch.nan),
        "token_ids": raw.new_empty((n, 1), dtype=torch.int32),
        "rope_positions": raw.new_zeros((n, 1, 3), dtype=torch.int32),
    }
    return QSAPool(buffers, rotary=rotary, indexers=(indexer,))


def store_block(pool, slots, raw):
    """Write the last len(raw) tokens of a text block, including newly completed windows."""
    start = len(slots) - len(raw)
    ratio = pool.indexers[0].compress_ratio
    positions = torch.arange(start, len(slots), device=slots.device, dtype=torch.int32)
    pool.rope_positions[slots[start:]] = positions[:, None]
    tail = slots[max(0, start - ratio + 1) :]
    windows = tail.unfold(0, ratio, 1) if len(tail) >= ratio else slots.new_empty((0, ratio))
    pool.store_index_keys(0, slots[start:], windows, raw)


def build_blocks(raw, parts, slots, indexer, rotary):
    pool = make_pool(raw, indexer, rotary)
    blocks = slots.split(parts)
    for block, keys in zip(blocks, raw.split(parts), strict=True):
        store_block(pool, block, keys)
    return pool, blocks


def last_query(blocks):
    slots = torch.cat(blocks)
    pos = slots.new_full((1, 3), len(slots) - 1)
    segments = []
    start = 0
    for block in blocks:
        segments.append(QSASegment(start, start + len(block), pos - start))
        start += len(block)
    return QSAView(slots, segments)


def query_cache(views):
    # These tests query the tail of each history after store_block has published all keys.
    slots = torch.cat([v.slots[-v.num_queries :] for v in views])
    positions = torch.cat([v.segments[-1].query_positions for v in views])
    writes = QSAWrites(slots, positions, slots.new_empty(0, index_config().indexer_compress_ratio))
    return Qwen4CacheMetadata(views, writes, slots[:, None])


def query_metadata(view, config=None):
    return QSAMetadata.pack(query_cache([view]), config or index_config())


def selected_logical(indexer, iq, view, pool):
    inputs = query_metadata(view)
    pos = indexer.select_positions(iq, inputs, pool)
    table, owners, bounds = prepare_fa3_inputs(pos, inputs)
    if pos is None:
        pos = torch.arange(len(view.slots))[None]
    for j, seg in enumerate(view.segments):
        hit = pos[(pos >= seg.start) & (pos < seg.stop)]
        start, stop = bounds[0, j : j + 2].tolist()
        assert torch.equal(table[owners[0], start:stop].long(), view.slots[hit])
    return pos[0, pos[0] < len(view.slots)]


@pytest.mark.parametrize("lengths", [(6,), (2, 1, 3)])
def test_fa3_inputs_exclude_padding_and_preserve_empty_segments(lengths):
    slots = torch.tensor([7, 4, 8, 2, 9, 1])
    view = last_query(slots.split(lengths))
    for seg in view.segments:
        seg.query_positions = seg.query_positions - torch.tensor([[1], [0]])
    positions = torch.tensor([[0, 1, 5, 5], [1, 3, 4, 5]])
    table, owners, bounds = prepare_fa3_inputs(positions, query_metadata(view))
    for row, selected in enumerate(positions):
        for i, length in enumerate(lengths):
            left = sum(lengths[:i])
            start, stop = bounds[row, i : i + 2].tolist()
            hits = selected[(selected >= left) & (selected < min(left + length, 5 + row))]
            assert stop - start == len(hits)
            assert table[owners[row], start:stop].tolist() == slots[hits].tolist()


def test_mixed_serving_views_use_request_rows_and_cached_slots():
    table = torch.tensor([[10, 3, 7, 8, 12], [0, 9, 1, 4, 5]])
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(table_idx=1, cached_len=2, device_len=5, extend_len=3),
            SimpleNamespace(table_idx=0, cached_len=4, device_len=5, extend_len=1),
        ]
    )
    positions = torch.tensor([2, 3, 4, 4])[:, None].expand(-1, 3)
    writes = torch.tensor([1, 4, 5, 12])
    cache = build_serving_views(batch, table, writes, positions, ratio=4, history_len=3)
    destinations = cache.writes
    data = QSAMetadata.pack(cache, index_config())
    assert not len(data.jobs)
    assert data.rows == slice(0, 4)
    for view in cache.views:
        single = query_metadata(view)
        assert single.slots.data_ptr() == view.slots.data_ptr()
    assert identity_indexer().select_positions(torch.ones(4, 1, 4), data, None) is None
    pages, owners, bounds = prepare_fa3_inputs(None, data)
    assert owners.tolist() == [0, 0, 0, 1]
    assert bounds[:, 1].tolist() == [3, 4, 5, 5]
    assert torch.equal(pages.long(), table.flip(0))
    assert cache.ple_windows.tolist() == [[-1, 0, 9, 1], [0, 9, 1, 4], [9, 1, 4, 5], [3, 7, 8, 12]]
    assert destinations.slots is writes and destinations.positions is positions
    assert destinations.index_windows.tolist() == [[0, 9, 1, 4], [9, 1, 4, 5], [3, 7, 8, 12]]


def test_short_writes_publish_raw_keys_before_the_first_complete_window():
    slots = torch.tensor([6, 1, 4, 0, 5])
    raw = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    pool = make_pool(torch.empty(7, 4), identity_indexer(), IdentityRotary())
    for start, stop in ((0, 2), (2, 3), (3, 4), (4, 5)):
        req = SimpleNamespace(
            table_idx=0, cached_len=start, device_len=stop, extend_len=stop - start
        )
        positions = torch.arange(start, stop)[:, None].expand(-1, 3)
        cache = build_serving_views(
            SimpleNamespace(reqs=[req]),
            slots[None],
            slots[start:stop],
            positions,
            ratio=4,
            history_len=0,
        )
        writes = cache.writes
        windows = writes.index_windows
        assert windows.shape == (int(stop >= 4), 4)
        assert windows.dtype == torch.long and windows.device == slots.device
        pool.store_index_keys(0, writes.slots, windows, raw[start:stop])
        torch.testing.assert_close(pool.raw_index_keys[0, slots[:stop]], raw[:stop])
        if stop < 4:
            assert pool.index_window_keys.isnan().all()
        else:
            expected = raw[:stop].unfold(0, 4, 1).mean(-1)
            torch.testing.assert_close(pool.index_window_keys[0, slots[3:stop]], expected)


@pytest.mark.parametrize("lengths", [(5, 1, 1, 4), (5, 2, 4), (4, 1, 1, 1, 4)])
def test_crossing_is_unique_and_uses_first_patch_coordinates(lengths):
    from unittest.mock import patch

    indexer = identity_indexer()
    slots = torch.tensor([8, 9, 7, 4, 5, 3, 10, 1, 6, 2, 0])
    raw = torch.arange(44, dtype=torch.float32).view(11, 4)
    pool, blocks = build_blocks(raw, lengths, slots, indexer, IdentityRotary())
    pool.rope_positions[5] = torch.tensor([1, 2, 1])
    inputs = query_metadata(last_query(blocks), index_config(budget=0))
    with patch.object(indexer, "group_keys", wraps=indexer.group_keys) as group_keys:
        indexer.score_groups(torch.ones(1, 1, 4), inputs, pool)
    group_keys.assert_called_once()
    keys, positions, _ = group_keys.call_args.args
    live = inputs.crossing_rows < len(slots) // indexer.compress_ratio
    assert inputs.crossing_rows[live].tolist() == [1]
    torch.testing.assert_close(keys[live], raw[4:8][None])
    assert positions[live].tolist() == [[1, 2, 1]]


def test_aligned_blocks_preserve_cached_keys():
    indexer = identity_indexer()
    raw = torch.arange(8, dtype=torch.float32)[:, None].expand(-1, 4)
    pool, blocks = build_blocks(raw, [4, 4], torch.arange(8), indexer, IdentityRotary())
    inputs = query_metadata(last_query(blocks), index_config(budget=0))
    assert inputs.crossing_rows.tolist() == [2]  # Scratch follows the two cached groups.
    scores = indexer.score_groups(torch.ones(1, 1, 4), inputs, pool)
    torch.testing.assert_close(scores, torch.tensor([[3.0, 11.0]]))


@pytest.mark.parametrize("length", [2051, 2052, 8192, 32768])
def test_controlled_global_winners(length):
    generator = torch.Generator().manual_seed(33)
    r, k = 4, 512
    perm = torch.randperm(length // r, generator=generator)
    winners = perm[: min(k, len(perm))]
    score = torch.ones(length // r + 1)
    score[winners] = 10
    raw = score.repeat_interleave(r)[:length, None].expand(-1, 4).contiguous()
    indexer = identity_indexer()
    rotary = IdentityRotary()
    q = torch.ones(1, 4, 4)
    physical = torch.randperm(length, generator=generator)
    # One winning group spans four blocks, including two single-token blocks.
    first = int(winners.min()) * r + 1
    pool, blocks = build_blocks(raw, [first, 1, 1, length - first - 2], physical, indexer, rotary)
    view = last_query(blocks)
    scores = indexer.score_groups(q, query_metadata(view, index_config(budget=0)), pool)
    torch.testing.assert_close(scores[0], score[: length // r] * 8)
    actual = selected_logical(indexer, q, view, pool)
    expected = (
        torch.cat(
            (
                (winners[:, None] * r + torch.arange(r)).flatten(),
                torch.arange(length // r * r, length),
            )
        )
        .sort()
        .values
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("parts", [(4,), (1, 3)])
def test_group_score_preserves_rotated_query_precision(parts):
    # The same quartet can live in one block or cross a block boundary.
    class Rotary:
        def __call__(self, x, positions):
            phase = (positions[0].float() / 10)[..., None].expand(-1, -1, x.shape[-1])
            return phase.cos().to(x.dtype), phase.sin().to(x.dtype)

    indexer = identity_indexer()
    key = torch.tensor([1, 0, 0, 0], dtype=torch.bfloat16)
    rotary = Rotary()
    pool, segments = build_blocks(key.expand(4, -1), parts, torch.arange(4), indexer, rotary)
    view = last_query(segments)
    scores = indexer.score_groups(
        key.view(1, 1, 4), query_metadata(view, index_config(budget=0)), pool
    )
    # The group key has angle zero. The last query has angle 3/10.
    expected = torch.tensor(0.3, dtype=torch.float64).cos().float() / 2
    torch.testing.assert_close(scores[0, 0], expected, atol=1e-6, rtol=0)


def test_topk_boundary_ties():
    length = 8195
    indexer = identity_indexer()
    rotary = IdentityRotary()
    raw = torch.ones(length, 4)
    raw[: 400 * 4] = 2
    raw[600 * 4 :] = 0.5
    pool, spans = build_blocks(raw, [37, length - 37], torch.arange(length), indexer, rotary)
    actual = selected_logical(indexer, torch.ones(1, 4, 4), last_query(spans), pool)
    groups = actual[:-3].view(512, 4)[:, 0] // 4
    assert torch.equal(groups[:400], torch.arange(400))
    assert groups.max() < 600 and groups.unique().numel() == 512
    assert torch.equal(actual[-3:], torch.arange(length - 3, length))


@pytest.mark.parametrize("image_prefix", [False, True])
def test_merge_and_append_rebuild_crossing_index_windows(image_prefix):
    ratio, dim = 4, 8
    idx = identity_indexer(dim)
    rotary = IdentityRotary()
    raw = torch.arange(13 * dim, dtype=torch.float32).reshape(13, dim)
    physical = torch.randperm(13, generator=torch.Generator().manual_seed(3))
    source, _ = build_blocks(raw, [5, 8], physical, idx, rotary)
    # Simulate the copy into a fresh block's pages before merging its index state.
    pool = make_pool(torch.empty(15, dim), idx, rotary)
    pool.raw_index_keys[0, :13] = source.raw_index_keys[0, physical]
    pool.index_window_keys[0, :13] = source.index_window_keys[0, physical]
    target_pool = pool.index_window_keys
    left_coords = (
        torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]])
        if image_prefix
        else torch.arange(5)[:, None].expand(-1, 3)
    )
    left_span = int(left_coords.max()) + 1
    right_coords = torch.arange(8)[:, None].expand(-1, 3)
    coords = torch.cat((left_coords, right_coords))
    pool.rope_positions[:13] = coords
    dest = SimpleNamespace(block_id=2, num_tokens=13, token_slots_tensor=lambda: torch.arange(13))
    left = SimpleNamespace(block_id=0, mrope_span_override=left_span if image_prefix else None)
    right = SimpleNamespace(block_id=1, num_tokens=8)
    pool.on_blocks_merged(dest, left, right)
    assert torch.equal(pool.rope_positions[:13], torch.cat((left_coords, right_coords + left_span)))
    expected = raw.unfold(0, ratio, 1).mean(-1)
    torch.testing.assert_close(target_pool[0, ratio - 1 : 13], expected)
    extra = -torch.ones(2, dim)
    pool.rope_positions[13:] = torch.arange(left_span + 8, left_span + 10)[:, None]
    pool.store_index_keys(0, torch.arange(13, 15), torch.arange(10, 15).unfold(0, ratio, 1), extra)
    torch.testing.assert_close(
        target_pool[0, ratio - 1 : 15], torch.cat((raw, extra)).unfold(0, ratio, 1).mean(-1)
    )


def test_qsa_self_append_and_release_preserve_independent_slots():
    from minisgl.kvcache import PageAllocator
    from minisgl.kvcache.mha_pool import KVCacheLayout, PageTensor
    from minisgl.shared_cache.session import SharedCacheSession

    device, dtype = torch.device("cpu"), torch.float32
    session = SharedCacheSession.__new__(SharedCacheSession)
    session.device, session.page_size, session.sc_gdn = device, 4, None
    session.page_allocator = PageAllocator(8, 4, device)
    session.sc_attn = SimpleNamespace(_rope=lambda keys, shift: keys)
    kv = PageTensor((2, 1), (1, 4), dtype)
    pool_factory = partial(QSAPool, rotary=IdentityRotary(), indexers=(identity_indexer(),))
    layout = KVCacheLayout(pool_factory, 4, {"kv": kv, **QSAPool.slot_layout(1, 4, [], 0, dtype)})
    session.kv_cache = pool = layout.allocate(8, device)
    block = session.create_block()
    raw = torch.arange(20, dtype=dtype).reshape(5, 4)
    positions = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]])
    block.grow_pages(session.page_allocator.alloc_pages(2), len(raw))
    block.mrope_span_override = 3
    slots = block.token_slots_tensor().long()
    pool.rope_positions[slots] = positions.int()
    pool.store_index_keys(0, slots, slots.unfold(0, 4, 1), raw)

    other = session.merge_blocks(block, block)
    session.append_block(block, block)
    for joined in (other, block):
        slots = joined.token_slots_tensor().long()
        torch.testing.assert_close(
            pool.rope_positions[slots], torch.cat([positions, positions + 3]).int()
        )
        expected = raw.repeat(2, 1).unfold(0, 4, 1).mean(-1)
        torch.testing.assert_close(pool.index_window_keys[0, slots[3:]], expected)
    session.free_block(block)
    pool.raw_index_keys[0, slots] = 0
    torch.testing.assert_close(
        pool.raw_index_keys[0, other.token_slots_tensor().long()], raw.repeat(2, 1)
    )
    session.free_block(other)
    assert session.page_allocator.num_free_pages == 8


@pytest.mark.parametrize("requested_size", [0, 4])
def test_qsa_graph_limit_is_owned_by_launch_config(requested_size, monkeypatch):
    import minisgl.distributed.info as dist

    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    from minisgl.engine.engine import _adjust_config

    from tests.core.test_qwen4_model import tiny_config

    # A family-specific graph override would silently ignore the launch setting.
    config = SimpleNamespace(
        model_config=tiny_config(),
        attention_backend="fi",
        moe_backend="fused",
        cuda_graph_max_bs=requested_size,
    )
    _adjust_config(config)
    assert config.cuda_graph_max_bs == requested_size


def graph_case(parts, device, ties=False):
    idx = identity_indexer(128)
    lengths = [n for row in parts for n in row]
    gen = torch.Generator(device=device).manual_seed(74)
    raw = torch.randn(sum(lengths), 128, device=device, dtype=torch.bfloat16, generator=gen)
    q = torch.randn(len(parts), 4, 128, device=device, dtype=torch.bfloat16, generator=gen)
    if ties:
        q.fill_(1)
        raw.fill_(1)
    pool, blocks = build_blocks(
        raw, lengths, torch.randperm(len(raw), device=device, generator=gen), idx, IdentityRotary()
    )
    views = []
    offset = 0
    for row in parts:
        views.append(last_query(blocks[offset : offset + len(row)]))
        offset += len(row)
    cache = query_cache(views)
    capacity = 1 << (max(map(sum, parts)) - 1).bit_length()
    shape = QSAGraphShape.decode(len(views), capacity, depth=max(map(len, parts)))
    assert shape.rows == shape.readers == len(views)
    layout = QSAGraphBuffers(cache.writes.slots, index_config(), shape, history_len=0)
    layout.stage(cache)
    return layout, pool, idx, q, cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA top-k tie order and FP32 GEMM")
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize(
    "parts",
    [
        [[2049, 1, 1, 1], [1, 1, 1, 6], [2051], [2052]],
        [[3111, 1, 33], [3113, 7, 9], [32719, 32, 28], [11, 1, 1, 1, 8193]],
        [[1, 32769], [4095, 3], [8, 7, 4, 5115], [123, 516, 1419]],
    ],
)
def test_scores_and_selected_slots(parts, ties):
    layout, pool, idx, q, cache = graph_case(parts, "cuda", ties)
    packed = layout.qsa
    assert packed.slots.dtype == torch.int32
    groups = len(packed.slots) * (packed.slots.size(1) // idx.compress_ratio)
    rows = packed.crossing_rows
    scratch = rows[rows >= groups]
    assert scratch.tolist() == list(range(groups, groups + len(scratch)))
    assert rows.unique().numel() == len(rows)
    scores = idx.score_groups(q, packed, pool)
    selected = idx.select_positions(q, packed, pool)
    eager_batch = QSAMetadata.pack(cache, index_config())
    assert torch.equal(idx.select_positions(q, eager_batch, pool), selected)
    pages, owners, bounds = prepare_fa3_inputs(selected, packed)
    for i, view in enumerate(cache.views):
        iq = q[i : i + 1]
        inputs = query_metadata(view, index_config(budget=0))
        ref = idx.score_groups(iq, inputs, pool)
        # Padding can change FP32 accumulation order. Selected positions and slots must still match.
        torch.testing.assert_close(scores[i, : ref.size(1)], ref[0], atol=1e-6, rtol=0)
        eager = query_metadata(view)
        pos = idx.select_positions(iq, eager, pool)
        expected = torch.arange(len(view.slots), device=q.device) if pos is None else pos[0]
        assert torch.equal(selected[i, : len(expected)], expected)
        for j, length in enumerate(parts[i]):
            left = sum(parts[i][:j])
            start, stop = bounds[i, j : j + 2].tolist()
            hits = expected[(expected >= left) & (expected < left + length)]
            assert torch.equal(pages[owners[i], start:stop].long(), view.slots[hits])


def test_sparse_prefill_causality_and_fresh_layer_keys():
    """Each prefix picks the largest 512 complete groups, then its visible tail."""
    n, rows = 2059, 15
    idx = identity_indexer()
    raw = torch.arange(n, dtype=torch.float32)[:, None].expand(-1, 4)
    slots = torch.randperm(n, generator=torch.Generator().manual_seed(7))
    pool, blocks = build_blocks(raw, [5, 1, 1, n - 7], slots, idx, IdentityRotary())
    view = last_query(blocks)
    for segment in view.segments:
        segment.query_positions = segment.query_positions - torch.arange(rows - 1, -1, -1)[:, None]
    query = torch.ones(rows, 1, 4)
    inputs = query_metadata(view)
    positions = idx.select_positions(query, inputs, pool)
    for row, end in zip(positions, range(n - rows + 1, n + 1), strict=True):
        first = max(0, end // 4 - 512) * 4
        assert torch.equal(row[row < end], torch.arange(first, end))
        assert torch.all(row[row >= end] == end)
    # Reuse the same inputs. Layer-specific keys must not be cached in it.
    pool.index_window_keys[0, slots[3]] = 1e7
    changed = idx.select_positions(query, inputs, pool)
    assert 0 in changed[-1] and 0 not in positions[-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GEMM accumulation order")
def test_multisegment_prefill_uses_contiguous_queries():
    # Two aligned segments on either side of the small/large GEMM switch.
    sizes = (3112, 3116)
    gen = torch.Generator(device="cuda").manual_seed(101)
    raw = torch.randn(sum(sizes), 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    q = torch.randn(7, 4, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    slots = torch.arange(len(raw), device="cuda")
    idx = identity_indexer(128)
    pool, blocks = build_blocks(raw, sizes, slots, idx, IdentityRotary())
    view = last_query(blocks)
    for segment in view.segments:
        segment.query_positions = segment.query_positions.expand(len(q), -1)
    ref = []
    for block in blocks:
        keys = pool.index_window_keys[0, block[3::4]]
        ref.append((q.float() @ keys.float().T).relu_().sum(1) / 128**0.5)
    inputs = query_metadata(view)
    assert torch.equal(idx.score_groups(q, inputs, pool), torch.cat(ref, dim=1))


def test_eager_tiles_keep_jobs_in_packed_query_order():
    # Reader B starts in tile 0 and ends in tile 1. C only has queries in tile 1.
    idx = identity_indexer()
    idx.token_budget = 8
    cfg = index_config(budget=8)
    raw = torch.arange(304, dtype=torch.float32)[:, None].expand(-1, 4)
    pool, blocks = build_blocks(raw, [16, 264, 24], torch.arange(len(raw)), idx, IdentityRotary())
    views, queries, expected = [], [], []
    for block, count in zip(blocks, (4, 255, 2), strict=True):
        view = last_query([block])
        seg = view.segments[0]
        seg.query_positions = seg.query_positions - torch.arange(count - 1, -1, -1)[:, None]
        q = torch.ones(count, 1, 4)
        one = query_metadata(view, cfg)
        expected.append(idx.select_positions(q, one, pool))
        queries.append(q)
        views.append(view)
    batch = QSAMetadata.pack(query_cache(views), cfg)
    tiles = list(batch.tiles())
    assert [t.rows for t in tiles] == [slice(0, 256), slice(256, 261)]
    assert all(t.slots is batch.slots and t.jobs is batch.jobs for t in tiles)
    q = torch.cat(queries)
    actual = torch.cat([idx.select_positions(q[t.rows], t, pool) for t in tiles])
    assert torch.equal(actual, torch.cat(expected))


@pytest.mark.parametrize("capacity", [2051, 32768])
def test_prefill_stores_one_history_per_reader(capacity):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires BF16 CUDA attention")

    # The second reader starts inside a query tile. Its first window crosses three joins.
    parts = [[104, 7], [1, 1, 1, capacity - 5], [30, 70]]
    sizes = [3, 257, 5]
    torch.manual_seed(38)
    lengths = [n for chain in parts for n in chain]
    slots = torch.randperm(sum(lengths), device="cuda")
    raw = torch.randn(len(slots), 128, device="cuda", dtype=torch.bfloat16)
    idx = identity_indexer(128)
    pool, blocks = build_blocks(raw, lengths, slots, idx, IdentityRotary())
    views, spans, first, offset = [], [], 0, 0
    for chain, n in zip(parts, sizes, strict=True):
        view = last_query(blocks[offset : offset + len(chain)])
        spans.append(slice(first, first + n))
        for seg in view.segments:
            seg.query_positions = (
                seg.query_positions - torch.arange(n - 1, -1, -1, device="cuda")[:, None]
            )
        views.append(view)
        first += n
        offset += len(chain)
    cache = query_cache(views)
    rows = 272
    shape = QSAGraphShape.prefill(rows, capacity, depth=4, max_graph_bs=3)
    layout = QSAGraphBuffers(slots[:rows], index_config(), shape, history_len=0)
    layout.stage(cache)
    data = layout.qsa
    assert data.slots.shape == (4, capacity)  # Three readers and a single padding reader.
    assert data.slots.dtype == torch.int32
    tiles = list(data.tiles())
    assert [t.rows for t in tiles] == [slice(0, 256), slice(256, rows)]
    assert (
        data.query_to_worker.tolist()
        == [i for i, size in enumerate(sizes) for _ in range(size)] + [3] * 7
    )
    q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    # Independent reference including repeated ends for padding and a reader spanning two tiles.
    expected_edges = []
    for chain, n in zip(parts, sizes, strict=True):
        stops = [sum(chain[:j]) for j in range(5)]
        for visible in range(sum(chain) - n + 1, sum(chain) + 1):
            expected_edges.append([min(stop, visible) for stop in stops])
    expected_edges.extend([[0, 1, 1, 1, 1]] * 7)
    assert data.query_edges.tolist() == expected_edges
    eager_batch = QSAMetadata.pack(cache, index_config())
    assert eager_batch.slots.shape == (len(views), max(map(sum, parts)))
    assert torch.equal(eager_batch.query_edges, data.query_edges[:first])
    assert torch.equal(eager_batch.query_to_worker, data.query_to_worker[:first])
    selected = [idx.select_positions(q[t.rows], t, pool) for t in tiles]
    if capacity > 2051:
        scores = torch.cat([idx.score_groups(q[t.rows], t, pool) for t in tiles])
        positions = torch.cat(selected)
    else:
        assert all(pos is None for pos in selected)
    for view, span in zip(views, spans, strict=True):
        eager = query_metadata(view)
        depth = len(view.segments)
        assert torch.equal(eager.query_edges, data.query_edges[span, : depth + 1])
        assert torch.equal(eager.query_positions, data.query_positions[span, :depth])
        iq = q[span]
        if len(eager.jobs):
            ref = idx.score_groups(iq, eager, pool)
            torch.testing.assert_close(scores[span, : ref.size(1)], ref, atol=1e-6, rtol=0)
        if capacity > 2051:
            ref = idx.select_positions(iq, eager, pool)
            if ref is None:
                logical = torch.arange(len(view.slots), device=q.device)
                visible = torch.arange(
                    len(view.slots) - len(iq) + 1, len(view.slots) + 1, device=q.device
                )
                ref = torch.minimum(logical, visible[:, None])
            assert torch.equal(positions[span, : ref.size(1)], ref)

    # Compare the FA3 left-pad/reader mapping with the old expanded table on identical shapes.
    query = torch.randn(rows, 16, 256, device="cuda", dtype=torch.bfloat16)
    kv = [torch.randn(len(slots), 2, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    actual, expected = [], []
    for tile, pos in zip(tiles, selected, strict=True):
        span = tile.rows
        actual.append(attend(query[span], tile, pos, pool.rotary, *kv, 1 / 16))
        readers = data.query_to_worker[span]
        slots, edges = data.slots[readers], data.query_edges[span]
        if pos is None:
            cols = torch.arange(slots.size(1), device=q.device)
            pos = torch.minimum(cols, edges[:, -1:])
        bounds = torch.searchsorted(pos, edges)
        width = pos.size(1)
        take = bounds[:, :-1, None] + torch.arange(width, device=q.device)
        logical = pos.gather(1, take.flatten(1).clamp_max(width - 1))
        table = slots.gather(1, logical.clamp_max(slots.size(1) - 1)).reshape(-1, width)
        rotated = rotate_segments(query[span], pool.rotary, data.query_positions[span])
        counts = bounds.diff(dim=1).flatten().int()
        expected.append(
            segmented_attention(
                rotated.flatten(0, 1),
                *kv,
                table,
                counts,
                rotated.size(1),
                1 / 16,
                cache_batch_idx=torch.arange(len(counts), device=q.device, dtype=torch.int32),
                cache_leftpad=torch.zeros_like(counts),
                fa2_plans={},
            )
        )
    assert torch.equal(torch.cat(actual), torch.cat(expected))
