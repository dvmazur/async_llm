"""Global QSA ranking, boundary group construction and GPU slot compaction."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.models.qwen4_indexer import Qwen4QSAIndexer
from minisgl.models.qwen4_qsa import prepare_fa3_inputs, segmented_attention
from minisgl.models.qwen4_views import QSASegment, QSAView, build_serving_views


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
    actual = segmented_attention(q, k, v, table, counts, segments=3, scale=1.0)
    mass = 2 * torch.exp(q[1, :, :1].double())
    expected = ((-3 + 2 * mass) / (3 + mass)).to(q.dtype)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)


class IdentityRotary:
    def __call__(self, x, positions):
        shape = (1, positions.shape[-1], x.shape[-1])
        return x.new_ones(shape), x.new_zeros(shape)


def identity_indexer(dim=4):
    config = SimpleNamespace(
        hidden_size=dim,
        indexer_head_dim=dim,
        indexer_kv_heads=1,
        indexer_n_heads=1,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        rms_norm_eps=1e-6,
    )
    indexer = Qwen4QSAIndexer(config, 0)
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
    return QSAView(slice(0, 1), slots, segments)


def selected_logical(indexer, iq, view, pool):
    pos = indexer.select_positions(iq, view, pool)
    table, counts = prepare_fa3_inputs(pos, view)
    for j, seg in enumerate(view.segments):
        hit = pos[(pos >= seg.start) & (pos < seg.stop)]
        assert counts[j].item() == len(hit)
        assert torch.equal(table[j, : len(hit)].long(), view.slots[hit])
    return pos[0, pos[0] < len(view.slots)]


@pytest.mark.parametrize("lengths", [(6,), (2, 1, 3)])
def test_fa3_inputs_exclude_padding_and_preserve_empty_segments(lengths):
    slots = torch.tensor([7, 4, 8, 2, 9, 1])
    view = last_query(slots.split(lengths))
    positions = torch.tensor([[0, 1, 6, 6], [1, 3, 4, 5]])
    table, counts = prepare_fa3_inputs(positions, view)
    for row, selected in enumerate(positions):
        for i, segment in enumerate(view.segments):
            idx = row * len(lengths) + i
            hits = selected[(selected >= segment.start) & (selected < segment.stop)]
            assert counts[idx] == len(hits)
            assert table[idx, : len(hits)].tolist() == slots[hits].tolist()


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
    qsa, ple = build_serving_views(batch, table, writes, positions, ratio=4, history_len=3)
    a, b = qsa.views
    assert a.rows == slice(0, 3) and b.rows == slice(3, 4)
    indexer = identity_indexer()
    selected = indexer.select_positions(torch.ones(3, 1, 4), a, None)
    assert selected.tolist() == [[0, 1, 2, 5, 5], [0, 1, 2, 3, 5], [0, 1, 2, 3, 4]]
    assert indexer.select_positions(torch.ones(1, 1, 4), b, None).tolist() == [[0, 1, 2, 3, 4]]
    assert ple[0].history_slots.tolist() == [0, 9]
    assert ple[1].history_slots.tolist() == [3, 7, 8]
    assert [p.rows for p in ple] == [a.rows, b.rows]
    assert qsa.write_slots is writes and qsa.write_positions is positions
    assert qsa.index_write_windows.tolist() == [[0, 9, 1, 4], [9, 1, 4, 5], [3, 7, 8, 12]]


def test_short_writes_publish_raw_keys_before_the_first_complete_window():
    slots = torch.tensor([6, 1, 4, 0, 5])
    raw = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    pool = make_pool(torch.empty(7, 4), identity_indexer(), IdentityRotary())
    for start, stop in ((0, 2), (2, 3), (3, 4), (4, 5)):
        req = SimpleNamespace(
            table_idx=0, cached_len=start, device_len=stop, extend_len=stop - start
        )
        positions = torch.arange(start, stop)[:, None].expand(-1, 3)
        qsa, _ = build_serving_views(
            SimpleNamespace(reqs=[req]),
            slots[None],
            slots[start:stop],
            positions,
            ratio=4,
            history_len=0,
        )
        windows = qsa.index_write_windows
        assert windows.shape == (int(stop >= 4), 4)
        assert windows.dtype == torch.long and windows.device == slots.device
        pool.store_index_keys(0, qsa.write_slots, windows, raw[start:stop])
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
    with patch.object(indexer, "group_keys", wraps=indexer.group_keys) as group_keys:
        indexer.score_groups(torch.ones(1, 1, 4), last_query(blocks), pool)
    group_keys.assert_called_once()
    keys, positions, _ = group_keys.call_args.args
    torch.testing.assert_close(keys, raw[4:8][None])
    assert positions.tolist() == [[1, 2, 1]]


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
    scores = indexer.score_groups(q, view, pool)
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
    scores = indexer.score_groups(key.view(1, 1, 4), view, pool)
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
