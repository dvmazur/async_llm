"""Global QSA ranking, boundary group construction and GPU slot compaction."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from minisgl.models.qwen4_exp_cache import TokenView
from minisgl.models.qwen4_exp_qsa import (
    Segment, Write, geometry, score_groups, segment_table, segmented_attention, selected_positions, store_groups,
)


def test_fa3_merge_uses_softmax_mass_and_ignores_empty_segments():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires the Hopper FA3 backend")
    # Dangerous! Near-equal segment scores can hide an incorrect LSE log base.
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


def build_blocks(raw, parts, slots, indexer, rotary):
    groups = torch.full_like(raw, torch.nan)
    segments = []
    start = 0
    for length in parts:
        stop = start + length
        edges = {}
        write = Write(slice(start, stop), 0, edges)
        store_groups(indexer, rotary, raw, slots, [write], groups, 0)
        segments.append(Segment(slots[start:stop], edges))
        start = stop
    return groups, segments


def last_query(segments):
    slots = torch.cat([s.slots for s in segments])
    return TokenView(slice(0, 1), slots, slots.new_tensor([len(slots)-1]), slots[:-1], tuple(segments))


def selected_logical(indexer, rotary, iq, view, pool):
    layout = geometry(view, indexer.compress_ratio)
    pos = selected_positions(indexer, rotary, iq, view, layout, pool, 0)
    table, counts = segment_table(pos, layout, view.slots)
    # Independently partition the logical winners and map through each segment.
    start = 0
    for j, seg in enumerate(view.segments):
        hit = pos[(pos >= start) & (pos < start + len(seg.slots))] - start
        assert counts[j].item() == len(hit)
        assert torch.equal(table[j, :len(hit)].long(), seg.slots[hit])
        start += len(seg.slots)
    return pos[0, pos[0] < len(view.slots)]


@pytest.mark.parametrize("length", [2051, 2052, 8192, 32768])
def test_controlled_global_winners(length):
    generator = torch.Generator().manual_seed(33)
    r, k = 4, 512
    perm = torch.randperm(length // r, generator=generator)
    winners = perm[:min(k, len(perm))]
    score = torch.ones(length // r + 1)
    score[winners] = 10
    raw = score.repeat_interleave(r)[:length, None].expand(-1, 4).contiguous()
    indexer = SimpleNamespace(compress_ratio=r, token_budget=k * r, index_head_dim=4, k_layernorm=lambda t: t)
    rotary = IdentityRotary()
    q = torch.ones(1, 4, 4)
    physical = torch.randperm(length, generator=generator)
    # A crossing group spans *three* tiny blocks, with a guaranteed winning score.
    first = int(winners.min()) * r + 1
    groups, segs = build_blocks(raw, [first, 1, 1, length-first-2], physical, indexer, rotary)
    view = last_query(segs)
    scores = score_groups(indexer, rotary, q, view, geometry(view, r), groups, 0)
    torch.testing.assert_close(scores[0], score[:length//r] * 8)
    actual = selected_logical(indexer, rotary, q, view, groups)
    expected = torch.cat(((winners[:, None]*r + torch.arange(r)).flatten(),
                          torch.arange(length//r*r, length))).sort().values
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("parts", [(4,), (1, 3)])
def test_group_score_preserves_rotated_query_precision(parts):
    # The same quartet can live in one block or cross a block boundary.
    class Rotary:
        def __call__(self, x, positions):
            phase = (positions[0].float() / 10)[..., None].expand(-1, -1, x.shape[-1])
            return phase.cos().to(x.dtype), phase.sin().to(x.dtype)

    indexer = SimpleNamespace(compress_ratio=4, index_head_dim=4, k_layernorm=lambda x: x)
    key = torch.tensor([1, 0, 0, 0], dtype=torch.bfloat16)
    rotary = Rotary()
    pool, segments = build_blocks(key.expand(4, -1), parts, torch.arange(4), indexer, rotary)
    view = last_query(segments)
    scores = score_groups(indexer, rotary, key.view(1, 1, 4), view, geometry(view, 4), pool, 0)
    # The group key has angle zero. The last query has angle 3/10.
    expected = torch.tensor(0.3, dtype=torch.float64).cos().float() / 2
    torch.testing.assert_close(scores[0, 0], expected, atol=1e-6, rtol=0)


def test_topk_boundary_ties():
    length = 8195
    indexer = SimpleNamespace(compress_ratio=4, token_budget=2048, index_head_dim=4, k_layernorm=lambda t: t)
    rotary = IdentityRotary()
    raw = torch.ones(length, 4)
    raw[:400*4] = 2
    raw[600*4:] = .5
    pool, spans = build_blocks(raw, [37, length-37], torch.arange(length), indexer, rotary)
    actual = selected_logical(indexer, rotary, torch.ones(1,4,4), last_query(spans), pool)
    groups = actual[:-3].view(512, 4)[:, 0] // 4
    assert torch.equal(groups[:400], torch.arange(400))
    assert groups.max() < 600 and groups.unique().numel() == 512
    assert torch.equal(actual[-3:], torch.arange(length-3, length))


@pytest.mark.parametrize("image_prefix", [False, True])
def test_merge_and_append_rebuild_crossing_index_windows(image_prefix):
    from minisgl.kvcache.qsa_pool import QSAPool

    ratio, dim = 4, 8
    idx = SimpleNamespace(compress_ratio=ratio, index_head_dim=dim, k_layernorm=lambda x: x)
    rotary = IdentityRotary()
    raw = torch.arange(13*dim, dtype=torch.float32).reshape(13, dim)
    physical = torch.randperm(13, generator=torch.Generator().manual_seed(3))
    groups, (a, b) = build_blocks(raw, [5, 8], physical, idx, rotary)
    # Simulate the copy into a fresh block's pages before merging its index state.
    target_pool = torch.empty(1, 15, dim)
    target_pool[0, :13] = groups[physical]
    left_coords = (torch.tensor([[0,0,0], [1,1,1], [1,1,2], [1,2,1], [1,2,2]]) if image_prefix
                   else torch.arange(5)[:, None].expand(-1, 3))
    left_span = int(left_coords.max()) + 1
    right_coords = torch.arange(8)[:, None].expand(-1, 3)
    coords = torch.cat((left_coords, right_coords))
    pool = SimpleNamespace(index_keys=target_pool, rope_positions=coords, indexers=[idx], rotary=rotary,
                           block_edges={0: a.edges, 1: b.edges})
    dest = SimpleNamespace(block_id=2, num_tokens=13, token_slots_tensor=lambda: torch.arange(13))
    left = SimpleNamespace(block_id=0, mrope_span_override=left_span if image_prefix else None)
    right = SimpleNamespace(block_id=1, num_tokens=8)
    QSAPool.merge_blocks(pool, dest, left, right)
    assert torch.equal(coords, torch.cat((left_coords, right_coords + left_span)))
    expected = raw.unfold(0, ratio, 1).mean(-1)
    torch.testing.assert_close(target_pool[0, ratio-1:13], expected)
    extra = -torch.ones(2, dim)
    store_groups(idx, rotary, extra, torch.arange(13, 15),
                 [Write(slice(0, 2), 13, pool.block_edges[dest.block_id])], target_pool[0], 0)
    torch.testing.assert_close(target_pool[0, ratio-1:15], torch.cat((raw, extra)).unfold(0,ratio,1).mean(-1))


def test_qsa_self_append_and_release_share_no_edge_state():
    from minisgl.kvcache import PageAllocator
    from minisgl.kvcache.mha_pool import KVCacheLayout, PageTensor
    from minisgl.kvcache.qsa_pool import QSAPool
    from minisgl.shared_cache.session import SharedCacheSession

    device, dtype = torch.device("cpu"), torch.float32
    session = SharedCacheSession.__new__(SharedCacheSession)
    session.device, session.page_size, session.sc_gdn = device, 4, None
    session.page_allocator = PageAllocator(8, 4, device)
    session.sc_attn = SimpleNamespace(_rope=lambda keys, shift: keys)
    kv = PageTensor((2, 1), (1, 4), dtype)
    pool = KVCacheLayout(QSAPool, 4, {"kv": kv, **QSAPool.slot_layout(1, 4, [], 0, dtype)}).allocate(8, device)
    session.kv_cache = pool
    indexer = SimpleNamespace(compress_ratio=4, k_layernorm=lambda x: x)
    pool.indexers, pool.rotary = [indexer], IdentityRotary()
    block = session.create_block()
    raw = torch.arange(20, dtype=dtype).reshape(5, 4)
    positions = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]])
    block.grow_pages(session.page_allocator.alloc_pages(2), len(raw))
    block.mrope_span_override = 3
    slots = block.token_slots_tensor().long()
    pool.rope_positions[slots] = positions.int()
    edges = pool.block_edges.setdefault(block.block_id, {})
    store_groups(indexer, pool.rotary, raw, slots, [Write(slice(0, 5), 0, edges)], pool.index_keys[0], 0)

    other = session.merge_blocks(block, block)
    session.append_block(block, block)
    for joined in (other, block):
        slots = joined.token_slots_tensor().long()
        torch.testing.assert_close(pool.rope_positions[slots], torch.cat([positions, positions+3]).int())
        expected = raw.repeat(2, 1).unfold(0, 4, 1).mean(-1)
        torch.testing.assert_close(pool.index_keys[0, slots[3:]], expected)
    session.free_block(block)
    assert block.block_id not in pool.block_edges
    torch.testing.assert_close(pool.block_edges[other.block_id][0][1], raw[-3:])
    session.free_block(other)
    assert not pool.block_edges and session.page_allocator.num_free_pages == 8


@pytest.mark.parametrize("requested_size", [0, 4])
def test_qsa_graph_limit_is_owned_by_launch_config(requested_size, monkeypatch):
    import minisgl.distributed.info as dist
    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    from minisgl.engine.engine import _adjust_config
    from minisgl.models.config import ModelConfig
    from tests.core.test_qwen4_exp_shared_forward import config as hf_config

    # Dangerous! A family-specific graph override would silently ignore the launch setting.
    config = SimpleNamespace(model_config=ModelConfig.from_hf(hf_config()),
                             attention_backend="fi", moe_backend="fused", cuda_graph_max_bs=requested_size)
    _adjust_config(config)
    assert config.cuda_graph_max_bs == requested_size
