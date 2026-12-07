"""Short contexts exercise actual sparse selection by lowering the indexer's budget."""
from types import SimpleNamespace

import pytest
import torch
hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from minisgl.models.qwen4_exp_cache import SharedPLE, SharedQSA, ViewNGram, attention_key_positions, build_views
from minisgl.shared_cache.shared_block import CacheBlock


def hf_indexer_mask(indexer, rows):
    if hasattr(indexer, "block_topk"):  # HF 5.19 uses an additive causal mask.
        return rows.new_full((len(rows), len(rows)), -torch.inf).triu(1)[None, None]
    # HF 5.26 takes cumulative visible lengths, including the empty prefix.
    return torch.arange(len(rows) + 1, device=rows.device)[None]


def final_hf_selection(indexer, rows, phases, mask):
    selected = indexer(rows[None], phases, mask, None)
    if selected.is_floating_point():
        return (selected[0, 0, -1] == 0).nonzero().flatten()
    indices = selected[0, -1]
    return indices[indices >= 0].unique()


def config():
    return Qwen4ExpTextConfig(
        hidden_size=32, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
        indexer_head_dim=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=4,
        indexer_compress_ratio=2, num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=4, hc_lowrank=8, ngram_vocab_size_base=31, heads_per_ngram=2,
        ple_layer_ids=[1], ple_embed_dim=16, ple_conv_kernel_size=3, ngram_size=3,
        vocab_size=64, eos_token_id=1, make_ngram_vocab_size_divisible_by=4,
        rope_parameters={"rope_type":"default", "rope_theta":10000.,
                         "partial_rotary_factor":0.5, "mrope_section":[1, 1, 0]},
    )


def plan(chains, writers, sizes, locations, prefill):
    batch = SimpleNamespace(reqs=[SimpleNamespace(extend_len=n) for n in sizes],
                            is_prefill=prefill, out_loc=torch.tensor(locations))
    return build_views(batch, SimpleNamespace(cache_structure=chains, write_to=writers), None)


class Pool:
    def __init__(self):
        self.k, self.v = (torch.zeros(16, 2, 2, 16) for _ in range(2))

    def k_cache(self, layer):
        return self.k

    def v_cache(self, layer):
        return self.v


@torch.inference_mode()
def test_paged_qsa_reorders_blocks_and_selects_across_page_boundaries():
    torch.manual_seed(704)
    c = config()
    c._attn_implementation = "eager"
    reference, actual = hf.Qwen4ExpTextAttention(c, 1), SharedQSA(c, 1)
    actual.load_state_dict(reference.state_dict())
    rotary, pool = hf.Qwen4ExpTextRotaryEmbedding(c), Pool()
    raw = torch.zeros(32, c.indexer_head_dim)
    x = torch.randn(12, c.hidden_size)
    a, b = CacheBlock(torch.device("cpu"), 2), CacheBlock(torch.device("cpu"), 2)
    # Noncontiguous slots, odd block length, reversed order, simultaneous writes.
    starts = [[10, 2], [18, 8, 22]]
    for owner, rows, pages in [(a, x[:3], starts[0]), (b, x[3:8], starts[1])]:
        slots = torch.tensor([p+j for p in pages for j in range(2)][:len(rows)])
        v = plan([[owner]], [owner], [len(rows)], slots.tolist(), True)
        actual.forward_paged(rows, rotary, pool, 0, raw, slots, v)
        owner.grow_pages(torch.tensor(pages), len(rows))
    slots = torch.tensor([3, 23])
    views = plan([[b, a], [a, b]], [a, b], [1, 1], slots.tolist(), False)
    y = actual.forward_paged(x[8:10], rotary, pool, 0, raw, slots, views)
    for i, seq in enumerate([torch.cat((x[3:8], x[9:10], x[:3], x[8:9])),
                             torch.cat((x[:3], x[8:9], x[3:8], x[9:10]))]):
        mask = hf_indexer_mask(reference.indexer, seq)
        pos = rotary(seq, torch.arange(len(seq))[None, None])
        assert len(final_hf_selection(reference.indexer, seq, pos, mask)) == 4
        expected, _ = reference(seq[None], pos, mask)
        torch.testing.assert_close(y[i], expected[0, -1], atol=2e-6, rtol=2e-6)


@torch.inference_mode()
def test_ple_preserves_eos_ngrams_and_dilated_conv_across_blocks():
    torch.manual_seed(201)
    c = config()
    ref, actual = hf.Qwen4ExpTextPLELayer(c, 0, 0), SharedPLE(c, 0, 0)
    actual.ple_embedding = ViewNGram(c, c.ple_embed_dim, 0)
    actual.load_state_dict(ref.state_dict())
    ids = torch.tensor([[8, 12, 1, 41, 17, 1, 7, 11, 6]])
    x = torch.randn(1, ids.numel(), c.hc_count * c.hidden_size)
    expected = ref(x, ids, None)
    token_pool = torch.empty(32, dtype=torch.long)
    conv = torch.empty(32, x.shape[-1])
    prefix, tail = (CacheBlock(torch.device("cpu"), 2) for _ in range(2))
    ys = []
    for chain, writer, sl, pages in [([prefix], prefix, slice(0, 4), [6, 20]),
                                     ([prefix, tail], tail, slice(4, 9), [0, 12, 8])]:
        n = sl.stop - sl.start
        slots = torch.tensor([p+j for p in pages for j in range(2)][:n])
        views = plan([chain], [writer], [n], slots.tolist(), True)
        token_pool[slots] = ids[0, sl]
        ys.append(actual(x[:, sl], ids[:, sl], (views, token_pool, conv, slots)))
        writer.grow_pages(torch.tensor(pages), n)
    torch.testing.assert_close(torch.cat(ys, 1), expected, rtol=2e-6, atol=2e-6)


@torch.inference_mode()
def test_partial_compression_group_crosses_blocks_and_aux_self_uses_query_position():
    torch.manual_seed(98)
    c = config()
    c._attn_implementation = "eager"
    ref, actual = hf.Qwen4ExpTextAttention(c, 1), SharedQSA(c, 1)
    actual.load_state_dict(ref.state_dict())
    rotary, pool = hf.Qwen4ExpTextRotaryEmbedding(c), Pool()
    raw = torch.zeros(32, c.indexer_head_dim)
    a, b, outside = (CacheBlock(torch.device("cpu"), 2) for _ in range(3))
    x = torch.randn(8, c.hidden_size)
    for owner, rows, pages in [(a, x[:3], [18, 2]), (b, x[3:7], [6, 14])]:
        slots = torch.tensor([p+j for p in pages for j in range(2)][:len(rows)])
        view = plan([[owner]], [owner], [len(rows)], slots.tolist(), True)
        actual.forward_paged(rows, rotary, pool, 0, raw, slots, view)
        owner.grow_pages(torch.tensor(pages), len(rows))
    # The last explicit token and implicit self both have distance zero to q.
    slots = torch.tensor([26])
    v = plan([[a, b]], [outside], [1], [26], False)
    y = actual.forward_paged(x[-1:], rotary, pool, 0, raw, slots, v)
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6])
    phases = rotary(x, positions[None, None])
    mask = hf_indexer_mask(ref.indexer, x)
    expected, _ = ref(x[None], phases, mask)
    torch.testing.assert_close(y[0], expected[0, -1], atol=2e-6, rtol=2e-6)


def test_ngram_loader_preserves_fp8_bytes_and_numeric_shard_order(tmp_path):
    import json
    from safetensors.torch import save_file
    from minisgl.models.qwen4_exp_weights import load_ram_tables

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    rows = torch.arange(24 * 2, dtype=torch.float32).reshape(24, 2).to(torch.float8_e4m3fn)
    filename = "weights.safetensors"
    shards = {f"{prefix}.shard_{i}.weight": t for i, t in enumerate(rows.split(2))}
    save_file(shards, tmp_path / filename)
    index = {"weight_map": {key: filename for key in sorted(shards)}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    [(name, weight)] = load_ram_tables(tmp_path, SimpleNamespace(ple_layer_ids=[2], split_ngram_parts=12))
    assert name == "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert weight.device.type == "cpu"
    assert weight.dtype == torch.float8_e4m3fn
    assert torch.equal(weight.view(torch.uint8), rows.view(torch.uint8))


@pytest.mark.parametrize("share_key_frame", [False, True])
@torch.inference_mode()
def test_image_positions_in_sparse_groups_and_across_a_shared_boundary(share_key_frame):
    """Compare the paged, view-relative QSA to HF over the entire image history."""
    from minisgl.models.qwen4_exp_qsa import geometry

    torch.manual_seed(1097)
    c = config()
    c._attn_implementation = "eager"
    reference, actual = hf.Qwen4ExpTextAttention(c, 1), SharedQSA(c, 1)
    actual.load_state_dict(reference.state_dict())
    rotary, pool = hf.Qwen4ExpTextRotaryEmbedding(c), Pool()
    index_pool = torch.empty(32, c.indexer_head_dim)
    coords = torch.empty(32, 3, dtype=torch.int32)
    x = torch.randn(13, c.hidden_size)
    # Two different spatial axes, followed by text. The split leaves one
    # unpaired index key in the first segment (the toy compression ratio is 2).
    pos = torch.tensor([[0,1,1,1,1,2,2,2,2,3,4,5,6],
                        [0,1,1,2,2,2,2,3,3,4,5,6,7],
                        [0,1,2,1,2,1,2,1,2,4,5,6,7]]).T
    prefix, tail = (CacheBlock(torch.device("cpu"), 1) for _ in range(2))
    slots = torch.randperm(32)[:len(x)]
    for start, stop, chain, block, offset in ((0, 9, [prefix], prefix, 0),
                                               (9, 13, [prefix, tail], tail, 4)):
        local = pos[start:stop] - offset
        out = slots[start:stop]
        coords[out] = local.int()
        batch = SimpleNamespace(reqs=[SimpleNamespace(extend_len=len(out))],
                                is_prefill=True, out_loc=out)
        ar = SimpleNamespace(cache_structure=[chain], write_to=[block])
        views = build_views(batch, ar, None, rope_pool=coords, write_pos=local, ratio=2,
                            share_key_frame=share_key_frame)
        layouts = [geometry(view, 2, coords) for view in views]
        assert layouts[0].common_key_frame == share_key_frame
        y = actual.forward_paged(x[start:stop], rotary, pool, 0, index_pool, out,
                                 views, layouts, write_pos=attention_key_positions(views, local))
        mask = hf_indexer_mask(reference.indexer, x[:stop])
        phases = rotary(x, pos[:stop].T[:, None])
        expected, _ = reference(x[None, :stop], phases, mask)
        torch.testing.assert_close(y, expected[0, start:], atol=2e-6, rtol=2e-6)
        block.grow_pages(out, len(out))
        block.mrope_span_override = int(local.max()) + 1


@torch.inference_mode()
def test_shared_keys_can_move_to_a_different_rope_frame():
    from minisgl.models.qwen4_exp_qsa import geometry

    torch.manual_seed(732)
    c = config()
    c._attn_implementation = "eager"
    ref, actual = hf.Qwen4ExpTextAttention(c, 1), SharedQSA(c, 1)
    actual.load_state_dict(ref.state_dict())
    rotary, pool = hf.Qwen4ExpTextRotaryEmbedding(c), Pool()
    groups = torch.empty(32, c.indexer_head_dim)
    prefix, shared, tail = [CacheBlock(torch.device("cpu"), 1) for _ in range(3)]
    rows = torch.randn(9, c.hidden_size)
    for lo, hi, blocks, block in ((0, 3, [prefix], prefix), (3, 8, [prefix, shared], shared),
                                   (8, 9, [shared, tail], tail)):
        slots = torch.arange(lo, hi)
        local = torch.arange(hi - lo)
        batch = SimpleNamespace(reqs=[SimpleNamespace(extend_len=len(slots))], is_prefill=True, out_loc=slots)
        ar = SimpleNamespace(cache_structure=[blocks], write_to=[block])
        views = build_views(batch, ar, None, share_key_frame=True)
        layouts = [geometry(views[0], c.indexer_compress_ratio)]
        assert layouts[0].common_key_frame == (lo != 8)
        y = actual.forward_paged(rows[lo:hi], rotary, pool, 0, groups, slots, views, layouts,
                                 write_pos=attention_key_positions(views, local))
        block.grow_pages(slots, len(slots))
    assert shared.key_rope_origin == 3
    assert tail.key_rope_origin == 5
    seq = rows[3:]
    phases = rotary(seq, torch.arange(len(seq))[None, None])
    expected, _ = ref(seq[None], phases, hf_indexer_mask(ref.indexer, seq))
    torch.testing.assert_close(y[0], expected[0, -1], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("in_place", [False, True])
def test_join_translates_only_copied_right_keys(in_place):
    from unittest.mock import Mock
    from minisgl.shared_cache.session import SharedCacheSession

    left, right, fresh = [CacheBlock(torch.device("cpu")) for _ in range(3)]
    left.key_rope_origin, right.key_rope_origin = 4, 11
    destination = left if in_place else fresh
    session = SimpleNamespace(_shift_keys_=Mock())
    SharedCacheSession._join_key_frames(session, destination, left, right, 7, 5, 3)
    assert destination.key_rope_origin == 4 and right.key_rope_origin == 11
    session._shift_keys_.assert_called_once_with(block=destination, start=7, num_tokens=5, position_shift=-4)
    session._shift_keys_.reset_mock()
    SharedCacheSession._join_key_frames(session, destination, left, right, 0, 5, 0)
    assert destination.key_rope_origin == 11
    session._shift_keys_.assert_not_called()
    destination.clear()
    assert destination.key_rope_origin == 0
