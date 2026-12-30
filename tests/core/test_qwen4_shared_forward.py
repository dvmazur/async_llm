"""Sparse page selection, block histories, PLE and GDN on short contexts."""

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from minisgl.distributed import info as dist
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.models import qwen4_attn, qwen4_ple
from minisgl.models.qwen4_config import Qwen4Config
from minisgl.models.qwen4_views import QSAMetadata, build_shared_views
from minisgl.shared_cache.shared_block import CacheBlock
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)


CONFIG = dict(
    hidden_size=32, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
    indexer_head_dim=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=4,
    indexer_compress_ratio=2, num_hidden_layers=2, hidden_act="silu",
    layer_types=["linear_attention", "indexed_attention"], rms_norm_eps=1e-6,
    hc_count=4, hc_lowrank=8, ngram_vocab_size_base=31, heads_per_ngram=2,
    ple_layer_ids=[1], ple_embed_dim=16, ple_conv_kernel_size=3, ngram_size=3,
    vocab_size=64, eos_token_id=1, make_ngram_vocab_size_divisible_by=4,
    max_position_embeddings=4096, split_ngram_parts=1,
    rope_parameters=dict(rope_type="default", rope_theta=10000., partial_rotary_factor=0.5, mrope_section=[1, 1, 0]),
)


@pytest.fixture(scope="module")
def hf_cases(pytestconfig):
    # Always run the local oracles on 5.14. When requested, replay exactly the
    # same weights, inputs and positions in a single external 5.26 process.
    cases = []
    yield cases
    python = pytestconfig.getoption("--fp8-transformers-python")
    if python != sys.executable and cases:
        data = io.BytesIO()
        torch.save((CONFIG, cases), data)
        reference = Path(__file__).with_name("qwen4_shared_forward_reference.py")
        subprocess.run([python, reference], input=data.getvalue(), check=True)


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    config = Qwen4Config.from_hf(SimpleNamespace(**CONFIG))
    attn = qwen4_attn.Qwen4Attention(config, kv_idx=0)
    buffers = dict(
        kv=torch.zeros(2, 1, 16, 2, 2, 16), raw_index_keys=torch.zeros(1, 16, 2, 16),
        index_window_keys=torch.zeros(1, 16, 2, 16),
        rope_positions=torch.zeros(16, 2, 3, dtype=torch.int32), token_ids=torch.zeros(16, 2, dtype=torch.int32),
    ) | {0: torch.zeros(16, 2, 128)}
    pool = QSAPool(buffers, rotary=qwen4_attn.Qwen4RotaryEmbedding(config), indexers=(attn.indexer,))
    ctx = SimpleNamespace(kv_cache=pool, config=config, attention=attn)
    monkeypatch.setattr(qwen4_attn, "get_global_ctx", lambda: ctx)
    monkeypatch.setattr(qwen4_ple, "get_global_ctx", lambda: ctx)
    with torch.random.fork_rng(devices=[]):
        yield ctx


def plan(ctx, chains, writers, slots, *, prefill=True, local=None):
    sizes = [len(slots)] if prefill else [1] * len(writers)
    ctx.batch = SimpleNamespace(reqs=[SimpleNamespace(extend_len=n) for n in sizes],
                                is_prefill=prefill, out_loc=slots)
    if local is None:
        local = torch.cat([torch.arange(w.num_tokens, w.num_tokens + n) for w, n in zip(writers, sizes)])
        local = local[:, None].expand(-1, 3)
    pool = ctx.kv_cache
    pool.rope_positions[slots] = local.int()
    cache = build_shared_views(ctx.batch, chains, writers, slots, local, ratio=2, history_len=6)
    return QSAMetadata.pack(cache, ctx.config), cache.ple_windows


def attention(ctx):
    # Qwen3.5 eager attention has the same gated QKV math. Supply a dense
    # mask computed independently over the full logical history.
    ref = Qwen3_5Attention(Qwen3_5TextConfig(
        hidden_size=32, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
        rope_parameters=CONFIG["rope_parameters"].copy(), attn_implementation="eager",
    ), layer_idx=1).eval()
    weights = ref.state_dict()
    weights["indexer.index_qk_proj.weight"] = torch.nn.Linear(32, 48, bias=False).weight.detach()
    weights["indexer.q_layernorm.weight"] = torch.zeros(16)
    weights["indexer.k_layernorm.weight"] = torch.zeros(16)
    actual = ctx.attention
    state = dict(weights)
    state["qkv_proj.weight"] = torch.cat([state.pop(f"{p}_proj.weight") for p in ("q", "k", "v")])
    actual.load_state_dict(state)

    def check(rows, output, cases, positions=None):
        if positions is None:
            positions = torch.arange(len(rows))[:, None].expand(-1, 3)
        phases = Qwen3_5TextRotaryEmbedding(ref.config)(rows, positions.T[:, None])
        # Two query heads and one key head. Compress adjacent pairs before
        # normalization and RoPE, using the first token's position for the key.
        q1, q2, key = F.linear(rows, weights["indexer.index_qk_proj.weight"]).chunk(3, -1)
        q = F.rms_norm(torch.stack((q1, q2), dim=0), (16,), eps=1e-6)
        key = F.rms_norm(F.pad(key, (0, 0, 0, len(rows) % 2)).view(-1, 2, 16).mean(1), (16,), eps=1e-6)
        q, _ = apply_rotary_pos_emb(q[None], q[None], *phases)
        key, _ = apply_rotary_pos_emb(key[None, None], key[None, None], *(p[:, ::2] for p in phases))
        scores = (q[0] @ key[0, 0].T).relu().sum(0)
        mask = rows.new_full((len(rows), len(rows)), -torch.inf)
        for i, score in enumerate(scores):
            complete = (i + 1) // 2
            groups = score.masked_fill(torch.arange(len(score)) >= complete, -torch.inf).topk(min(2, len(score))).indices
            selected = groups[groups < complete] * 2
            mask[i, selected] = mask[i, selected + 1] = 0
            if i % 2 == 0:
                mask[i, i] = 0
        assert int(mask[-1].isfinite().sum()) == min(4, len(rows) // 2 * 2) + len(rows) % 2
        expected, _ = ref(rows[None], phases, mask[None, None])
        torch.testing.assert_close(output, expected[0, -len(output):], atol=2e-6, rtol=2e-6)
        cases.append((dict(weights), rows, positions, output))

    return actual, check


def prefill(ctx, actual, block, rows, pages):
    slots = torch.tensor([p + j for p in pages for j in range(2)][:len(rows)])
    qsa, _ = plan(ctx, [[block]], [block], slots)
    actual.forward(rows, qsa)
    block.grow_pages(torch.tensor(pages), len(rows))


@torch.inference_mode()
def test_paged_qsa_reorders_blocks_and_selects_across_page_boundaries(context, hf_cases):
    torch.manual_seed(704)
    actual, check = attention(context)
    x = torch.randn(12, 32)
    a, b = (CacheBlock(torch.device("cpu"), 2) for _ in range(2))
    # Noncontiguous slots, odd block length, reversed order, simultaneous writes.
    prefill(context, actual, a, x[:3], [10, 2])
    prefill(context, actual, b, x[3:8], [18, 8, 22])
    qsa, _ = plan(context, [[b, a], [a, b]], [a, b], torch.tensor([3, 23]), prefill=False)
    y = actual.forward(x[8:10], qsa)
    check(torch.cat((x[3:8], x[9:10], x[:3], x[8:9])), y[:1], hf_cases)
    check(torch.cat((x[:3], x[8:9], x[3:8], x[9:10])), y[1:], hf_cases)


@torch.inference_mode()
def test_partial_compression_group_crosses_blocks_and_aux_self_uses_query_position(context, hf_cases):
    torch.manual_seed(98)
    actual, check = attention(context)
    x = torch.randn(8, 32)
    a, b, outside = (CacheBlock(torch.device("cpu"), 2) for _ in range(3))
    prefill(context, actual, a, x[:3], [18, 2])
    prefill(context, actual, b, x[3:7], [6, 14])
    # The last explicit token and implicit self both have distance zero to q.
    qsa, _ = plan(context, [[a, b]], [outside], torch.tensor([26]), prefill=False)
    y = actual.forward(x[-1:], qsa)
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6])
    check(x, y, hf_cases, positions[:, None].expand(-1, 3))


def test_ple_history_skips_own_write_inside_chain(context):
    a, b = (CacheBlock(torch.device("cpu"), 2) for _ in range(2))
    a.grow_pages(torch.tensor([8, 24, 4]), 5)
    b.grow_pages(torch.tensor([10, 16]), 3)
    qsa, ple = plan(context, [[a, b], [a, b]], [a, b], torch.tensor([5, 17]), prefill=False)
    assert qsa.slots[0].tolist() == [8, 9, 24, 25, 4, 5, 10, 11, 16, 17]
    # PLE keeps only six prior tokens, including the other worker's new token.
    assert ple[0].tolist() == [25, 4, 10, 11, 16, 17, 5]
    assert ple[1].tolist() == [25, 4, 5, 10, 11, 16, 17]


@torch.inference_mode()
def test_decode_publishes_all_windows_before_selection(context):
    actual, _ = attention(context)
    pool = context.kv_cache
    block, outside = (CacheBlock(torch.device("cpu"), 2) for _ in range(2))
    prefill(context, actual, block, torch.randn(5, 32), [8, 24, 4])
    prefill(context, actual, outside, torch.randn(3, 32), [10, 16])
    # The first reader sees the second writer's slot 5. Only its own new
    # slot 17 is visible from outside, but its write window also uses 16.
    out = torch.tensor([17, 5])
    qsa, ple = plan(context, [[block], [block]], [outside, block], out, prefill=False)
    assert qsa.slots[0].tolist() == [8, 9, 24, 25, 4, 5, 17]
    assert ple[0].tolist() == [8, 9, 24, 25, 4, 5, 17]
    assert qsa.writes.index_windows.tolist() == [[16, 17], [4, 5]]
    rows = torch.randn(2, 32)
    indexer = actual.indexer
    _, keys = indexer.project(rows)
    with patch.object(indexer, "group_keys", wraps=indexer.group_keys) as group_keys:
        query = indexer.forward(rows, qsa, pool)
        group_keys.assert_called_once()
    torch.testing.assert_close(pool.raw_index_keys[0, out], keys)
    for window in qsa.writes.index_windows:
        a, b = window
        raw = pool.raw_index_keys[0, window][None]
        expected = indexer.group_keys(raw, pool.rope_positions[a][None], pool.rotary)
        torch.testing.assert_close(pool.index_window_keys[0, b], expected[0])
    positions = indexer.select_positions(query, qsa, pool)
    assert positions[0, -1].item() == 6
    assert positions[1, -1].item() == 6  # Padding sentinel for the shorter reader.

    # Replay from the same history so stale writes cannot hide an ordering bug.
    pool.raw_index_keys[0, out] = torch.nan
    pool.index_window_keys[0, out] = torch.nan
    qsa, _ = plan(context, [[block], [block]], [block, outside], out.flip(0), prefill=False)
    query = indexer.forward(rows.flip(0), qsa, pool)
    reordered = indexer.select_positions(query, qsa, pool)
    assert torch.equal(reordered, positions.flip(0))


@torch.inference_mode()
def test_image_positions_in_sparse_groups_and_across_a_shared_boundary(context, hf_cases):
    torch.manual_seed(1097)
    actual, check = attention(context)
    x = torch.randn(13, 32)
    # Two spatial axes, then text. The first segment ends on an unpaired key.
    pos = torch.tensor([[0,1,1,1,1,2,2,2,2,3,4,5,6],
                        [0,1,1,2,2,2,2,3,3,4,5,6,7],
                        [0,1,2,1,2,1,2,1,2,4,5,6,7]]).T
    prefix, tail = (CacheBlock(torch.device("cpu"), 1) for _ in range(2))
    slots = torch.randperm(32)[:len(x)]
    for start, stop, chain, block, offset in ((0, 9, [prefix], prefix, 0),
                                               (9, 13, [prefix, tail], tail, 4)):
        local = pos[start:stop] - offset
        out = slots[start:stop]
        qsa, _ = plan(context, [chain], [block], out, local=local)
        y = actual.forward(x[start:stop], qsa)
        check(x[:stop], y, hf_cases, pos[:stop])
        block.grow_pages(out, len(out))
        block.mrope_span_override = int(local.max()) + 1


@torch.inference_mode()
def test_shared_keys_can_move_to_a_different_rope_frame(context, hf_cases):
    torch.manual_seed(732)
    actual, check = attention(context)
    prefix, shared, tail = [CacheBlock(torch.device("cpu"), 1) for _ in range(3)]
    rows = torch.randn(9, 32)
    for lo, hi, chain, block in ((0, 3, [prefix], prefix), (3, 8, [prefix, shared], shared),
                                  (8, 9, [shared, tail], tail)):
        slots = torch.arange(lo, hi)
        qsa, _ = plan(context, [chain], [block], slots)
        y = actual.forward(rows[lo:hi], qsa)
        block.grow_pages(slots, len(slots))
    check(rows[3:], y, hf_cases)


@torch.inference_mode()
def test_ple_preserves_eos_ngrams_and_dilated_conv_across_blocks(context, hf_cases):
    torch.manual_seed(201)
    layer = qwen4_ple.Qwen4PLELayer(context.config, 0)
    weights = {name: torch.randn_like(tensor) * 0.1 for name, tensor in layer.state_dict().items()
               if not name.startswith("ple_embedding.")}
    weights.update({
        "ple_embedding.layer_multipliers": torch.tensor([3, 5, 7]),
        "ple_embedding.ngram_heads_offsets": torch.tensor([0, 31, 68, 109]),
        "ple_embedding.ngram_heads_vocab_sizes": torch.tensor([31, 37, 41, 43]),
        "ple_embedding.ngram_embedding.weight": torch.randn(152, 4).to(torch.float8_e4m3fn),
        "ple_embedding.ngram_embedding.weight_scale": torch.tensor([0.5]),
    })
    layer.load_state_dict(dict(weights))
    ids = torch.tensor([8, 12, 1, 41, 17, 1, 7, 11, 6])
    x = torch.randn(len(ids), 128)
    prefix, tail, full = (CacheBlock(torch.device("cpu"), 2) for _ in range(3))

    def run(chain, writer, sl, pages):
        n = sl.stop - sl.start
        slots = torch.tensor([p+j for p in pages for j in range(2)][:n])
        _, windows = plan(context, [chain], [writer], slots)
        context.batch.input_ids = ids[sl].int()
        context.kv_cache.token_ids[slots] = context.batch.input_ids
        out = layer.forward(x[sl], windows)
        writer.grow_pages(torch.tensor(pages), n)
        return out

    expected = run([full], full, slice(0, 9), [22, 24, 26, 28, 30])
    output = torch.cat((run([prefix], prefix, slice(0, 4), [6, 20]),
                        run([prefix, tail], tail, slice(4, 9), [0, 12, 8])))
    torch.testing.assert_close(output, expected, rtol=2e-6, atol=2e-6)
    hf_cases.append((weights, x, ids, output))


def test_chunk_fallback_preserves_model_recurrence(monkeypatch):
    from minisgl.models import qwen3_5_delta as delta

    monkeypatch.setattr(delta, "_fla_chunk", None)
    generator = torch.Generator().manual_seed(53)
    q, k, v = (torch.randn(1, 65, 2, 16, generator=generator).bfloat16() for _ in range(3))
    g = -torch.rand(1, 65, 2, generator=generator)
    beta = torch.rand(1, 65, 2, generator=generator).bfloat16()
    state = torch.randn(1, 2, 16, 16, generator=generator)
    actual = delta._chunk_delta(q, k, v, g, beta, initial_state=state)
    chunk = delta._chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state)
    scan = delta._recurrent_gated_delta_rule(q, k, v, g, beta, state)
    for tensor, chunked, sequential in zip(actual, chunk, scan, strict=True):
        torch.testing.assert_close(tensor, chunked, rtol=0, atol=0)
        # The sequential scan also exercises the 64-token chunk boundary.
        torch.testing.assert_close(tensor, sequential)


@pytest.mark.parametrize("pin_memory", [False, pytest.param(True, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA pinned memory"))])
def test_ngram_loader_preserves_fp8_bytes_and_numeric_shard_order(tmp_path, pin_memory):
    import json
    from safetensors.torch import save_file
    from minisgl.models.qwen4_weights import load_ram_tables

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    rows = torch.arange(24 * 2, dtype=torch.float32).reshape(24, 2).to(torch.float8_e4m3fn)
    filename = "weights.safetensors"
    shards = {f"{prefix}.shard_{i}.weight": t for i, t in enumerate(rows.split(2))}
    save_file(shards, tmp_path / filename)
    index = {"weight_map": {key: filename for key in sorted(shards)}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = SimpleNamespace(ple_layer_ids=[2], split_ngram_parts=12)
    [(name, weight)] = load_ram_tables(tmp_path, config, pin_memory=pin_memory)
    assert weight.is_pinned() == pin_memory
    assert name == "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert weight.device.type == "cpu"
    assert weight.dtype == torch.float8_e4m3fn
    assert torch.equal(weight.view(torch.uint8), rows.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FLA dispatch")
@pytest.mark.parametrize("workers", [1, 2])
def test_qwen4_decode_uses_scalar_beta_per_head(workers):
    from minisgl.models.qwen3_5_delta import _recurrent_delta

    heads, dim = 8, 128
    q = torch.zeros(workers, 1, heads, dim, dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1
    v = torch.ones_like(q)
    g = torch.full(q.shape[:-1], -0.5, dtype=torch.float32, device=q.device)
    beta = torch.arange(heads, dtype=q.dtype, device=q.device).expand(workers, 1, heads) / heads
    initial = torch.zeros(workers, heads, dim, dim, dtype=torch.float32, device=q.device)
    out, final = _recurrent_delta(q, q, v, g, beta, initial)
    # One-hot keys and a zero initial state write beta * v into the first
    # state row. The normalization epsilon accounts for the small FP32 error.
    expected_state = torch.zeros_like(initial)
    expected_state[:, :, 0, :] = beta[:, 0, :, None].float()
    torch.testing.assert_close(final, expected_state, rtol=2e-5, atol=1e-6)
    expected_out = (beta[..., None].float() / dim**0.5).expand_as(out).to(out.dtype)
    torch.testing.assert_close(out, expected_out, rtol=0, atol=0)


def test_shared_views_expand_each_block_once_per_forward(context):
    class CountedBlock(CacheBlock):
        calls = 0

        def token_slots_tensor(self):
            self.calls += 1
            return super().token_slots_tensor()

    prefix, writer, outside = (CountedBlock(torch.device("cpu"), 2) for _ in range(3))
    prefix.grow_pages(torch.tensor([8]), 2)
    writer.grow_pages(torch.tensor([12]), 1)
    outside.grow_pages(torch.tensor([16]), 1)
    chains = [[prefix, writer, prefix], [prefix, writer]]
    writers = [writer, outside]
    qsa, _ = plan(context, chains, writers, torch.tensor([13, 17]), prefill=False)
    assert [block.calls for block in (prefix, writer, outside)] == [1, 1, 1]
    assert qsa.slots[0].tolist() == [8, 9, 12, 13, 8, 9]
    assert qsa.query_edges.tolist() == [[0, 2, 4, 6], [0, 2, 4, 5]]
    assert qsa.slots[1].tolist() == [8, 9, 12, 13, 17, 0]
    assert qsa.writes.index_windows.tolist() == [[12, 13], [16, 17]]

    writer.append_token(None)
    outside.append_token(None)
    qsa, _ = plan(context, chains, writers, torch.tensor([20, 22]), prefill=False)
    assert [block.calls for block in (prefix, writer, outside)] == [2, 2, 2]
    assert qsa.slots[1].tolist() == [8, 9, 12, 13, 20, 22, 0]
    assert qsa.writes.index_windows.tolist() == [[13, 20], [17, 22]]
