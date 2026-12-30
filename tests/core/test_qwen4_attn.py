"""Qwen4 interleaved RoPE and paged attention on CPU."""

from types import SimpleNamespace

import minisgl.distributed.info as dist
import pytest
import torch
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.models import qwen4_attn
from minisgl.models.qwen4_attn import Qwen4Attention, Qwen4RotaryEmbedding
from minisgl.models.qwen4_views import QSAMetadata, build_serving_views
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen4_rotary_text_and_image(dtype):
    config = SimpleNamespace(
        head_dim=256, partial_rotary_factor=0.25, rotary_config=SimpleNamespace(base=10_000_000),
        mrope_section=(11, 11, 10),
    )
    with torch.device("meta"):
        rotary = Qwen4RotaryEmbedding(config)
    x = torch.empty(5, 256, dtype=dtype)
    positions = torch.tensor([[0, 1, 1, 2, 32768], [0, 1, 3, 2, 32768], [0, 4, 2, 2, 32768]])
    inv_freq = 1.0 / (10_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    for axes in (positions[:1], positions):
        cos, sin = rotary(x, axes[:, None])
        torch.testing.assert_close(rotary.inv_freq, inv_freq, rtol=0, atol=0)
        # The 32 frequencies alternate T,H,W ten times and end with T,H.
        freqs = axes.expand(3, -1)[torch.arange(32) % 3].T * inv_freq
        expected = freqs.repeat(1, 2)[None]
        torch.testing.assert_close(cos, expected.cos().to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(sin, expected.sin().to(dtype), rtol=0, atol=0)


@torch.inference_mode()
def test_qwen4_gated_attention_below_index_budget(monkeypatch):
    # Below the QSA budget, all causal keys are visible as in Qwen3.5 eager attention.
    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    hf = Qwen3_5TextConfig(
        hidden_size=32, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
        attn_implementation="eager", rope_parameters=dict(
            rope_type="default", rope_theta=10_000.0, partial_rotary_factor=0.5, mrope_section=[2, 1, 1],
        ),
    )
    config = SimpleNamespace(
        hidden_size=32, head_dim=16, num_qo_heads=4, num_kv_heads=2, rms_norm_eps=hf.rms_norm_eps,
        partial_rotary_factor=0.5, rotary_config=SimpleNamespace(base=10_000), mrope_section=(2, 1, 1),
        indexer_head_dim=8, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=8, indexer_compress_ratio=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        reference = Qwen3_5Attention(hf, layer_idx=0).eval()
        attention = Qwen4Attention(config, kv_idx=0)
        state = reference.state_dict()
        state["qkv_proj.weight"] = torch.cat([state.pop(f"{p}_proj.weight") for p in ("q", "k", "v")])
        state["indexer.index_qk_proj.weight"] = torch.randn(24, 32)
        state["indexer.q_layernorm.weight"] = torch.zeros(8)
        state["indexer.k_layernorm.weight"] = torch.zeros(8)
        attention.load_state_dict(state)
        x = torch.randn(6, 32)

    buffers = dict(
        kv=torch.zeros(2, 1, 4, 2, 2, 16), raw_index_keys=torch.zeros(1, 4, 2, 8),
        index_window_keys=torch.zeros(1, 4, 2, 8),
        rope_positions=torch.zeros(4, 2, 3, dtype=torch.int32), token_ids=torch.zeros(4, 2, dtype=torch.int32),
    )
    pool = QSAPool(buffers, rotary=Qwen4RotaryEmbedding(config), indexers=(attention.indexer,))
    slots = torch.tensor([6, 7, 2, 3, 0, 1])
    ctx = SimpleNamespace(kv_cache=pool, batch=SimpleNamespace(out_loc=slots.int()))
    monkeypatch.setattr(qwen4_attn, "get_global_ctx", lambda: ctx)
    positions = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3, 3, 3]])
    pool.rope_positions[slots] = positions.int()
    ctx.batch.reqs = [SimpleNamespace(table_idx=0, device_len=len(x), extend_len=len(x), cached_len=0)]
    cache = build_serving_views(ctx.batch, slots[None], slots, positions, ratio=4, history_len=0)
    actual = attention.forward(x, QSAMetadata.pack(cache, config))

    phases = Qwen3_5TextRotaryEmbedding(hf)(x, positions.T[:, None])
    mask = torch.full((1, 1, len(x), len(x)), -torch.inf).triu(1)
    expected, _ = reference(x[None], phases, mask)
    torch.testing.assert_close(actual, expected[0], atol=2e-6, rtol=2e-6)
    assert (pool.index_window_keys[0, slots[3:]].norm(dim=-1) > 0).all()
