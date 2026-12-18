"""Qwen4 model assembly, paged layout, and stream mixing without a checkpoint."""

import pytest
import torch
import torch.nn.functional as F
import minisgl.distributed.info as dist
from minisgl.kvcache.qsa_pool import QSAPool
from minisgl.models import ModelConfig, create_model
from minisgl.models.qwen4 import Qwen4ForCausalLM
from minisgl.models.qwen4_residual import Qwen4GatedResidual
from minisgl.utils import torch_dtype
from minisgl.utils.hf import _RawConfig


def tiny_config(family="Qwen4Exp"):
    return ModelConfig.from_hf(_RawConfig(
        architectures=[family + "ForConditionalGeneration"],
        quantization_config=dict(quant_method="fp8", weight_block_size=[128, 128]),
        text_config=dict(
            model_type="qwen4_exp_text" if family == "Qwen4Exp" else "qwen4_moe_text",
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            hidden_size=128, vocab_size=256, hidden_act="silu", output_gate_type="sigmoid",
            max_position_embeddings=4096, rms_norm_eps=1e-6, num_experts=4, num_experts_per_tok=2,
            moe_intermediate_size=128, shared_expert_intermediate_size=128,
            rope_parameters={"rope_theta": 10000, "partial_rotary_factor": 0.25},
            layer_types=["linear_attention", "full_attention"] * 2, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
            linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=8, indexer_n_heads=2,
            indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
            ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3,
            heads_per_ngram=2, ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=4,
            split_ngram_parts=2, eos_token_id=1,
        ),
    ))


@pytest.mark.parametrize("family", ["Qwen4Exp", "Qwen4Moe"])
def test_qwen4_registry_and_layout(monkeypatch, family):
    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    config = tiny_config(family)
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        model = create_model(config)
    assert isinstance(model, Qwen4ForCausalLM)
    layers = model.model.layers.op_list
    assert [layer.self_attn.kv_idx for layer in layers if not layer._is_linear] == [0, 1]
    assert [i for i, layer in enumerate(layers) if layer.ple is not None] == [1]
    assert "model.layers.1.self_attn.qkv_proj.weight" in model.state_dict()
    layout = model.kv_cache_layout(config, 16, torch.bfloat16, 1)
    pool = layout.allocate(3, torch.device("cpu"))
    assert isinstance(pool, QSAPool)
    # No forward is needed to bind the pool to the model's QSA layers.
    assert pool.rotary is model.model.rotary
    assert pool.indexers == (layers[1].self_attn.indexer, layers[3].self_attn.indexer)
    assert pool.raw_index_keys.shape == pool.index_window_keys.shape == (2, 48, 16)
    assert pool.ple_conv[1].shape == (48, 512)
    buffers = [pool._kv_buffer, pool.token_ids, pool.rope_positions, pool.raw_index_keys, pool.index_window_keys, pool.ple_conv[1]]
    assert sum(t.nbytes for t in buffers) == 3 * layout.bytes_per_page


@pytest.mark.parametrize("combine", [True, False])
def test_hyper_connection(combine):
    c = tiny_config()
    mixer = Qwen4GatedResidual(c, use_combine=combine)
    gen = torch.Generator().manual_seed(11)
    for weight in mixer.state_dict().values():
        weight.normal_(generator=gen, std=0.04)
    x = torch.randn(33, c.hc_count * c.hidden_size, generator=gen)
    normed = F.rms_norm(x.view(33, c.hc_count, -1), (c.hidden_size,), eps=c.rms_norm_eps)
    normed = normed.flatten(1) * (1 + mixer.hc_norm.weight)
    low = F.silu(normed @ mixer.input_mix_weight_down.weight.T / c.hc_count)
    mix = torch.sigmoid(low @ mixer.input_mix_weight_up.weight.T)
    expected = (mix * normed).view(33, c.hc_count, -1).mean(1)
    result = mixer.forward(x)
    if combine:
        result, residual, weights = result
        assert residual is x
        torch.testing.assert_close(weights, 2 * (normed @ mixer.block_inject_weight.weight.T / c.hc_count).sigmoid())
    else:
        assert mixer.block_inject_weight is None
    torch.testing.assert_close(result, expected)
