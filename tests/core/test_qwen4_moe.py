"""Qwen4 routing and FP8 expert checks without a full checkpoint."""

from types import SimpleNamespace

import minisgl.distributed.info as dist
import pytest
import torch
import torch.nn.functional as F
from minisgl.models.qwen4_moe import Qwen4SparseMoeBlock, Qwen4TopKRouter
from minisgl.utils import torch_dtype
from transformers.integrations.finegrained_fp8 import FP8Experts, fp8_grouped_mm_experts_forward


@pytest.mark.parametrize("normalize", [False, True])
def test_qwen4_topk_router(normalize):
    config = SimpleNamespace(hidden_size=4, num_experts=4, num_experts_per_tok=2, norm_topk_prob=normalize)
    router = Qwen4TopKRouter(config)
    router.weight = torch.eye(4, dtype=torch.bfloat16)
    x = torch.tensor([[0, 2, -2, 1], [-1, 0, 3, 2]], dtype=torch.bfloat16)
    logits, weights, indices = router.forward(x)
    assert torch.equal(logits, x)
    assert indices.tolist() == [[1, 3], [2, 3]]
    expected = x.float().softmax(-1).gather(1, indices)
    if normalize:
        expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, expected.bfloat16(), rtol=0, atol=0)


def test_hf_experts_load_with_minisgl_prefix(monkeypatch):
    from tests.core.test_qwen4_model import tiny_config

    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        block = Qwen4SparseMoeBlock(tiny_config())
    assert isinstance(block.experts, FP8Experts)
    prefix = "model.layers.0.mlp"
    specs = block.state_dict(prefix=prefix)
    assert {k.removeprefix(prefix + ".experts.") for k in specs if ".experts." in k} == {
        "gate_up_proj", "gate_up_proj_scale_inv", "down_proj", "down_proj_scale_inv",
    }
    weights = {k: torch.zeros_like(v, device="cpu") for k, v in specs.items()}
    key = prefix + ".experts.gate_up_proj"
    with pytest.raises(TypeError, match="gate_up_proj"):
        block.load_state_dict({**weights, key: weights[key].float()}, prefix=prefix)
    block.load_state_dict(weights.copy(), prefix=prefix)
    loaded = block.state_dict(prefix=prefix)
    assert loaded.keys() == weights.keys()
    for name in weights:
        assert loaded[name].data_ptr() == weights[name].data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the grouped FP8 CUDA kernel")
@pytest.mark.parametrize("tokens", [1, 32, 137])
@torch.inference_mode()
def test_qwen4_fp8_moe_matches_transformers(monkeypatch, tokens):
    monkeypatch.setattr(dist, "_TP_INFO", dist.DistributedInfo(0, 1))
    config = SimpleNamespace(
        hidden_size=256, hidden_act="silu", num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=128, shared_expert_intermediate_size=128,
        weight_block_size=128, norm_topk_prob=True,
    )
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        block = Qwen4SparseMoeBlock(config)
        reference = FP8Experts(config, block_size=(128, 128))
    generator = torch.Generator(device="cuda").manual_seed(42)

    def sample(shape):
        return torch.randn(shape, generator=generator, device="cuda") * 0.05

    state = {}
    for key, param in block.state_dict().items():
        value = sample(param.shape)
        if key.endswith("_scale_inv"):
            value = value.abs()
        elif param.dtype == torch.float8_e4m3fn:
            value = value * 20
        state[key] = value.to(param.dtype)
    reference.load_state_dict(
        {k.removeprefix("experts."): v for k, v in state.items() if k.startswith("experts.")},
        assign=True,
    )
    block.load_state_dict(state.copy())
    x = sample((tokens, config.hidden_size)).bfloat16()
    logits = F.linear(x, state["gate.weight"])
    weights, indices = logits.float().softmax(-1).topk(config.num_experts_per_tok)
    weights = (weights / weights.sum(-1, keepdim=True)).bfloat16()
    routed = fp8_grouped_mm_experts_forward(reference, x, indices, weights)
    gate, up = state["shared_expert.gate_up_proj.weight"].chunk(2)
    shared = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), state["shared_expert.down_proj.weight"])
    expected = routed + F.linear(x, state["shared_expert_gate.weight"]).sigmoid() * shared
    torch.testing.assert_close(block.forward(x), expected, rtol=0, atol=0)
