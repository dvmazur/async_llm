"""KV page sizing, slot copies and standalone pool construction."""

import pytest
import torch
from minisgl.models.config import MSglQwen3_5Config
from minisgl.models.qwen3_5 import Qwen3_5ForCausalLM
from transformers import Qwen3_5TextConfig


@pytest.fixture
def config():
    return MSglQwen3_5Config.from_hf(
        Qwen3_5TextConfig(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=8,
        )
    )


def test_cache_page_size_and_slot_copy(config):
    layout = Qwen3_5ForCausalLM.kv_cache_layout(config, 4, torch.bfloat16, 2)
    pool = layout.allocate(3, torch.device("cpu"))
    tables = [
        layer.flatten(0, 1)
        for i in range(pool.num_layers)
        for layer in (pool.k_cache(i), pool.v_cache(i))
    ]
    assert sum(t.numel() * t.element_size() for t in tables) == 3 * layout.bytes_per_page
    source = torch.tensor([9, 1, 5])
    destination = torch.tensor([1, 5, 3])
    expected = []
    for table in tables:
        table.copy_(torch.arange(table.numel()).view_as(table) % 251)
        snapshot = table.clone()
        snapshot[destination] = table[source]
        expected.append(snapshot)
    pool.copy_slots(source, destination)
    for table, snapshot in zip(tables, expected, strict=True):
        torch.testing.assert_close(table, snapshot, rtol=0, atol=0)


def test_standalone_pool_without_architectures(config):
    assert not config.architectures
    layout = Qwen3_5ForCausalLM.kv_cache_layout(config, 4, torch.float32, 1)
    pool = layout.allocate(3, torch.device("cpu"))
    assert pool.num_layers == config.num_kv_layers
    assert pool.k_cache(0).shape == (3, 4, config.num_kv_heads, config.head_dim)
