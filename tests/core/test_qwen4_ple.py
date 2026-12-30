"""CPU checks of the FP8 lexical table and shared PLE histories."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from minisgl.models import qwen4_ple
from minisgl.models.qwen4_views import _ple_windows


@pytest.mark.parametrize("batches", [((4,), (8,), (9,)), ((4, 8), (9,))])
@torch.inference_mode()
def test_ple_preserves_eos_ngrams_and_dilated_conv_across_blocks(monkeypatch, batches):
    config = SimpleNamespace(
        hidden_size=8, hc_count=2, rms_norm_eps=1e-6, ple_embed_dim=16,
        ple_conv_kernel_size=3, ngram_size=3, heads_per_ngram=2, eos_token_id=1,
    )
    generator = torch.Generator().manual_seed(201)
    with torch.device("meta"):
        layer = qwen4_ple.Qwen4PLELayer(config, layer_idx=1)
    weights = {
        k: torch.randn(v.shape, generator=generator) * 0.25
        for k, v in layer.state_dict().items() if not k.startswith("ple_embedding.")
    }
    table = torch.randn(152, 4, generator=generator).to(torch.float8_e4m3fn)
    weights.update({
        "ple_embedding.layer_multipliers": torch.tensor([3, 5, 7]),
        "ple_embedding.ngram_heads_offsets": torch.tensor([0, 31, 68, 109]),
        "ple_embedding.ngram_heads_vocab_sizes": torch.tensor([31, 37, 41, 43]),
        "ple_embedding.ngram_embedding.weight": table,
        "ple_embedding.ngram_embedding.weight_scale": torch.tensor([0.5]),
    })
    layer.load_state_dict(weights)
    assert not weights
    assert layer.ple_embedding.ngram_embedding.weight is table

    ids = torch.tensor([8, 12, 1, 41, 17, 1, 7, 11, 6])
    x = torch.randn(len(ids), 16, generator=generator)
    # Hash the uninterrupted sequence independently, resetting history after EOS.
    expected_ids = []
    a = b = 1
    for token in ids.tolist():
        pair = token * 3 ^ a * 5
        triple = pair ^ b * 7
        expected_ids.append([pair % 31, pair % 37 + 31, triple % 41 + 68, triple % 43 + 109])
        a, b = (1, 1) if token == 1 else (token, a)
    assert layer.ple_embedding._ngram_ids(ids).tolist() == expected_ids
    embeddings = table.float()[torch.tensor(expected_ids)].flatten(-2) * 0.5

    def normalize(states, norm):
        return F.rms_norm(states.view(-1, 2, 8), (8,), eps=1e-6) * (1 + norm.weight.view(2, 8))

    key = normalize(embeddings @ layer.key_proj.weight.T, layer.norm_key)
    query = normalize(x, layer.norm_query)
    gate = (key * query).sum(-1, keepdim=True) / 8**0.5
    gate = (gate.sign() * gate.abs().clamp_min(1e-6).sqrt()).sigmoid()
    value = (gate * (embeddings @ layer.value_proj.weight.T).unsqueeze(1)).flatten(-2)
    states = normalize(value, layer.norm_conv).flatten(-2)
    conv = F.conv1d(F.pad(states.T, (6, 0)), layer.conv1d.weight, groups=16, dilation=3)
    expected = value + F.silu(conv.T)

    slots = torch.tensor([6, 7, 20, 21, 0, 1, 12, 13, 8])
    pool = SimpleNamespace(token_ids=torch.zeros(32, dtype=torch.int32), ple_conv={1: torch.zeros(32, 16)})
    ctx = SimpleNamespace(kv_cache=pool)
    monkeypatch.setattr(qwen4_ple, "get_global_ctx", lambda: ctx)
    outputs = []
    # Compare separate writes and a worker reading a sibling write in the same batch.
    start = 0
    for stops in batches:
        end = stops[-1]
        ctx.batch = SimpleNamespace(input_ids=ids[start:end].int(), out_loc=slots[start:end].int())
        pool.token_ids[slots[start:end]] = ctx.batch.input_ids
        windows = []
        cursor = start
        for stop in stops:
            history = slots[max(0, cursor - layer.history_len):cursor]
            windows.append(_ple_windows(history, slots[cursor:stop], layer.history_len))
            cursor = stop
        windows = torch.cat(windows)
        outputs.append(layer.forward(x[start:end], windows))
        start = end
    torch.testing.assert_close(torch.cat(outputs), expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(pool.ple_conv[1][slots], states, rtol=2e-6, atol=2e-6)


def test_ple_windows_keep_reader_boundaries_and_same_step_writes():
    writes = torch.tensor([17, 8, 29, 1])
    histories = ([6, 3], [3, 17], [], [5, 6, 7])
    windows = torch.cat([
        _ple_windows(writes.new_tensor(history), writes[i:i+1], 3) for i, history in enumerate(histories)
    ])
    assert windows.tolist() == [[-1, 6, 3, 17], [-1, 3, 17, 8], [-1, -1, -1, 29], [5, 6, 7, 1]]

    windows = torch.cat((_ple_windows(torch.tensor([9]), writes[:3], 3), _ple_windows(writes[:0], writes[3:], 3)))
    assert windows.tolist() == [[-1, -1, 9, 17], [-1, 9, 17, 8], [9, 17, 8, 29], [-1, -1, -1, 1]]
