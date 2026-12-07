"""Compare each short forward to the HF oracle using the Gemma branch's 1.5x gate.

Set QWEN4_MODEL to the local Qwen4-35B-A3B-FP8 checkpoint (or QWEN38_MODEL for Flash-Next).
All three model processes use the same single visible GPU, sequentially.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from .comparison import ERROR_METRICS, aggregate, distances
from .qwen38_forward import CASES, checkpoint_path


def check_panel(directory):
    reports = {}
    for layout in ("flat", "split", "branched"):
        for phase, rows in (("prefill", slice(0, 1)), ("decode", slice(1, None))):
            mini, sg = [], []
            for i, (_, teacher) in enumerate(CASES):
                if layout == "branched" and i < 2:
                    continue
                def get(engine):
                    logits = torch.load(directory / f"{engine}-{i}.pt", weights_only=True)
                    assert logits.ndim == 2 and logits.shape[0] == len(teacher)
                    return logits[rows]
                ref = get("transformers")
                mini.append(distances(get(f"mini-{layout}"), ref))
                sg.append(distances(get("sglang"), ref))
            actual, baseline = aggregate(mini), aggregate(sg)
            reports.setdefault(layout, {})[phase] = {"mini": actual, "sglang": baseline}
            for metric in ERROR_METRICS:
                assert actual[metric] <= 1.5 * baseline[metric], (layout, phase, metric, actual, baseline)
    return reports


@pytest.mark.skipif(not checkpoint_path(), reason="requires a Qwen FP8 checkpoint and one H200")
def test_qwen38_external_parity(tmp_path, pytestconfig):
    directory = Path(tmp_path)
    workers = {"sglang": pytestconfig.getoption("--fp8-sglang-python"),
               "transformers": pytestconfig.getoption("--fp8-transformers-python"),
               "mini": sys.executable}
    for engine, python in workers.items():
        subprocess.run([python, "-m", "tests.e2e.fp8.qwen38_forward",
                        engine, checkpoint_path(), str(directory)], check=True,
                       timeout=pytestconfig.getoption("--fp8-timeout"))
    report = check_panel(directory)
    (directory / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


@pytest.mark.skipif(not checkpoint_path(), reason="requires a Qwen FP8 checkpoint and one H200")
@torch.inference_mode()
def test_learned_qsa_prunes_across_short_shared_blocks():
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention, Qwen4ExpTextRotaryEmbedding,
    )
    from minisgl.models.qwen4_exp_cache import SharedQSA, TokenView

    path = Path(checkpoint_path())
    c = AutoConfig.from_pretrained(path, local_files_only=True).text_config
    if c.model_type == "qwen4_moe_text":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextAttention as Qwen4ExpTextAttention,
            Qwen4MoeTextRotaryEmbedding as Qwen4ExpTextRotaryEmbedding,
        )
    c.indexer_budget = 8  # Two winning groups plus the partial tail; keep all learned weights.
    c._attn_implementation = "eager"
    layer = next(i for i, kind in enumerate(c.layer_types) if kind != "linear_attention")
    prefix = f"model.language_model.layers.{layer}.self_attn."
    mapping = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for key, file in mapping.items():
        if key.startswith(prefix):
            with safe_open(path / file, framework="pt", device="cuda:0") as f:
                weights[key[len(prefix):]] = f.get_tensor(key)
    with torch.device("meta"):
        ref, actual = Qwen4ExpTextAttention(c, layer), SharedQSA(c, layer)
    ref.load_state_dict(weights, assign=True)
    actual.load_state_dict(weights, assign=True)
    rotary = Qwen4ExpTextRotaryEmbedding(c).cuda()
    device, dtype = ref.k_proj.weight.device, ref.k_proj.weight.dtype
    generator = torch.Generator(device=device).manual_seed(48)
    x = torch.randn(19, c.hidden_size, generator=generator, dtype=dtype, device=device)
    # Interleave physical slots. The logical split cuts a group of four.
    slots = torch.randperm(32, generator=generator, device=device)[:len(x)]
    class Pool:
        def __init__(self):
            shape = (8, 4, c.num_key_value_heads, c.head_dim)
            self.k, self.v = [x.new_empty(shape) for _ in range(2)]
        def k_cache(self, layer):
            return self.k
        def v_cache(self, layer):
            return self.v
    pool = Pool()
    raw = x.new_empty(32, c.indexer_head_dim)
    outputs = []
    for start, stop in [(0, 7), (7, 18), (18, 19)]:
        positions = torch.arange(start, stop, device=device)
        view = TokenView(slice(0, stop-start), slots[:stop], positions, slots[:start])
        outputs.append(actual.forward_paged(x[start:stop], rotary, pool, 0, raw, slots[start:stop], [view]))
    phases = rotary(x, torch.arange(len(x), device=device)[None, None])
    from tests.core.test_qwen38_shared_forward import hf_indexer_mask, final_hf_selection
    mask = hf_indexer_mask(ref.indexer, x)
    selected_count = len(final_hf_selection(ref.indexer, x, phases, mask))
    assert selected_count == 8 + len(x) % 4
    expected, _ = ref(x[None], phases, mask)
    actual_output = torch.cat(outputs)
    print(f"learned QSA: selected {selected_count}/{len(x)}, "
          f"max absolute output difference {(actual_output - expected[0]).abs().max().item():.6g}")
    torch.testing.assert_close(actual_output, expected[0], atol=.02, rtol=.02)
