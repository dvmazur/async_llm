"""Long-context parity on one GPU. Compare both engines against Transformers."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from .qwen4_forward import checkpoint_path
from .comparison import ERROR_METRICS, aggregate, distances
from .qwen4_long import LENGTHS, fixture_manifest, read_fixtures


def check_long(directory):
    reports = {}
    for length, pair in read_fixtures(directory).items():
        for layout in ("flat", "branched"):
            for phase, rows in (("prefill", slice(0, 1)), ("decode", slice(1, None))):
                mini, sg = [], []
                for i, (_, teacher) in enumerate(pair):
                    def read(engine):
                        logits = torch.load(directory / f"{engine}-{length}-{i}.pt", weights_only=True)
                        assert logits.shape == (len(teacher) + 1, 248320)
                        return logits[rows]
                    ref = read("transformers")
                    mini.append(distances(read("mini-" + layout), ref))
                    sg.append(distances(read("sglang"), ref))
                actual, baseline = aggregate(mini), aggregate(sg)
                reports[f"{length}-{layout}-{phase}"] = {"mini": actual, "sglang": baseline}
    (directory / "long-parity.json").write_text(json.dumps(reports, indent=2))
    for key, entry in reports.items():
        for metric in ERROR_METRICS:
            assert entry["mini"][metric] <= 2.0 * entry["sglang"][metric], (key, metric, entry)
    return reports


@pytest.mark.skipif(not checkpoint_path(), reason="requires a Qwen FP8 checkpoint and one H200")
def test_full_forward_at_8k_and_32k(tmp_path, pytestconfig, qwen4_tokenizer):
    fixture_manifest(tmp_path, qwen4_tokenizer)
    workers = {"sglang": pytestconfig.getoption("--fp8-sglang-python"),
               "transformers": pytestconfig.getoption("--fp8-transformers-python"), "mini": sys.executable}
    for engine, python in workers.items():
        subprocess.run([python, "-m", "tests.e2e.fp8.qwen4_long",
                        engine, checkpoint_path(), str(tmp_path)],
                       check=True, timeout=pytestconfig.getoption("--fp8-timeout"))
    check_long(Path(tmp_path))


@pytest.mark.skipif(not checkpoint_path(), reason="requires learned indexer weights and H200")
@torch.inference_mode()
@pytest.mark.parametrize("length", LENGTHS)
def test_learned_indexer_at_production_budget(length, tmp_path, pytestconfig):
    from safetensors import safe_open
    from minisgl.models.qwen4_attn import Qwen4RotaryEmbedding
    from minisgl.models.qwen4_indexer import Qwen4QSAIndexer
    from minisgl.utils import torch_dtype
    from tests.core.e2e_model import model_config
    from tests.core.test_qwen4_index_selection import last_query, make_pool, query_metadata, selected_logical, store_block

    model = Path(checkpoint_path())
    config = model_config(str(model))
    layer = next(i for i, kind in enumerate(config.layer_types) if kind == "indexed_attention")
    prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
    mapping = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for name, file in mapping.items():
        if name.startswith(prefix):
            with safe_open(model/file, framework="pt", device="cuda:0") as f:
                weights[name[len(prefix):]] = f.get_tensor(name)
    device, dtype = weights["index_qk_proj.weight"].device, weights["index_qk_proj.weight"].dtype
    with torch.device("meta"), torch_dtype(dtype):
        indexer = Qwen4QSAIndexer(config, 0)
    indexer.load_state_dict(weights.copy())
    assert indexer.compress_ratio == 4 and indexer.token_budget == 2048
    rotary = Qwen4RotaryEmbedding(config)
    gen = torch.Generator(device=device).manual_seed(924)
    # Share one long block after prefixes of all four alignments. A separate tail grows at decode.
    raw_all = []
    hidden_queries = torch.randn(5, config.hidden_size, device=device, dtype=dtype, generator=gen)
    raw_size = indexer.index_head_dim
    for chunk in range(0, length+16, 256):
        n = min(256, length+16-chunk)
        x = torch.randn(n, config.hidden_size, device=device, dtype=dtype, generator=gen)
        raw_all.append(indexer.index_qk_proj.forward(x)[:, -raw_size:].contiguous())
    raw = torch.cat(raw_all)
    slots = torch.randperm(len(raw), device=device, generator=gen)
    pool = make_pool(raw, indexer, rotary)
    shared_n = length - 4
    shared = slots[:shared_n]
    store_block(pool, shared, raw[:shared_n])
    shared_before = pool.index_window_keys[0, shared[3:]].clone()
    iq, query_keys = indexer.project(hidden_queries)

    inputs, output = tmp_path / "index-inputs.pt", tmp_path / "index-oracle.pt"
    torch.save((weights, raw, hidden_queries), inputs)
    subprocess.run([pytestconfig.getoption("--fp8-transformers-python"), "-m",
                    "tests.e2e.fp8.qwen4_index_reference", str(model), str(length), str(inputs), str(output)],
                   check=True, timeout=pytestconfig.getoption("--fp8-timeout"))
    scores_by_row = torch.load(output, weights_only=True)
    inputs.unlink()

    overlap = []
    for offset in range(4):
        p = 4 - offset
        prefix = slots[shared_n:shared_n+p]
        store_block(pool, prefix, raw[shared_n:shared_n+p])
        for step in range(5):
            tail = slots[length:length+step+1]
            store_block(pool, tail, query_keys[step:step+1])
            view = last_query([prefix, shared, tail])
            qsa_inputs = query_metadata(view, config)
            actual_scores = indexer.score_groups(iq[step:step+1], qsa_inputs, pool)[0]
            actual = selected_logical(indexer, iq[step:step+1], view, pool)
            reference, expected = scores_by_row[offset, step]
            n = len(view.slots)
            # A change of RoPE origin introduces BF16 rounding. Compare every score;
            # assess near-cutoff swaps in score units, measured independently here.
            torch.testing.assert_close(actual_scores, reference, rtol=.025, atol=.007 * reference.abs().max().item())
            assert len(actual) == len(expected) == 2048 + n % 4
            picked = actual[:2048:4] // 4
            assert torch.equal(actual[:2048].view(-1,4), picked[:,None]*4 + torch.arange(4,device=device))
            assert torch.equal(actual[2048:], expected[2048:])
            overlap.append(int(torch.isin(picked, expected[:2048:4] // 4).sum()))
            if not torch.equal(actual, expected):
                cutoff = reference[expected[:2048:4]//4].min()
                error = (actual_scores-reference).abs().max()
                assert (reference[picked] >= cutoff-2*error).all()
                missing = torch.ones_like(reference, dtype=torch.bool)
                missing[picked] = False
                assert (reference[missing] <= cutoff+2*error).all()
    print(f"learned groups, length={length}: minimum overlap={min(overlap)}/512 over {len(overlap)} rows", flush=True)
    assert torch.equal(pool.index_window_keys[0, shared[3:]], shared_before)
    assert torch.equal(pool.raw_index_keys[0, shared], raw[:shared_n])
