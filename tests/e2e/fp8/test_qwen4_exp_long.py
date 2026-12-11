"""Fresh long-context parity runs on one GPU, using exactly the existing parity tolerance."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from .qwen4_exp_forward import checkpoint_path
from .comparison import ERROR_METRICS, aggregate, distances
from .qwen4_exp_long import LENGTHS, cases


def check_long(directory):
    reports = {}
    for length in LENGTHS:
        for layout in ("flat", "branched"):
            for phase, rows in (("prefill", slice(0, 1)), ("decode", slice(1, None))):
                mini, sg = [], []
                for i, (_, teacher) in enumerate(cases(length)):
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
            assert entry["mini"][metric] <= 1.5 * entry["sglang"][metric], (key, metric, entry)
    return reports


@pytest.mark.skipif(not checkpoint_path(), reason="requires a Qwen FP8 checkpoint and one H200")
def test_full_forward_at_8k_and_32k(tmp_path, pytestconfig):
    workers = {"sglang": pytestconfig.getoption("--fp8-sglang-python"),
               "transformers": pytestconfig.getoption("--fp8-transformers-python"), "mini": sys.executable}
    for engine, python in workers.items():
        subprocess.run([python, "-m", "tests.e2e.fp8.qwen4_exp_long",
                        engine, checkpoint_path(), str(tmp_path)],
                       check=True, timeout=pytestconfig.getoption("--fp8-timeout"))
    check_long(Path(tmp_path))


@pytest.mark.skipif(not checkpoint_path(), reason="requires learned indexer weights and H200")
@torch.inference_mode()
@pytest.mark.parametrize("length", LENGTHS)
def test_learned_indexer_at_production_budget(length):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextQSAIndexer, Qwen4ExpTextRotaryEmbedding, apply_rotary_pos_emb,
    )
    from minisgl.models.qwen4_exp_qsa import Segment, Write, attend_views, geometry, score_groups, store_groups
    from tests.core.test_qwen4_exp_index_selection import last_query, selected_logical

    model = Path(checkpoint_path())
    hf = AutoConfig.from_pretrained(model, local_files_only=True).text_config
    if hf.model_type == "qwen4_moe_text":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextQSAIndexer as Qwen4ExpTextQSAIndexer,
            Qwen4MoeTextRotaryEmbedding as Qwen4ExpTextRotaryEmbedding,
        )
    layer = next(i for i,t in enumerate(hf.layer_types) if t != "linear_attention")
    prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
    mapping = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for name, file in mapping.items():
        if name.startswith(prefix):
            with safe_open(model/file, framework="pt", device="cuda:0") as f:
                weights[name[len(prefix):]] = f.get_tensor(name)
    with torch.device("meta"):
        indexer = Qwen4ExpTextQSAIndexer(hf, layer)
    indexer.load_state_dict(weights, assign=True)
    assert indexer.compress_ratio == 4 and indexer.token_budget == 2048
    rotary = Qwen4ExpTextRotaryEmbedding(hf).cuda()
    device, dtype = weights["index_qk_proj.weight"].device, weights["index_qk_proj.weight"].dtype
    gen = torch.Generator(device=device).manual_seed(924)
    # Share one long block after prefixes of all four alignments. A separate tail grows at decode.
    raw_all = []
    hidden_queries = torch.randn(5, hf.hidden_size, device=device, dtype=dtype, generator=gen)
    raw_size = indexer.index_head_dim
    for chunk in range(0, length+16, 256):
        n = min(256, length+16-chunk)
        x = torch.randn(n, hf.hidden_size, device=device, dtype=dtype, generator=gen)
        raw_all.append(indexer.index_qk_proj(x)[:, -raw_size:].contiguous())
    raw = torch.cat(raw_all)
    slots = torch.randperm(len(raw), device=device, generator=gen)
    pool = torch.empty_like(raw)
    shared_n = length - 4
    shared = Segment(slots[:shared_n], {})
    store_groups(indexer, rotary, raw[:shared_n], shared.slots,
                 [Write(slice(0, shared_n), 0, shared.edges)], pool, layer=0)
    shared_before = pool[shared.slots[3:]].clone()
    qk = indexer.index_qk_proj(hidden_queries)
    iq = indexer.q_layernorm(qk[:, :-raw_size].reshape(5, indexer.index_n_heads, raw_size))
    batch_views, batch_winners = [], []
    overlap = []
    for offset in range(4):
        p = 4 - offset
        prefix_seg = Segment(slots[shared_n:shared_n+p], {})
        store_groups(indexer, rotary, raw[shared_n:shared_n+p], prefix_seg.slots,
                     [Write(slice(0, p), 0, prefix_seg.edges)], pool, 0)
        edges = {}
        for step in range(5):
            new_slot = slots[length+step:length+step+1]
            new_raw = qk[step:step+1, -raw_size:]
            store_groups(indexer, rotary, new_raw, new_slot, [Write(slice(0,1), step, edges)], pool, 0)
            tail = Segment(slots[length:length+step+1], edges)
            view = last_query([prefix_seg, shared, tail])
            actual_scores = score_groups(indexer, rotary, iq[step:step+1], view, geometry(view, 4), pool, 0)[0]
            actual = selected_logical(indexer, rotary, iq[step:step+1], view, pool)

            # Independent oracle in request order. No production slot or segment metadata.
            raw_ref = torch.cat((raw[shared_n:shared_n+p], raw[:shared_n], qk[:step+1, -raw_size:]))
            n = len(raw_ref)
            phases = rotary(raw_ref, torch.arange(n,device=device)[None,None])
            grouped = raw_ref[:n//4*4].view(-1,4,raw_size).float().mean(1).to(dtype)
            keys = apply_rotary_pos_emb(indexer.k_layernorm(grouped)[None,None],
                                       cos=phases[0][:,:n//4*4:4], sin=phases[1][:,:n//4*4:4])[0,0]
            query = apply_rotary_pos_emb(iq[step][None,:,None], cos=phases[0][:,-1:], sin=phases[1][:,-1:])[0,:,0]
            reference = (query.float() @ keys.float().T).relu().sum(0) / raw_size**.5
            # A change of RoPE origin introduces BF16 rounding. Compare every score;
            # assess near-cutoff swaps in score units, measured independently here.
            torch.testing.assert_close(actual_scores, reference, rtol=.025, atol=.007 * reference.abs().max().item())
            if hasattr(indexer, "block_topk"):
                class Keys:
                    def update_indexer(self, new_keys, layer_idx):
                        return raw_ref[None]
                mask = torch.zeros(1,1,1,n,device=device,dtype=dtype)
                hf_mask = indexer(hidden_queries[None,step:step+1], phases, mask, Keys())
                expected = (hf_mask[0,0,0] == 0).nonzero().flatten()
            else:
                from transformers.models.qwen4_exp.modeling_qwen4_exp import select_compression_indices

                counts = torch.arange(n + 1, device=device)[None]
                hf_indices = select_compression_indices(reference[None, None], counts, indexer.token_budget,
                                                        group_size=indexer.compress_ratio)[0, 0]
                expected = hf_indices[hf_indices >= 0].long().sort().values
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
            if step == 4:
                batch_views.append(view)
                batch_winners.append(actual.clone())
    print(f"learned groups, length={length}: minimum overlap={min(overlap)}/512 over {len(overlap)} rows", flush=True)
    assert torch.equal(pool[shared.slots[3:]], shared_before)
    # Run all four workers together with the same shared block. Compare the result
    # to a separate Torch attention over each oracle-validated logical selection.
    h, d = hf.num_attention_heads, hf.head_dim
    q = torch.randn(4,h,d,device=device,dtype=dtype,generator=gen)
    iq_batch = iq[-1:].expand(4,-1,-1)
    k = torch.randn(len(raw),hf.num_key_value_heads,d,device=device,dtype=dtype,generator=gen)
    v = torch.randn_like(k)
    expected = []
    for w, (view, pos) in enumerate(zip(batch_views,batch_winners,strict=True)):
        view.rows = slice(w,w+1)
        # k contains block-local, pre-rotated keys (their values are arbitrary).
        # The independent query for each block uses its logical offset directly.
        start = 0
        scores, values = [], []
        for seg in view.segments:
            local = pos[(pos >= start) & (pos < start+len(seg.slots))] - start
            read = seg.slots[local]
            cos, sin = rotary(q, (view.positions - start)[None,None])
            qr = apply_rotary_pos_emb(q[w][None,:,None],cos=cos,sin=sin)[0,:,0]
            keys = k[read].repeat_interleave(h//hf.num_key_value_heads, dim=1)
            scores.append(torch.einsum("hd,khd->hk",qr.float(),keys.float()) / d**.5)
            values.append(v[read].repeat_interleave(h//hf.num_key_value_heads,dim=1))
            start += len(seg.slots)
        expected.append(torch.einsum("hk,khd->hd",torch.cat(scores,1).softmax(1),torch.cat(values).float()))
    result = attend_views(indexer,rotary,q,iq_batch,batch_views,[geometry(view,4) for view in batch_views],
                          pool,0,k,v,d**-.5)
    torch.testing.assert_close(result.float(), torch.stack(expected), atol=.003, rtol=.02)
