"""HF 5.26 indexer oracle in request order, independent of Mini's paged layout."""

import sys

import torch
from transformers import AutoConfig


@torch.inference_mode()
def reference(model, length, weights, raw, hidden_queries):
    config = AutoConfig.from_pretrained(model, local_files_only=True).text_config
    if config.model_type == "qwen4_moe_text":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextQSAIndexer as Indexer,
            Qwen4MoeTextRotaryEmbedding as Rotary,
            apply_rotary_pos_emb,
            select_compression_indices,
        )
    else:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextQSAIndexer as Indexer,
            Qwen4ExpTextRotaryEmbedding as Rotary,
            apply_rotary_pos_emb,
            select_compression_indices,
        )
    layer = next(i for i, kind in enumerate(config.layer_types) if kind != "linear_attention")
    with torch.device("meta"):
        indexer = Indexer(config, layer)
    indexer.load_state_dict(weights, assign=True)
    device = raw.device
    rotary = Rotary(config).to(device)
    size = indexer.index_head_dim
    qk = indexer.index_qk_proj(hidden_queries)
    iq = indexer.q_layernorm(qk[:, :-size].reshape(5, indexer.index_n_heads, size))
    shared_n = length - 4
    scores = {}
    for offset in range(4):
        p = 4 - offset
        for step in range(5):
            seq = torch.cat((raw[shared_n:shared_n+p], raw[:shared_n], qk[:step+1, -size:]))
            n = len(seq)
            counts = torch.arange(n + 1, device=device)[None]
            cos, sin = rotary(seq, counts[None, :, :-1])
            grouped = seq[:n//4*4].view(-1, 4, size).float().mean(1).to(raw.dtype)
            keys = apply_rotary_pos_emb(
                indexer.k_layernorm(grouped)[None, None],
                cos=cos[:, :n//4*4:4], sin=sin[:, :n//4*4:4],
            )[0, 0]
            query = apply_rotary_pos_emb(
                iq[step][None, :, None], cos=cos[:, -1:], sin=sin[:, -1:]
            )[0, :, 0]
            score = (query.float() @ keys.float().T).relu().sum(0) / size**.5
            indices = select_compression_indices(
                score[None, None], counts, indexer.token_budget, group_size=indexer.compress_ratio
            )[0, 0]
            scores[offset, step] = score, indices[indices >= 0].long().sort().values

    return scores


if __name__ == "__main__":
    model, length, inputs, output = sys.argv[1:]
    torch.save(reference(model, int(length), *torch.load(inputs, weights_only=True)), output)
