"""Check tiny shared-cache cases against Transformers 5.26 in a separate interpreter."""

import io
import sys

import torch
from transformers.integrations.finegrained_fp8 import FP8Embedding
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf


@torch.inference_mode()
def main():
    kwargs, cases = torch.load(io.BytesIO(sys.stdin.buffer.read()), weights_only=True)
    config = hf.Qwen4ExpTextConfig(**kwargs, attn_implementation="eager")
    rotary = hf.Qwen4ExpTextRotaryEmbedding(config)
    for weights, rows, ids, actual in cases:
        if "ple_embedding.layer_multipliers" in weights:
            module = hf.Qwen4ExpTextPLELayer(config, 0, 0)
            table = module.ple_embedding.ngram_embedding
            module.ple_embedding.ngram_embedding = FP8Embedding(*table.weight.shape)
            module.load_state_dict(weights)
            expected = module(rows[None], ids[None], None)
        else:
            module = hf.Qwen4ExpTextAttention(config, 1).eval()
            module.load_state_dict(weights)
            phases = rotary(rows, ids.T[:, None])
            mask = torch.arange(len(rows) + 1)[None]
            expected, _ = module(rows[None], phases, mask)
        torch.testing.assert_close(actual, expected[0, -len(actual):], atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    main()
