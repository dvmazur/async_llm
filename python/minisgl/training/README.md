# Training from AsyncLLM traces

Record asynchronous inference and replay it as a differentiable forward pass.
Supports dense text **Qwen3** and text/image **Qwen3.5** using Hugging Face layers
with live AsyncLLM weights or an HF model. The inference engine is unchanged.

## Pipeline

1. **Record.** Run agents inside `with RecordedAsyncLLM(llm) as recorded_llm`
   and retrieve their history with `recorded_llm.get_trace()`.
   Each input token records its ID, scheduled step, prefill/decode kind, block
   position, and ordered view with visible lengths. Copy/merge operations store
   compact snapshot references; clearing starts a new live block version while
   old snapshots retain their gradients. Numeric KV/GDN states are never saved.
2. **Replay.** `replay_trace(model, trace)` compiles the history into shared block
   spans and indices cached on the trace. Full attention reconstructs visibility
   and block-relative RoPE, with one softmax over each complete view. Prefill
   prefixes, concurrent decodes, reordered/repeated blocks, copies, merges, and
   clears retain their semantics. Qwen3.5 GDN rebuilds differentiable affine
   summaries `(A, B)` from current activations, composes them in view order, and
   reconstructs convolution history from source indices. Cached plans contain
   metadata only.
3. **Train.** Choose your own loss and optimizer, then call `loss.backward()`.
   Targets belong to original trace rows; a global next-token shift is incorrect
   for interleaved workers. Saving datasets, evaluating, and checkpointing remain
   application responsibilities. The [training examples](../../../scripts/minisgl_examples/training/README.md)
   provide collection and training workflows, including a chunked supervised loss.

Image requests retain pixels, grids, token types, and three-axis positions in the
same trace format. Replay re-encodes saved pixels through the Qwen3.5 vision tower,
so it receives gradients. Image embeddings are recomputed, never stored in traces.
Cache visibility still uses token counts, while rotary coordinates use
image-aware spans, including copied/merged blocks. Use the full HF conditional
generation model for pixel traces so the vision tower is present during replay.

Use `replay_trace(model, trace)` for decoder hidden states without the vocabulary
projection. Set `hidden_only=False` to return logits; use `logits.softmax(-1)` for
probabilities. `model` can be an `AsyncLLM` or a compatible HF model. Optional
`rows` accepts a list/tuple of integers or a one-dimensional integer tensor,
indexing the original trace rows; output follows the requested order, including
duplicates, while retaining the context needed to compute those rows. Pass the
recorded `Trace` directly, or use `trace.to(device, **options)` to choose the
device and replay tuning options.

Traces store request batches in format-v2 JSON. Token-based construction,
format-v1 JSON, and `BlockUpdate.sources` are no longer supported. Record through
`RecordedAsyncLLM` or construct `Trace(batches=...)`; cache mutations use block
`refs`, including `refs=()` for a clear. `trace.tokens` is a derived view for
replay and inspection, not a serialized field.

## Qwen4 QSA layer replay on Hopper

The standalone layer entry point takes the BF16 input of one Hugging Face
Qwen4 `self_attn` after residual mixing. Input and output have shape
`[trace.num_tokens, hidden_size]` in `trace.order`. Full-model `replay_trace`
still supports the model families listed above.

```python
from minisgl.training.attention.qsa import build_qsa_replay_plan
from minisgl.training.attention.qsa_layer import replay_qsa

plan = build_qsa_replay_plan(trace.to(x.device))
y = replay_qsa(
    layer.self_attn, x, plan, rotary.inv_freq,
    mrope_section=getattr(rotary, "mrope_section", None),
    index_backend="cudnn", checkpointing=True,
)
y.backward(dy)
```

The indexer selects complete four-token groups across each ordered view.
The partial final group is always visible. FA4 skips empty tiles and applies
an exact mask to partially selected ones. Each read uses its own rotary
coordinates. The existing LSE merge normalizes all reads jointly and
propagates gradients through their log normalizers. Gradients reach the
input, Q/K/V and output projections, gate and norms. The discrete indexer
is frozen. Checkpointing reuses the selection during recomputation.

The default `cudnn` indexer requires a cuDNN Frontend build exposing
`cudnn.QSA.selection.qsa_select_forward`. Many short reads are packed
as separate documents and share a final top-k per query. The `torch`
reference uses FP32 query rotation and scoring. cuDNN rounds the rotated
queries to BF16, which can change the selected groups near the cutoff.
Pass fixed `groups` (int32 logical IDs, -1 padding) to compare attention
backends on identical selections.

The tested QSA geometry is Hopper SM90, BF16, 16 Q / 2 KV heads of width
256 and zero dropout. Block lists require `flash-attn-4==4.0.0b37`.
Tests used PyTorch 2.13, Triton 3.7, CuTe DSL 4.8 and the upstream
[cuDNN QSA selector](https://github.com/NVIDIA/cudnn-frontend/commit/6796cff7b9f99df932b235c5fa08aea6fe25b371).
The byte mask is chunked to 1 GiB per call. Without checkpointing autograd
retains all chunks until backward. The [microbenchmark](../../../benchmark/offline/bench_qsa_replay.py)
times the indexer, the rest of forward and backward separately after warmup.

## Full attention backends

Select a backend with `trace.to(device, attention_backend=...)`:

- `auto` (default): FA4 for supported FP16/BF16 inputs on Hopper (SM90) or B300 (SM103),
  optimized Torch on other CUDA configurations, and the Torch reference on CPU.
  If FA4's optional dependencies are unavailable, automatic selection uses
  optimized Torch. Runtime errors from the selected backend are propagated.
- `torch`: dense FP32 reference, returning the original V dtype.
- `torch_optimized`: the same precision, sharing K/V preparation and K RoPE
  across query chunks and compiling the CUDA chunk computation with `torch.compile`.
- `fa4`: compiled gather/RoPE preparation, varlen attention, and a differentiable
  LSE merge. Uses native full/causal masks when the complete plan permits them;
  historical views retain the custom mask. Requires matching FP16/BF16 Q/K/V
  activations and head dimensions divisible by 8: 8 through 256 on Hopper,
  or 8 through 128 and 256 on B300.

Explicit selections are preserved: `attention_backend="torch"` always uses the
reference, and `attention_backend="fa4"` reports unsupported inputs or missing
dependencies instead of changing backend. Other CUDA architectures, including
unverified Blackwell capabilities, use optimized Torch in automatic mode.

For B300 with head dimension 256, set `FLASH_ATTENTION_HD256_GENERIC_BWD=1`
for the entire training process, including backward and checkpoint recomputation.
FA4 4.0.0b37's dedicated HD256 backward rejects the LSE gradient needed to merge
replay's partial outputs. This flag selects its generic backward with a 64-row
KV tile and 2CTA; `FA_DISABLE_2CTA=1` is incompatible with that path. The replay
backend reads this flag without changing the process environment. Without it,
`auto` uses optimized Torch for B300 HD256 and explicit `fa4` raises an explanatory
error. Hopper and B300 head dimensions up to 128 do not require this flag.

FA4 4.0.0b37 caches one CUDA architecture for the lifetime of the process. Replay
initializes that cache on the input device and preserves the caller's current
device. If FA4 already selected another architecture, `auto` uses optimized Torch
and explicit `fa4` reports the mismatch. Use separate processes to use FA4 on
different architectures; the cache is never reset while backward graphs may be live.

The default query chunk size is 1024. Override it with
`trace.to(query_chunk_size=...)`; smaller chunks reduce score workspace at the
cost of more launches. Attention checkpointing remains enabled by default and
can be disabled with `attention_checkpointing=False`.

For FA4, install the optional dependencies in the training environment:

```bash
pip install 'flash-attn-4[cu13]==4.0.0b37' \
  'nvidia-cutlass-dsl[cu13]==4.6.2' 'quack-kernels==0.6.4'
```

Compiled attention specializes on prepared trace shapes, so the first
forward/backward for a new shape can be expensive. FA4 and merge kernels also
compile on first use. Compiled regions allow up to 1024 static specializations;
compiler failures and exhausted limits are reported rather than silently
switching to eager. Run backward outside the forward's optional autocast context.
Plans retain metadata only, not activations. See the
[explanation, measurements, and implementation appendix](../../../docs/efficient-attention-for-async-llm-training-task.pdf).

## Record and backpropagate

This text example records a single causal prefill, then backpropagates a
next-token loss. It uses the same live model weights for inference and replay:

```python
import asyncio

import minisgl
import torch
import torch.nn.functional as F


async def main():
    llm = minisgl.AsyncLLM(
        "Qwen/Qwen3-0.6B",
        dtype=torch.bfloat16,
        attention_backend="fi",
        cuda_graph_max_bs=0,
        num_page_override=1024,
        max_seq_len_override=512,
    )
    try:
        ids = llm.tokenizer.encode("The capital of France is Paris.", add_special_tokens=False)
        with minisgl.training.RecordedAsyncLLM(llm) as recorded:
            block = await recorded.create_block()
            await recorded.forward(ids[:-1], write_to=block, return_logits=False)
            await recorded.free_block(block)
        trace = recorded.get_trace()

        # Default replay returns hidden states; request logits for this loss.
        logits = minisgl.training.replay_trace(llm, trace, hidden_only=False)
        targets = torch.tensor(ids[1:], device=logits.device)
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        print("loss:", loss.item())
    finally:
        await llm.close()


asyncio.run(main())
```

Multiple recording scopes can share one engine and still batch their requests:

```python
from minisgl.training import RecordedAsyncLLM, Trace, replay_trace


async def collect_trace(llm) -> Trace:
    with RecordedAsyncLLM(llm) as recorded:
        await run_agent(recorded)
    return recorded.get_trace()


async def train_agents(llm):
    traces = await asyncio.gather(*(collect_trace(llm) for _ in range(5)))
    for trace in traces:
        logits = replay_trace(llm, trace, hidden_only=False)
        compute_loss(logits).backward()
```

Here `run_agent` and `compute_loss` are your application functions.
Each scope records only calls through its wrapper, including
`prefill_block`, `forward`, `async_generate`, and
cache mutations. Unused blocks that are only created and freed are omitted.
Agents in one scope may share blocks; separate scopes must use independent
blocks and record their history from the start. Reading a populated unrecorded
block or using another active scope's block raises an error.
Await all calls and close generation streams before leaving the scope. Exiting
restores the engine after the last recorder and leaves the LLM open; exceptional
exit cancels only that scope's queued requests. Sampled labels and file export
remain application responsibilities. Use `RecordedAsyncLLM` for recording; the
older whole-session `record(llm)` API has been removed.

The AsyncLLM adapter supports unquantized dense models on one rank. It enables
gradients on the current engine weights without reloading a checkpoint. Finish
all inference requests before replay, and free cached blocks before resuming
inference after weight updates. The next-token shift above applies to this
single contiguous prefill; interleaved traces need their recorded row targets.

## Validation and limits

Tests cover regular HF versus replay forward/backward on one block, sequential
references, complex mutations/views, overfitting, checkpointing, and Torch/Triton
parity. Run selected tests without creating coverage artifacts:

```bash
uv run --no-sync pytest -o addopts='' tests/training
```

CUDA cases are skipped when CUDA is unavailable. Numerical parity uses tolerances
because replay changes reduction order.

Supported configurations require default RoPE, zero attention dropout, full
attention (no sliding windows), and SiLU GDN convolution. Video inputs, MoE,
externally modified recurrent states, and higher-order GDN gradients are
unsupported.
