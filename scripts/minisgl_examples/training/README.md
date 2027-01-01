# Training examples

These repository scripts collect trajectories, optimize their recorded targets,
and save standard Hugging Face checkpoints. The library itself exposes recording
and differentiable replay; see the [training API](../../../python/minisgl/training/README.md).

## Trace-to-student demos

[Parallel thinking](parallel_thinking/README.md) trains on Alice/Bob cache sharing;
[distillation](distillation/README.md) trains on an async-thoughts teacher. Both
provide `record`, `train`, `verify`, and `run` commands in `demo.py`, with generation
in `rollout.py`. [Doom Health Gathering](doom_health/README.md) fits a multimodal
student on a recorded game and evaluates its actions in a fresh episode.

After setting up the project environment, install the examples from the repository root:

```bash
uv pip install -e './scripts[notebooks]'
```

Use the same Python interface for fresh examples or saved traces:

```python
from minisgl_examples.training.parallel_thinking import demo
from minisgl_examples.training.process import isolated
from minisgl_examples.training.student import save_example

example = isolated(demo.collect_trace, "Qwen/Qwen3-4B")
save_example(example, "training_runs/teacher.json")
report = isolated(demo.train_student, "Qwen/Qwen3-1.7B", example, "training_runs/checkpoint")
# Pass "training_runs/teacher.json" instead of example to train from disk.
```

Import `distillation.demo` for the other schedule. Its training output directory
contains a `checkpoint/` subdirectory. `student.py` shares HF loading, optimization
and reload checks; `process.isolated` releases model memory between stages.
`RecordedAsyncLLM` records requests and cache views, with sampled targets aligned
to the forward rows that produced them.

## Other tools

- `sft.py`: collect short asynchronous arithmetic traces, or train from saved traces.
- `stress.py`: collect a seeded synthetic workload with complex cache views
  and mutations through `RecordedAsyncLLM` and its scheduler.
- `loss.py`: shared supervised loss and evaluation helpers. They select original
  trace rows and project vocabulary logits in checkpointed chunks.

## Data and checkpoints

The SFT and stress miners write JSON containing a model ID and an `examples` list. Each example
contains a format-v2 `trace`, row-aligned `targets` (`-100` for unsupervised rows),
and `logprobs` (`null` for unsupervised rows). Sampled labels belong to the forward
row whose logits produced them; a global next-token shift misaligns interleaved
workers. The async-thoughts demo exports the same schema.

For both SFT CLIs below, replay checks the recorded target log-probabilities with a
maximum absolute error of `0.1` when the student and mining model are the same.
Each default AdamW update accumulates all examples, normalized by their total
supervised token count. Pixel traces select the full conditional generation model
so the vision tower also receives gradients; checkpoints include its processor
instead of a text-only tokenizer.

Mining uses FP16; both training CLIs use FP32 by default, including the GDN core.
The HF Trainer variant can enable architecture-aware mixed precision with `--fast`:
FP16 on Turing and BF16 on Ampere or newer. The original trainer evaluates every
five updates and stops early when every example has 100% target accuracy and loss
below `0.01`. The HF Trainer variant evaluates according to `--eval-steps` and
always runs `--steps` updates. Both save a standard HF checkpoint and tokenizer to
`--output`.

## Run

Run from the repository root. `uv` manages the environment:

```bash
uv sync --extra dev
uv pip install -e ./scripts
```

### Hugging Face Trainer variant

The side-by-side `sft_hf.py` workflow uses the same trace miner and replay loss,
but delegates optimization, gradient accumulation, evaluation scheduling and
checkpoint state to `transformers.Trainer`. It currently supports one process/GPU.
The original `sft.py` remains available and unchanged.

```bash
uv run --no-sync python -m minisgl_examples.training.sft_hf mine \
  --model Qwen/Qwen3-0.6B --max-tokens 8 \
  --output training_runs/qwen3_sft_hf/trajectories.json

uv run --no-sync python -m minisgl_examples.training.sft_hf train \
  --data training_runs/qwen3_sft_hf/trajectories.json \
  --output training_runs/qwen3_sft_hf/checkpoint \
  --steps 80 --gradient-checkpointing --fast --lora \
  --replay-attention-backend auto --query-chunk-size 1024 --loss-chunk-size 128
```

Trace targets are already aligned with the logits rows that sampled them; the
custom collator and trainer preserve that alignment instead of applying the
usual causal-LM label shift. Batches replay their variable execution graphs
sequentially. By default, one optimizer update accumulates one complete pass over
the trace dataset, matching the original SFT loop while keeping the per-device
batch at one. Set `--gradient-accumulation-steps` explicitly to use a different
number of microbatches per update.

With the same model and default options, the two trainers use the same FP32
weights, summed token loss, AdamW parameter group and gradient clipping. Their
checkpoints are standard Hugging Face checkpoints; the HF variant additionally
saves Trainer state and writes `metrics_hf.json`.

For controlled comparisons, pass the same `--replay-attention-backend`,
`--query-chunk-size`, and `--loss-chunk-size` to both CLIs. The selected replay
settings also apply to initial evaluation, final evaluation, and reload
verification; `metrics_hf.json` records them together with loss chunking and
checkpointing. For example, use `--replay-attention-backend torch
--query-chunk-size 128 --loss-chunk-size 128` on both commands to compare their
optimizer steps with the reference Torch attention implementation.

The CLIs require exactly one visible GPU. Output paths must be new; use a
separate run directory for each experiment's metrics.

Mine short Qwen3 trajectories, then overfit them:

```bash
uv run --no-sync python -m minisgl_examples.training.sft mine \
  --model Qwen/Qwen3-0.6B --max-tokens 8 \
  --output training_runs/qwen3_demo/trajectories.json

uv run --no-sync python -m minisgl_examples.training.sft train \
  --data training_runs/qwen3_demo/trajectories.json \
  --output training_runs/qwen3_demo/checkpoint --steps 80 --gradient-checkpointing
```

For asynchronous arithmetic trajectories with more workers and mutations, add
`--stress` to `sft mine`. For synthetic edge cases through the inference
scheduler, use the separate stress miner; its JSON trains through the same CLI:

```bash
uv run --no-sync python -m minisgl_examples.training.stress \
  --model Qwen/Qwen3.5-0.8B --large-size 16 \
  --output training_runs/qwen35_demo/trajectories.json

uv run --no-sync python -m minisgl_examples.training.sft train \
  --data training_runs/qwen35_demo/trajectories.json \
  --output training_runs/qwen35_demo/checkpoint --steps 80 --gradient-checkpointing
```

These are overfitting experiments: success measures learning the recorded targets,
not answer quality. For a CUDA GDN comparison, train into a fresh output directory
with `--gdn-read-mode factorized --gdn-read-backend triton`.

## Flags and tradeoffs

All commands support `-h` / `--help`. Defaults below are literal CLI defaults.

### `minisgl_examples.training.sft mine`

| Flag | Default | Meaning / tradeoff |
| --- | --- | --- |
| `--model` | `Qwen/Qwen3-0.6B` | HF model ID or local model path. |
| `--output` | `training_runs/qwen3_sft/trajectories.json` | New trajectory JSON file. |
| `--stress` | off | Six asynchronous workers with changing views, prefill extensions, copies, merges and clears; more coverage and cost than the default two-worker examples. |
| `--max-tokens` | `16` | Positive generation limit per worker; longer runs increase trace size and replay cost. |
| `--temperature` | `0.8` | Positive top-20 sampling temperature; higher values increase diversity. |
| `--seed` | `7` | Sampling seed; asynchronous scheduling can still vary. |

### `minisgl_examples.training.stress`

Uses synthetic token inputs and argmax targets. Exercises small/large blocks,
empty/reordered views, concurrent writes, self-copies, source extensions, merges,
clears, and block reuse; prints coverage statistics.

| Flag | Default | Meaning / tradeoff |
| --- | --- | --- |
| `--model` | `Qwen/Qwen3-0.6B` | HF model ID or local model path. |
| `--output` | required | New JSON file in the same format as `sft mine`. |
| `--large-size` | `128` | Seed/extension block size cap, `1..256`; larger values increase context and memory. Copies can produce larger blocks. |
| `--seed` | `7` | Seed for deterministic token inputs and workload layout. |

### `minisgl_examples.training.sft train`

The model comes from the data file. There is no separate training model flag.

| Flag | Default | Meaning / tradeoff |
| --- | --- | --- |
| `--data` | `training_runs/qwen3_sft/trajectories.json` | Mined or synthetic trajectory JSON. |
| `--output` | `training_runs/qwen3_sft/checkpoint` | New HF checkpoint directory; metrics go in its parent. |
| `--steps` | `80` | Positive maximum optimizer updates; early stopping may shorten the run. |
| `--lr` | `3e-5` | Positive AdamW learning rate; larger values may fit faster but destabilize training. |
| `--seed` | `7` | Torch seed. |
| `--gradient-checkpointing` | off | Recompute decoder layers in backward: less activation memory, more compute. |
| `--gdn-checkpoint-every` | `1` | With `--gradient-checkpointing`, checkpoint every N-th GDN layer; `0` checkpoints none while attention layers stay checkpointed. Fewer checkpointed GDN layers: less recompute, more saved activations. |
| `--expandable-segments` / `--no-expandable-segments` | off | Expandable CUDA allocator segments: less fragmentation when many layers keep their activations, e.g. with `--gdn-checkpoint-every 0`. |
| `--attention-checkpointing` / `--no-attention-checkpointing` | on | Recompute full-attention chunks: less saved attention memory, more compute. Independent of layer checkpointing. |
| `--loss-checkpointing` / `--no-loss-checkpointing` | on | Recompute vocabulary projection/loss chunks: less saved logits memory, more compute. Independent of layer checkpointing. |
| `--cache-replay-plans` / `--no-cache-replay-plans` | on | Retain device metadata between forwards: faster repeated replay, memory retained per visited trace. Off rebuilds next forward; layers and backward still share the active plan. |
| `--query-chunk-size` | `1024` | Positive full-attention query rows per chunk. Smaller reduces score workspace but adds gathers/launches; never truncates history. |
| `--replay-attention-backend` | `auto` | `auto`, `torch`, `torch_optimized`, or `fa4`. Auto uses FA4 for supported Hopper FP16/BF16 inputs and optimized Torch for other CUDA inputs. Explicit selections are preserved. |
| `--loss-chunk-size` | `128` | Positive supervised rows per vocabulary projection. Smaller reduces logits workspace but adds overhead. |
| `--gdn-segment-size` | `8` | Positive compact segment bound; `1` disables short-segment compaction. Larger values can save dense summaries but increase local triangular work and reconstruction. |
| `--gdn-read-mode` | `expanded` | `expanded` reads compact segments token by token; `factorized` shortens read paths but adds factor caches and gathers. Speed and peak memory depend on layout. |
| `--gdn-cache-reused` / `--no-gdn-cache-reused` | on | Cache heavily reused dense GDN transforms within each forward: less reconstruction, more memory. Separate from metadata plan caching. |
| `--gdn-read-backend` | `torch` | `torch` or `triton`. Triton fuses CUDA forward reads, reducing launches and intermediate IO; adds first-use JIT cost. Summary construction and backward remain Torch. |
| `--gdn-tape-dtype` | `auto` | `auto`, `float32`, `float16`, or `bfloat16`; explicit `float16` and `bfloat16` need `--gdn-read-backend triton`. Dtype of the GDN core tensors saved for backward. `auto` follows the resolved `--gdn-precision` and is the recommended setting: an FP32 tape for `default`, FP16 for `tf32` and `mixed`, whose TF32 backward masks its rounding, FP16 for `fp16`, and BF16 for `bf16`. With both options at `auto`, precision and tape follow the dtype of the GDN inputs. 16-bit tapes about halve the core tape, which matters when GDN layers keep their activations. The tape does not change the forward or the loss; backward reads rounded copies. `auto` also narrows the chunk inverse, while an explicit `float16` or `bfloat16` keeps it in FP32. With an FP16 tape, a layer call whose saved values exceed the FP16 range keeps an FP32 tape and warns once, and the backward state rescan stays FP32; with a BF16 tape it runs in BF16. |
| `--gdn-precision` | `auto` | `auto`, `default`, `tf32`, `bf16`, `fp16`, or `mixed`; all but `auto` and `default` need `--gdn-read-backend triton`. Precision of the GDN core matrix products, accumulated in FP32. On the Triton backend `auto` follows the dtype of the GDN inputs, that is the model or autocast dtype: `default` for FP32, `bf16` for BF16 (`--fast` on Ampere or newer), and `fp16` for FP16; the Torch backend always computes in FP32. Training prints what `auto` resolves to. `default` keeps FP32-level results (multi-pass TF32 or IEEE products). `tf32`, `bf16`, and `fp16` run every product in one pass. `mixed` keeps the forward and the backward state-gradient read at `default` precision and runs the rest of backward in one-pass TF32: logits and loss match `default` exactly, and gradient error is several times below `tf32`, because forward error is amplified by the layers that follow while backward error is not. Single-pass modes are faster and carry TF32-, BF16-, or FP16-level error. Prefer `tf32` to `bf16`: on H100 `bf16` is barely faster and several times less accurate. `fp16` is experimental and not yet measured; its operands overflow beyond the FP16 range. With a 16-bit tape the `bf16` and `fp16` state rescan runs in TF32. GPUs older than Ampere run every mode with IEEE products. |
| `--gdn-heads-per-pass` | `0` | Nonnegative; nonzero needs `--gdn-read-backend triton`. GDN heads the core replays at a time; `0` replays all heads at once. Each group runs forward without a tape and is recomputed in backward, so the core holds its inputs, its output, and the buffers of one group; the convolution before the core is split the same way. Use it when long traces run out of memory inside a GDN layer. Logits, loss and gradients stay bit-identical; only a group of one head may change the last bit of some gradients. Costs one more core forward per step and more kernel launches; very small groups also leave the GPU underused. A quarter of the value heads is a good start; below that the peak usually sits outside the GDN layer. |

### `minisgl_examples.training.sft_hf train`

This accepts the replay backend, query/loss chunk sizes, replay-plan cache,
attention/loss checkpointing, and GDN replay flags from the original trainer above,
plus the Trainer-specific controls below. `--gradient-checkpointing` checkpoints
all decoder layers through Trainer; the original CLI's selective
`--gdn-checkpoint-every` and allocator `--expandable-segments` controls are not
exposed here. Unlike the original CLI, `--model` may
select a different student model; recorded-logprob parity is then skipped because
the logits are not expected to match the teacher.

| Flag | Default | Meaning / tradeoff |
| --- | --- | --- |
| `--model` | model stored in data | Optional student model ID or local path. |
| `--model-revision` | repository default | Pin a Hugging Face commit or tag for reproducible model and tokenizer downloads. |
| `--batch-size` | `1` | Traces replayed before each backward call. Trace graphs remain variable and are processed sequentially. |
| `--gradient-accumulation-steps` | one dataset pass | Microbatches per optimizer update. The automatic default matches one original-SFT update. |
| `--weight-decay` | `0.01` | AdamW weight decay. |
| `--max-grad-norm` | `1.0` | Gradient clipping norm. |
| `--fast` | off | Use mixed-precision autocast selected by GPU architecture: FP16 on Turing (7.5), BF16 on Ampere or newer; FP32 remains the default. Volta and Pascal are rejected. |
| `--lora` | off | Freeze the base model and train PEFT LoRA adapters for every linear layer. The final checkpoint contains the adapter and its config. |
| `--lora-rank` | `16` | LoRA adapter rank. |
| `--lora-alpha` | `32` | LoRA scaling numerator. |
| `--lora-dropout` | `0.05` | Dropout applied on LoRA branches. |
| `--eval-steps` | `5` | Trainer evaluation interval in optimizer updates. |
| `--eval-size` | all examples | Evaluate a deterministic seeded subset without removing those examples from training. Useful when replay evaluation is expensive. |
| `--save-steps` | `0` | Intermediate checkpoint interval; `0` disables intermediate checkpoints. The final checkpoint is always saved. |
| `--verify-reload` / `--no-verify-reload` | on | Reload the final checkpoint and require identical per-token NLL values. |

The HF variant writes `metrics_hf.json` next to the checkpoint and saves
`trainer_state.json`. Full training saves a complete model; `--lora` saves a PEFT
adapter that reloads on top of the original base model. It currently supports only
one process/GPU; distributed Trainer modes are rejected explicitly.

GDN flags affect only Qwen3.5 linear-attention layers. None of the optional
tradeoffs is a universal speed or memory win; compare on the intended trace.
This example loads FP32 model weights, so its automatic full-attention backend
is optimized Torch. FA4 requires FP16/BF16 activations; the replay API also
supports models loaded in those dtypes. This replay option is independent of the
inference engine's attention backend used while collecting traces.
Full attention can still require quadratic work in visible context. GDN avoids
flattening copied history, but dense summaries, saved read vectors, and deep merge
dependencies still cost memory/time. Chunking and checkpointing do not reduce
model weights or optimizer state.

## Validation and limits

The scripts require one visible GPU. These are single-GPU overfitting harnesses,
with no distributed training or HF CLI resume flag. Success measures learning the
recorded targets, not answer quality. Tests cover mining and data alignment,
chunked loss/gradients, replay options, architecture-aware mixed precision, LoRA,
image model loading, and checkpoint output:

```bash
uv run --no-sync pytest -o addopts='' tests/training
uv run --no-sync pytest -o addopts='' tests/core/test_training_sft.py \
  tests/scripts/test_sft_hf.py
```

The HF suite mirrors the original trainer's validation, multimodal loading,
checkpointing and cache-option tests. It also runs the original optimizer loop
and `TraceSFTTrainer` concurrently from identical weights, then compares their
token-normalized loss and every updated parameter.
