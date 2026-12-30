# Parallel thinking

Alice and Bob solve a problem through shared cache blocks. Completed steps are
published to their common history; each worker then clears its private block.
An HF student learns the recorded targets and generates its own solution.
Use the [shared setup and Python API](../README.md).

```bash
uv run --no-sync python -m minisgl_examples.training.parallel_thinking run \
  --teacher Qwen/Qwen3-4B --student Qwen/Qwen3-1.7B \
  --output training_runs/parallel-thinking
```

Add `--mode no-barrier --bob-delay 0.05 --delay-every 2` for independent workers,
or `--trace path/to/trace.json` to reuse a saved teacher example. The recorded
prompt is reused for student generation. Output paths must be new.

Run individual stages:

```bash
uv run --no-sync python -m minisgl_examples.training.parallel_thinking record \
  Qwen/Qwen3-4B training_runs/teacher
uv run --no-sync python -m minisgl_examples.training.parallel_thinking train \
  training_runs/teacher/trace.json Qwen/Qwen3-1.7B training_runs/checkpoint
uv run --no-sync python -m minisgl_examples.training.parallel_thinking verify \
  training_runs/teacher/trace.json training_runs/checkpoint training_runs/reloaded.json
```

Defaults: 384 tokens per worker, 64 answer tokens, up to 80 optimizer steps, and
learning rate `3e-5`. For a short execution check, add `--max-steps 4 --answer-steps 2
--steps 1 --no-cuda-graphs` to `run`. Use each command's `--help` for resource controls.

Teacher and student tokenizers must agree. BF16 forward/backward runs on the
accelerator; BF16 master weights and AdamW state stay on CPU. Checkpoint reload
must reproduce selected replay logits exactly. `report.json` contains the teacher
trajectory, training metrics and independent student output. Inspect answer quality
before accepting a trajectory as supervision.

The notebooks retain the original experiments: `train_small_model.ipynb` uses
synchronized workers; `no_barrier.ipynb` compares normal and delayed Bob. Select
the project environment as their kernel. Both call the same Python functions.

`demo.py` contains the workflow and CLI; `rollout.py` contains the cache schedule
and prompts.

## Native Hogwild collection and HF replay SFT

The `hogwild` command follows the [native worker protocol](https://github.com/w33rew/AsyncLLM-Verl/blob/bdca440064b0d40df25f9972023be24474099af4/async_llm/scripts/minisgl_examples/training/parallel_thinking/native_workers.py).
It uses the tokenizer's thinking template, two synchronized workers and a shared
KV history. Each worker reads the other's unfinished text. A completed paragraph
moves into the shared block after its separator has been decoded. The first
worker to reach EOS supplies its last finite numeric boxed answer. If no such
answer is available, a greedy finisher reads both streams.

From the repository root, with the training environment and scripts installed,
run this short FP16 collection on a single Turing GPU:

```bash
export CUDA_VISIBLE_DEVICES=0
out=training_runs/hogwild_smoke
python -m minisgl_examples.training.parallel_thinking hogwild \
  --model Qwen/Qwen3.5-0.8B --problem 'What is 17 + 25?' \
  --max-steps 64 --answer-steps 16 --temperature 0.7 --top-p 0.8 --top-k 20 \
  --seed 7 --precision float16 --max-seq-len 1024 --no-cuda-graphs \
  --output "$out/record"

python -m minisgl_examples.training.sft_hf train \
  --data "$out/record/traces" --output "$out/sft/checkpoint" \
  --steps 3 --gradient-accumulation-steps 1 --fast --lora --lora-rank 4 \
  --gdn-read-backend triton --replay-attention-backend torch_optimized
```

For multiple problems replace `--problem` with `--problems tasks.jsonl`, one
`{"problem": "What is 17 + 25?"}` object per line. Each problem runs on the same
engine with seed `seed + index`. A matching restart skips completed files.
Use a fresh output directory when changing the inputs or decoding configuration.

Default budgets are 1024 rounds (up to 1024 tokens **per worker**) and 256
finisher tokens. Greedy decoding is the default and can yield identical streams.
The example uses sampling to let the workers diverge. Choose a context large
enough for the prompt, both streams and the answer reserve. BF16 is the default
inference dtype on the CLI. Use a tokenizer with `<think>` and `</think>`.

Each `traces/hogwild-*.json` contains one replayable Trace, row-aligned targets,
log probabilities and Hogwild metadata. The two initial decisions use separate
prefill rows for supervision. SFT learns sampled tokens from both workers and
the optional finisher. It consumes **all** supplied traces, including wrong or
unfinished answers. Select successful traces separately for distillation.
The student defaults to the recorded model. Pass `--model` for another student
with compatible token IDs. Omit `--lora --lora-rank 4` for full SFT.
