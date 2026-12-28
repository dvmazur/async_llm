# Image-steering SFT

Standalone training code from the 2026-12-11 Qwen3.5-9B/4B handoff package.
It uses the repository's replay and loss with its existing PyTorch training loop.
The accompanying Parquet rollout change stores image references in recorded traces
and reconstructs pixels during training. HF Trainer and Nirvana runners are unchanged.

## Inputs and environment

Use a Linux CUDA environment for this repository, with the examples installed:

```bash
uv sync --extra training
uv pip install -e './scripts[image-steering]' 'transformers==5.14.1'
export PYTHON="$PWD/.venv/bin/python"
export DATASET=/path/to/sharded_vqa.parquet
export MODEL_PATH=/path/to/teacher_processor
```

`MODEL_PATH` contains the Qwen3.8-27B tokenizer and image processor, not its weights.
`DATASET` overrides the old machine's Parquet path; replay checks file and pixel hashes.
Students are loaded from the pinned Hugging Face snapshots in `common.py` (or their
existing HF cache). The supplied catalog and fixed50 IDs belong to the pinned
Sharded VQA dataset; this is a task-specific experiment, not a generic dataset loader.

Bring `data/train_manifest.json`, its trace files and the Parquet separately from
the existing handoff archive. These large assets and model weights are not in Git.
Keep the manifest's relative paths intact. The supplied experiment has 1624 successful
traces from 434 tasks, excludes all fixed50 IDs, and uses K=0 only for evaluation.

## Train on an existing manifest

Run from the repository root. Set `CUDA_VISIBLE_DEVICES` to one allocated GPU.
Use `--size 9B` or `--size 4B`, with a separate output directory for each.

```bash
bash steering_sft/run.sh train \
  --manifest /path/to/data/train_manifest.json --size 9B \
  --teacher-tokenizer "$MODEL_PATH" --out training_runs/steering-9b \
  --gdn-read-backend triton --gdn-read-mode factorized \
  --attention-backend auto --gpu-memory-fraction 0.9 --activation-offload \
  --stop-after-steps 1
```

This executes and saves a real update. Continue with the same command and output,
omitting `--stop-after-steps 1`. Repeating that command resumes `resume.pt`.
Do not change the manifest or training settings when resuming.

Defaults preserve the experiment: one seeded pass, equal weight per trace,
BF16 base weights, FP32 language-only LoRA (rank 16, alpha 32), frozen vision,
AdamW LR 1e-4, accumulation 4 and seed 42. There is no balancing by K when consuming
the all-successful manifest. The 1624-trace run performs 406 updates.

Outputs: `resume.pt` (adapters, optimizer and cursor, saved every five updates),
`metrics.jsonl`, and `model/` (merged HF weights, processor and `sft_run.json`).
Keep outputs on persistent storage. Full 9B/4B CUDA training and memory usage on
long traces must be checked on the target server; this is not a Nirvana integration.

## Optional preparation and evaluation

Use the original scorer in an isolated directory for these commands:

```bash
export SCORER_LIB="$PWD/.steering-scorer"
uv pip install --python "$PYTHON" --target "$SCORER_LIB" \
  'math-verify==0.8.0' 'antlr4-python3-runtime==4.13.2'
bash steering_sft/run.sh prepare --traces /path/to/teacher_rollouts \
  --all-successful --out /path/to/new_manifest.json
bash steering_sft/run.sh evaluate --dataset "$DATASET" --size 9B \
  --out training_runs/steering-9b-base
bash steering_sft/run.sh evaluate --dataset "$DATASET" --size 9B \
  --checkpoint training_runs/steering-9b/model --out training_runs/steering-9b-eval
```

Without `--all-successful`, preparation balances K groups. Newly prepared manifests
use source paths; keep those files available or package them before moving machines.
Evaluation uses fixed50 across K=0,16,32,64,128,256,512, with separate output directories
for base and SFT. Set `--kv-tokens` and `--port` for the allocated evaluation runtime.

## Optional PAUSE collection and evaluation

Use this checkout for both `steering_sft/` and `scripts/`. They share the generator in
`scripts/minisgl_examples/training/image_steering/rollout.py`. The original protocol,
scorer and 16,384-token total limit per stream remain the defaults. Existing evaluation
directories can be resumed with their original settings.

The following example collects one K on a single allocated GPU. Set `DATASET`,
`PYTHON` and `SCORER_LIB` as above. `collect` resolves the pinned **Qwen3.8-27B
weights** from the Hub cache or downloads the snapshot. An explicit `--model-name`
must point to that Hugging Face snapshot. The processor alone suffices for
`--prepare-only`, which checks inputs on CPU and writes no traces.

```bash
bash steering_sft/run.sh collect --pause --dataset "$DATASET" --k-steps 512 \
  --output training_runs/pause-teacher/k_512

bash steering_sft/run.sh prepare --pause --all-successful --positions 512 \
  --traces training_runs/pause-teacher --out training_runs/pause-train.json

bash steering_sft/run.sh evaluate --pause --dataset "$DATASET" --size 9B \
  --checkpoint training_runs/steering-9b/model --positions 128 512 \
  --out training_runs/pause-eval-9b
```

* `collect` skips fixed50 and keeps the original Parquet index for seeding.
  By default all 463 training IDs are considered. Use `--start` and `--end`
  for disjoint half-open Parquet row ranges. Give each job a new output directory
  and its own `--distributed-port`. Preparation scans subdirectories recursively.
* `prepare --pause` selects PAUSE traces with a correct new answer and a natural
  EOS or a verified `post_box` stop. Budget stops are excluded. With
  `--all-successful --positions`, list the positive K values to include. Without
  `--positions`, preparation expects all six positive K values as before.
  Keep the source traces available and pass the manifest to the existing
  `train` command. The training loop and loss are unchanged.
* Omit `--checkpoint` to evaluate the base model. Use separate `--out` directories
  for PAUSE and standard evaluation. The run metadata prevents mixing cached answers.

K counts Thinker tokens. If Writer completes a nonempty `\boxed{...}` or samples
EOS before the correction, only Writer waits. An intercepted EOS is excluded from
the output, the cache and the training targets. At K the image block is replaced,
both text histories are retained, and a waiting Writer gets an immediate reminder.
After resuming, the first new complete box ends generation. A Writer that never
paused keeps the usual deferred reminder and EOS behavior. K=0 starts with the
corrected image. K=-1 is incompatible with PAUSE.

With `--pause`, the default `--budget` is 8,192 additional tokens per stream after
the correction. Evaluation counts only the last complete nonempty box decoded
entirely from post-correction Writer tokens. Missing or boundary-spanning answers
score zero. `summary.json` includes `paused`, `answered_after` and `post_box`
counts for each K. Traces use Parquet image references and record the switch
offset, pause reason, reminder, resumption and stop reason.
