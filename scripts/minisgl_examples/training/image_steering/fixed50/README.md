# Fixed50 evaluation

The evaluator uses the [original ordered 50 IDs](fixed_subset_50.json) from
dvmazur's source-balanced fixed50 split. The generator checks the SHA-256 of
the 513-row Parquet and sets each sample's seed to 42 plus its original row
index. The dataset and pinned Qwen3.5 baseline weights resolve through Hugging
Face. Pass `--dataset /path/to/sharded_vqa.parquet` to reuse a local Parquet.

From the repository root on a CUDA host, in the project environment:

```bash
uv sync --frozen --extra dev
source .venv/bin/activate
uv pip install -e './scripts[fixed50]'
pkg=minisgl_examples.training.image_steering.fixed50
```

Each evaluation process uses one GPU. Set `CUDA_VISIBLE_DEVICES` to the
allocated device. For concurrent processes use distinct output directories
and `--port` values. The default KV capacity is 40,960 tokens (640 pages on
B300, 40,960 pages on H100). Use `--kv-pages` to override the page count.

## Compare baseline and SFT

The [evaluator](evaluate.py) generates a fresh writer answer for each task
and each of the seven positions (0, 16, 32, 64, 128, 256, 512). One complete
evaluation produces 350 JSON files in `k_<position>/`, plus `run.json` and
`summary.json`. Per-task files include the generated text, tokens and steering
events. The evaluator runs with trace recording disabled. Repeating a command
fills in missing pairs.

```bash
python -m "$pkg.evaluate" --size 2B --out training_runs/fixed50/2B/base
python -m "$pkg.evaluate" --size 2B --checkpoint /path/to/2B/model \
  --out training_runs/fixed50/2B/sft
```

For 4B, use `--size 4B` with the corresponding checkpoint and output paths.
`--checkpoint` takes the merged model directory containing `sft_run.json`.
The [original scorer](upstream_score.py) extracts the writer's last
`\boxed{...}` and compares it with `answer_after`. All completed tasks
contribute to `accuracy_after`, including those that ended before image
replacement. `delivered` and `delivered_correct_after` count tasks where
the corrected image was available. At `k=0` it is available from the start.
