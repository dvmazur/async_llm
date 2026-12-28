# Image steering

The four-block evaluator records thinker and writer targets with the suffix probe and image correction protocol from `async_inputs` (8f5c613). By default it loads the pinned `sharded_vqa.parquet` from [MrDarkTesla/sharded_vqa](https://huggingface.co/datasets/MrDarkTesla/sharded_vqa) through the Hugging Face cache. Run it from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m minisgl_examples.training.image_steering.rollout \
  --model-name Qwen/Qwen3.5-4B \
  --start 33 --end 34 --output training_runs/recorded_4b
```

Use a new output directory per run. Each JSON contains both token streams, probe and correction events, the execution trace, targets and raw-model log probabilities. Add `--unrecorded` for the same generator without instrumentation. Compare a reference evaluator JSON with the recorded JSON using `python -m minisgl_examples.training.image_steering.compare_rollouts REFERENCE CANDIDATE`.

For collection, `--dataset` takes priority over `DATASET`, followed by the pinned Hub file. Recorded image requests identify the dataset by its Hub repository, revision, filename and checksum, and select `image_before` or `image_after` by sample ID. During replay, `Trace.from_dict()` uses the collection processor and checks the reconstructed pixel tensor against its recorded SHA-256. For offline replay, set `DATASET` to the local Parquet and `MODEL_PATH` to the processor snapshot. Existing JSON files with embedded pixels still load directly.

Open [image_steering_overfit.ipynb](image_steering_overfit.ipynb) in the project environment
with one visible CUDA GPU. Install the examples with
`uv pip install -e './scripts[notebooks,image-steering]' 'transformers==5.14.1'`.
The notebook collects a Qwen3.5-4B teacher trace, checks replay log probabilities,
fits Qwen3.5-2B on thinker and writer targets and generates with the reloaded student.
Set `IMAGE_STEERING_TRACE` to reuse a recorded teacher JSON whose model snapshot is
accessible locally. Outputs are written to a fresh directory under `training_runs/`.

For the before/after comparison, `IMAGE_STEERING_BASELINE` can point to the base
student's saved rollout. The notebook checks its sample, model, seed, protocol
and generation settings before reuse. The final checkpoint generates a fresh
answer. Teacher log-probability parity and student overfit have independent
pass/fail results in the notebook.

On MathVista 45 (seed 75), both models matched the reference evaluator token for
token. After 20 updates the 2B student fit all 776 teacher targets (loss 0.000075).
Its reloaded checkpoint independently reproduced both streams and answered −3.
Teacher replay exceeded the 0.1-nat log-probability tolerance on 5 of 776 rows.

For standalone LoRA-SFT on saved teacher traces, see
[steering_sft](../../../../../steering_sft/README.md).

The optional `--pause` flag for recorded and unrecorded rollouts keeps Thinker
running when Writer finishes early. For pinned teacher collection, training
manifests and fixed50 evaluation, use the [PAUSE commands](../../../../../steering_sft/README.md#optional-pause-collection-and-evaluation)
in the handoff package. The low-level rollout command runs the specified row
range verbatim, including any held-out rows.
