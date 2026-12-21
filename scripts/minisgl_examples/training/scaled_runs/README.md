# Scaled PyDL runs

This branch defaults to [evaluating existing adapters](#evaluate-existing-qwen35-9b-lora-checkpoints). Set `LORA_SWEEP_ARCHIVE = None` in `math500_eval.py` for the original training workflow below.

The checkout in the PyDL data input named `engine` contains both the inference engine
and these scripts. Pin the checkout to a commit and unpack it under `engine/code`.
The launcher reads the local model from `model` and the Python 3.11 wheel bundle from
`assets/runtime.tar`. Rollout jobs also take the Sharded MATH-500 Arrow file under
`extra_data`.

Each block runs one command. With `runner` set to
`$INPUT_DATA_PATH/engine/code/scripts/minisgl_examples/training/scaled_runs/run_experiment.py`,
the four commands are

```bash
python3.11 "$runner" rollout.py --role teacher --model Qwen/Qwen3.8-27B
python3.11 "$runner" rollout.py --role small --model Qwen/Qwen3.5-4B
python3.11 "$runner" sft.py --model Qwen/Qwen3.5-4B --config "$SOURCE_CODE_PATH/sft_config.json"
python3.11 "$runner" rollout.py --role after --model Qwen/Qwen3.5-4B
```

Connect the baseline data outputs to SFT as `teacher` and `small`. The graph supplies
the editable SFT JSON. Its paired MATH-500 source uses
`minisgl_examples.training.scaled_runs.math_adapter:student_example` to retokenize
traces when vocabularies differ. Connect the SFT state output as `trained` for the
final evaluation. It contains the LoRA checkpoint and the train/test split.

By default, each visible GPU runs an independent rollout replica. Set
`MATH500_TP_SIZE` to a supported divisor of the GPU count to shard each replica.
Workers log their chosen concurrency and per-replica accuracy to stderr. They
resume complete four-problem checkpoint files even if the batch size changes.
SFT launches a training rank per GPU and resumes complete optimizer checkpoints
for the same world size.

## Evaluate existing Qwen3.5-9B LoRA checkpoints

Keep all four nodes and their existing edges, including SFT state to `trained`.
Use the same checkout on every node. In `math500_eval.py` replace the example
path with a file accessible on the **after** worker. Environment variables
such as `$INPUT_DATA_PATH` are expanded there.

```python
LORA_SWEEP_ARCHIVE = "/mnt/lora-sweep.tar"
```

With a path set, teacher and small emit `sweep_only` in their metrics.
SFT reads this marker from its usual inputs and writes a state marker.
These nodes still run the PyDL preflight but skip generation and training.
Only after reads the archive. Keep the existing Arrow file in `extra_data`.
For after set the existing `model` input to the local Qwen3.5-9B snapshot
`c202236235762e1c871ad0ccb60c8ee5ba337b9a` and update its model argument.
The CLI alone does not replace the weights.

```bash
python3.11 "$runner" rollout.py --role after --model Qwen/Qwen3.5-9B
```

The packaged run has 34 adapters. Each uses the existing single-stream greedy
protocol with at most 16384 generated tokens, 500 problems per K and
K = 0, 16, 32, 64, 128, 256, 512. At zero both shards are in the initial prompt.
At positive K the correction goes into the prompt and the output gets a reminder.
Keep the default `after_delivery` EOS policy. The 119000 generations use all
visible GPUs for one adapter at a time. Allow host RAM for the FP32 merge
and local space for the extracted adapters and one merged FP16 model.

The runner defaults to 1440 minutes including 10 minutes for export. Match
`--timeout-minutes` to the block TTL. Preserve `STATE_PATH` on retries with
the same checkout, inputs and settings. Completed adapters are re-exported
and incomplete ones resume from four-problem chunks. Keep the same base weights
when reusing state.

After completion, the standard `scores`, `final_box_scores`, `vocab.sha256`
and `<K>/answers.json` refer to the top checkpoint (first by name in a tie).
The data output contains `ranking.csv`, `metrics.json`, and per-adapter
`checkpoint-NNN/<K>/answers.json`. The ranking uses the number of correct
responses out of 3500. Every complete boxed answer must be correct and there
must be at least one. Mixed responses fail. Final-box accuracy is secondary.
Each `k_*` value is a count out of 500. `best` lists ties once all adapters finish.
`unseen` excludes all 219 training problem IDs. `held_out` covers the 55 IDs
in the original test split at all seven K values. Both are subsets of the full
grid. Selecting a checkpoint on this grid uses it as validation data.
