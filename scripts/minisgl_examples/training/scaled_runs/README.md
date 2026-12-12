# Scaled PyDL runs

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
