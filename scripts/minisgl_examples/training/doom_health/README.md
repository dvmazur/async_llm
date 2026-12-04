# Doom Health Gathering

A Qwen3.5-4B teacher plays one Health Gathering game. Qwen3.5-0.8B fits the
recorded role tokens and plays from the same seed with its own actions and frames.
The [executed notebook](doom_health_overfit.ipynb) includes teacher and student
trajectories, replay checks, learning curves and a blank-frame control.

Follow the [training setup](../README.md), then install the Doom dependencies
and open the notebook with the project kernel.

```bash
uv pip install -e './scripts[notebooks,doom-health]' 'transformers==5.14.1'
```

Select a GPU with `CUDA_VISIBLE_DEVICES`. The default run uses seed 105, greedy
decoding, a budget of 12 actions and up to 80 AdamW updates at `3e-6` in FP32.
Set `OVERFIT_RUN` to an empty directory for a fresh experiment. The notebook can
also read completed stages from `training_runs/doom_health`. Replay uses PyTorch
attention with query chunks of 64. The allocator budget is 32 GiB. An occupied
GPU requires `DOOM_ALLOW_SHARED_GPU=1` and another 16 GiB of free memory.

To collect and check a teacher trace separately, run from the repository root.

```bash
uv run --no-sync python -m minisgl_examples.training.doom_health collect \
  --model Qwen/Qwen3.5-4B --output training_runs/doom_health/teacher.json
uv run --no-sync python -m minisgl_examples.training.doom_health check \
  --source training_runs/doom_health/teacher.json --dtype float16 \
  --output training_runs/doom_health/teacher_parity.json
```

The [original Health Gathering notebook](https://gist.github.com/timka-byzov/3cc4a875991b897eec6131b14869b49e#file-health_gathering_hdelta-ipynb)
defines the H+Δ protocol. In [agent.py](agent.py), the descriptor and thinker
decode into separate cache blocks. The actor reads their stable prefixes and
chooses an action or `continue`. Each action advances the game by four ticks.
Every three actions recent history Δ is appended to H and cleared.

[rollout.py](rollout.py) runs the game loop. [recording.py](recording.py) aligns
emitted tokens with their forward rows in `RecordedAsyncLLM`. [experiment.py](experiment.py)
checks the trace, trains and reloads the student, and compares its tokens, actions
and game state against the teacher. On the recorded trajectory the student also
reproduces all seven actions with black frames.
