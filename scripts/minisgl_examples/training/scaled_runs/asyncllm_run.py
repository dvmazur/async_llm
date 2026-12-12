"""Paths and helpers for the AsyncLLM Nirvana stages.

    from minisgl_examples.training.scaled_runs import asyncllm_run as run

    model = run.model                             # local base model (Qwen3-0.6B)
    run.save_json('metrics.json', {'loss': 0.1})  # data output; metrics.json also goes to json_output
    torch.save(weights, run.state_dir / 'w.pt')   # state output

Outside Nirvana the same names default to ./run/*, so the file also runs locally.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _dir(variable: str, default: str) -> Path:
    path = Path(os.environ.get(variable, default))
    path.mkdir(parents=True, exist_ok=True)
    return path


model: str = os.environ.get("ASYNCLLM_MODEL_DIR", "Qwen/Qwen3-0.6B")  # local path or HF id
output_dir = _dir("ASYNCLLM_OUTPUT_DIR", "run/output")  # -> output `data`
state_dir = _dir("ASYNCLLM_STATE_DIR", "run/state")  # -> output `state` (checkpoints, weights)
input_dir = _dir(
    "ASYNCLLM_INPUT_DIR", "run/input"
)  # optional input `extra_data`; empty if not connected
work_dir = _dir("ASYNCLLM_WORK_DIR", "run/work")  # scratch space, not exported


def save_json(name: str, value) -> Path:
    """Write a JSON report into output_dir (exported as `data`)."""
    path = output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def in_fresh_process(fn, *args, **kwargs):
    """Call a top-level function in a new Python process and return its result.

    Use it for GPU stages that create an engine: all GPU memory is released when the stage returns.
    Arguments and results must be picklable; keep the `if __name__ == '__main__':` guard in the stage script.
    """
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(fn, *args, **kwargs).result()
