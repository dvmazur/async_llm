"""Prepare configured datasets and launch checkpointed LoRA on all assigned GPUs."""

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

from minisgl_examples.training.scaled_runs import asyncllm_run as run
from minisgl_examples.training.scaled_runs.sft_data import prepare, save


def train():
    # The existing data edges convey the evaluation-only mode between machines.
    inputs = Path(os.environ["INPUT_DATA_PATH"])
    for role in ("teacher", "small"):
        metrics = inputs / role / "metrics.json"
        if metrics.is_file() and json.loads(metrics.read_text()).get("sweep_only"):
            print("Skipping training for the existing LoRA bundle", flush=True)
            save(run.state_dir / "sweep-only.json", {"sweep_only": True})
            save(run.output_dir / "metrics.json", {"sweep_only": True})
            return

    from transformers import AutoTokenizer

    config_path = Path(os.environ["SFT_CONFIG"])
    config = json.loads(config_path.read_text())
    tok = AutoTokenizer.from_pretrained(run.model)
    data = Path(run.work_dir) / "training.json"
    out = Path(run.output_dir)
    state = Path(run.state_dir)
    selected, manifest = prepare(config, Path(os.environ["INPUT_DATA_PATH"]), data, tok)
    for folder in (out, state):
        save(folder / "split.json", manifest)
    save(out / "selected-train-pairs.json", selected)
    print(
        json.dumps(
            {
                "event": "sft_selection",
                "train_examples": len(selected),
                "eligible": manifest["total_eligible_pairs"],
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    ckpt = state / "checkpoint"
    del tok
    gc.collect()
    import torch

    world = torch.cuda.device_count()
    if world < 1:
        raise RuntimeError("LoRA training requires an assigned GPU")
    checkpoint_dir = ckpt if world == 1 else ckpt.parent / f"trainer-world-{world}"
    rng_files = (
        ["rng_state.pth"] if world == 1 else [f"rng_state_{rank}.pth" for rank in range(world)]
    )
    candidates = sorted(
        checkpoint_dir.glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
        reverse=True,
    )
    latest = next(
        (
            str(path)
            for path in candidates
            if all(
                (path / name).is_file()
                for name in (
                    "trainer_state.json",
                    "optimizer.pt",
                    "scheduler.pt",
                    "adapter_model.safetensors",
                    *rng_files,
                )
            )
        ),
        None,
    )
    entry = Path(__file__).resolve().with_name("train_traces.py")
    launcher = [sys.executable]
    if world > 1:
        launcher += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={world}",
        ]
    accumulation = (8 + world - 1) // world
    print(
        f"SFT world_size={world} accumulation={accumulation} effective_batch={world * accumulation}",
        flush=True,
    )
    env = dict(
        os.environ,
        MATH500_TRAINER_CHECKPOINTS=str(checkpoint_dir),
        SFT_OUTPUT=str(ckpt.resolve()),
        SFT_RESUME_FROM=latest or "",
    )
    print(
        json.dumps(
            {
                "event": "sft_start",
                "gpu_count": world,
                "resume_from": latest,
                "effective_batch": world * accumulation,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    subprocess.run(
        [
            *launcher,
            str(entry),
            "train",
            "--model",
            run.model,
            "--data",
            str(data),
            "--output",
            str(ckpt),
            "--batch-size",
            "1",
            "--gradient-accumulation-steps",
            str(accumulation),
            *config["trainer_args"],
        ],
        cwd=ckpt.parent,
        check=True,
        env=env,
    )
    metrics = json.loads((ckpt.parent / "metrics_hf.json").read_text())
    save(
        out / "metrics.json",
        {
            "train_pairs": len(selected),
            "eligible_pairs": manifest["total_eligible_pairs"],
            "unique_train_problems": len({(source, i) for source, i, k in selected}),
            "world_size": world,
            "effective_batch_size": metrics["effective_batch_size"],
            "steps": metrics["completed_steps"],
            "reload_exact": metrics["reload_exact"],
            "training_loss": metrics["training_loss"],
            "eval_token_accuracy": metrics["final"]["accuracy"],
            "eval_loss": metrics["final"]["loss"],
        },
    )


if __name__ == "__main__":
    train()
