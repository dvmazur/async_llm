"""Generate independent base or fine-tuned answers on the original fixed50."""

import argparse
import asyncio
import fcntl
import json
from pathlib import Path

from common import POSITIONS, REVISIONS, catalog, snapshot_model
from minisgl_examples.training.image_steering import pause
from upstream_score import boxed, equivalent


def summarize(output, fixed, ks, *, use_pause=False):
    summary = {}
    for k in ks:
        files = [output / f"k_{k}" / f"{sid}.json" for sid in fixed]
        stats = dict(
            expected=50,
            completed=0,
            correct_after=0,
            delivered=0,
            delivered_correct_after=0,
            delivered_matches_before=0,
            eos=0,
        )
        if use_pause:
            stats.update(paused=0, answered_after=0, post_box=0)
        for sid, p in zip(fixed, files):
            if not p.exists():
                continue
            r = json.loads(p.read_bytes())
            if r["id"] != sid or r["config"]["k_steps"] != k:
                raise ValueError(f"Unexpected result at {p}")
            lab = r["labels"]
            if use_pause:
                prediction = pause.prediction(r)
                stats["paused"] += any(e["event"] == "writer_paused" for e in r["events"])
                stats["answered_after"] += prediction is not None
                stats["post_box"] += r["stop_reason"] == "post_box"
            else:
                if r["config"].get("pause") or r.get("protocol") == pause.PROTOCOL:
                    raise ValueError(f"Unexpected PAUSE result at {p}")
                prediction = boxed(r["generated_text"])
            ok = equivalent(prediction, lab["answer_after"], lab["choices"])
            delivered = r["final_image"] == "after"
            stats["completed"] += 1
            stats["correct_after"] += ok
            stats["delivered"] += delivered
            stats["delivered_correct_after"] += delivered and ok
            stats["delivered_matches_before"] += delivered and equivalent(
                prediction, lab["answer_before"], lab["choices"]
            )
            stats["eos"] += r["hit_eos"]
        if stats["completed"]:
            stats["accuracy_after"] = stats["correct_after"] / stats["completed"]
        summary[k] = stats
    tmp = output / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(output / "summary.json")
    return summary


def run(args):
    from minisgl_examples.training.image_steering import rollout

    tasks, fixed = catalog()
    if args.checkpoint:
        model = str(args.checkpoint.resolve(strict=True))
        training = json.loads((args.checkpoint / "sft_run.json").read_bytes())
        if training["size"] != args.size or training["revision"] != REVISIONS[args.size]:
            raise ValueError("Student size and checkpoint differ")
    else:
        model = snapshot_model(args.size)
        training = None
    dataset = args.dataset
    if dataset is None:
        from huggingface_hub import hf_hub_download
        from minisgl_examples.training.image_steering.dataset import (
            DATASET_FILE,
            DATASET_REPO,
            DATASET_REVISION,
        )

        dataset = hf_hub_download(
            DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION
        )
    a = rollout.arguments(
        [
            "--dataset",
            str(dataset),
            "--output",
            str(args.out),
            "--model-name",
            model,
            "--kv-tokens",
            str(args.kv_tokens),
            "--distributed-port",
            str(args.port),
            "--unrecorded",
            *(["--pause"] if getattr(args, "pause", False) else []),
        ]
    )
    ids = rollout.sample_ids(a)
    if ids != [t["id"] for t in tasks]:
        raise ValueError("Unexpected Parquet ID order")
    config = dict(
        model=model,
        training=training,
        size=args.size,
        revision=REVISIONS[args.size],
        dataset_sha256=rollout.DATASET_SHA256,
        protocol=pause.PROTOCOL if a.pause else rollout.PROTOCOL,
        seed=a.seed,
        budget=a.budget,
    )
    if a.pause:
        config["pause"] = True
    config_path = args.out / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("Evaluation directory belongs to another model or run")
    else:
        tmp = config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2))
        tmp.replace(config_path)
    for k in args.positions:
        (args.out / f"k_{k}").mkdir(exist_ok=True)
    by_id = {sid: i for i, sid in enumerate(ids)}
    jobs = [
        (by_id[sid], k, args.out / f"k_{k}")
        for sid in fixed
        for k in args.positions
        if not (args.out / f"k_{k}" / f"{sid}.json").exists()
    ]
    if jobs:
        asyncio.run(rollout.run_jobs(a, ids, iter(jobs)))
    completed_ks = [k for k in POSITIONS if (args.out / f"k_{k}").is_dir()]
    summary = summarize(args.out, fixed, completed_ks, use_pause=a.pause)
    print(json.dumps(summary, indent=2))
    if any(summary[k]["completed"] != 50 for k in args.positions):
        raise RuntimeError("Incomplete fixed50 evaluation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=REVISIONS, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--pause", action="store_true", help="Pause early writers and score only complete answers after correction")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=24940)
    p.add_argument("--kv-tokens", type=int, default=40960)
    p.add_argument("--positions", type=int, choices=POSITIONS, nargs="+", default=POSITIONS)
    a = p.parse_args()
    if len(set(a.positions)) != len(a.positions):
        p.error("Duplicate steering position")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)
