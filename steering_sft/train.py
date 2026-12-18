"""One reproducible LoRA-SFT epoch, with trace replay and resumable optimizer state."""

import fcntl
import json
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from common import digest
from prepare import read_trace
from training_setup import replay_options, setup_training, training_parser, validate_training_args


def train(args):
    import torch
    from lora import merge
    from minisgl.training import Trace
    from minisgl_examples.training.loss import compute_supervised_loss

    run = setup_training(args)
    records, model, processor = run.records, run.model, run.processor
    params, optimizer, config = run.params, run.optimizer, run.config
    state_path = args.out / "resume.pt"
    pos = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config or set(state["adapters"]) != set(params):
            raise ValueError("Output directory belongs to another training configuration")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(state["adapters"][name])
        optimizer.load_state_dict(state["optimizer"])
        pos = state["next"]
        del state
    if (args.out / "model").exists():
        if pos != len(records) or not state_path.exists():
            raise ValueError("Unexpected existing model without matching completed state")
        print(f"Already complete: {args.out / 'model'}")
        return
    model.train()
    steps = 0
    while pos < len(records):
        group = records[pos : pos + args.accum]
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for record in group:
            data = (args.manifest.parent / record["path"]).read_bytes()
            if digest(data) != record["sha256"]:
                raise ValueError(f"Frozen source changed: {record['path']}")
            row = read_trace(data)
            del data
            trace = Trace.from_dict(row.pop("trace")).to("cuda", **replay_options(args))
            targets = torch.tensor(row.pop("targets"), dtype=torch.long, device="cuda")
            del row
            if len(targets) != trace.num_tokens or int(targets.ne(-100).sum()) != record["tokens"]:
                raise ValueError("Manifest and replay targets disagree")
            offload = (
                torch.autograd.graph.save_on_cpu(pin_memory=False)
                if args.activation_offload
                else nullcontext()
            )
            with offload:
                loss = (
                    compute_supervised_loss(model, trace, targets, args.logit_chunk)
                    / record["tokens"]
                )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite replay loss")
            (loss / len(group)).backward()
            losses.append(loss.item())
            del trace, targets, loss
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        if steps == 0 and pos == 0 and norm.item() == 0:
            raise RuntimeError("No adapter gradient reached the first update")
        optimizer.step()
        torch.cuda.synchronize()
        pos += len(group)
        steps += 1
        metrics = {
            "next_trace": pos,
            "optimizer_step": (pos + args.accum - 1) // args.accum,
            "trace_ids": [r["id"] for r in group],
            "positions": [r["k"] for r in group],
            "per_trace_nll": losses,
            "mean_trace_nll": sum(losses) / len(losses),
            "gradient_norm_before_clip": norm.item(),
            "step_seconds": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        with (args.out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(metrics) + "\n")
        print(
            f"{pos}/{len(records)} traces | per-trace NLL {[round(x, 5) for x in losses]} "
            f"| gradient norm {norm.item():.4f}",
            flush=True,
        )
        if steps % args.save_every == 0 or pos == len(records) or steps == args.stop_after_steps:
            tmp = state_path.with_suffix(".tmp")
            torch.save(
                {
                    "config": config,
                    "next": pos,
                    "adapters": {k: p.detach().cpu() for k, p in params.items()},
                    "optimizer": optimizer.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, state_path)
        if steps == args.stop_after_steps and pos < len(records):
            print("Smoke step saved. Run again without --stop-after-steps to continue.")
            return
    model.eval()
    merge(model)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        dest = Path(temp) / "model"
        model.cpu().save_pretrained(dest)
        processor.save_pretrained(dest)
        (dest / "sft_run.json").write_text(json.dumps(config, indent=2))
        dest.rename(args.out / "model")
    print(f"Exported {args.out / 'model'}", flush=True)


def main():
    parser = training_parser(__doc__)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument(
        "--activation-offload", action="store_true", help="Store saved activations in CPU RAM"
    )
    args = parser.parse_args()
    validate_training_args(parser, args)
    if args.save_every < 1 or (args.stop_after_steps is not None and args.stop_after_steps < 1):
        parser.error("Save interval and step count must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
