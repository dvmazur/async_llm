"""Distribute independent recorded rollouts across the GPUs on one machine."""

import asyncio
import multiprocessing as mp
import os
import signal
from multiprocessing.connection import wait

POSITIONS = (0, 16, 32, 64, 128, 256, 512)


def assigned_jobs(counter, start, total, destinations):
    while True:
        with counter.get_lock():
            ticket = counter.value
            if ticket >= total:
                return
            counter.value += 1
        row_offset, position_index = divmod(ticket, len(destinations))
        k, output = destinations[position_index]
        yield start + row_offset, k, output


def worker(device, port, args, indices, counter, total, destinations):
    # Spawn gives us a fresh interpreter. Bind CUDA before importing the engine.
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    from .rollout import run_jobs

    args.distributed_port = port
    print(f"Worker PID {os.getpid()} on GPU {device}, port {port}", flush=True)
    jobs = assigned_jobs(counter, args.start, total, destinations)
    asyncio.run(run_jobs(args, indices, jobs))


def collect(args, indices, devices):
    positions = POSITIONS if args.k_steps is None else (args.k_steps,)
    if args.budget <= max(positions):
        raise ValueError(f"--budget must be greater than the last steering position {max(positions)}")
    end = len(indices) if args.end is None else args.end
    total = (end - args.start) * len(positions)
    devices = devices[:total]
    if not 1 <= args.distributed_port <= 65536 - len(devices):
        raise ValueError("The per-worker distributed ports must lie within 1..65535")

    args.output.mkdir(parents=True, exist_ok=False)
    destinations = []
    for k in positions:
        path = args.output
        if args.k_steps is None:
            path = path / f"k_{k}"
            path.mkdir()
        destinations.append((k, path))

    ctx = mp.get_context("spawn")
    counter = ctx.Value("q", 0)
    processes = {}
    try:
        for rank, device in enumerate(devices):
            proc = ctx.Process(
                target=worker,
                args=(device, args.distributed_port + rank, args, indices, counter, total, destinations),
                name=f"rollout-gpu-{device}",
            )
            proc.start()
            processes[proc.sentinel] = proc
        while processes:
            for sentinel in wait(processes):
                proc = processes.pop(sentinel)
                proc.join()
                if proc.exitcode:
                    raise RuntimeError(f"{proc.name} exited with status {proc.exitcode}")
    finally:
        for proc in processes.values():
            if proc.is_alive():
                proc.terminate()
        for proc in processes.values():
            proc.join()


def main():
    from .rollout import arguments, sample_ids

    args = arguments(default_k_steps=None)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    devices = [value.strip() for value in visible.split(",")]
    if args.prepare_only and visible == "":
        devices = [""]
    elif not all(devices) or "-1" in devices or len(set(devices)) != len(devices):
        raise SystemExit("CUDA_VISIBLE_DEVICES must contain a list of distinct GPU identifiers")

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    collect(args, sample_ids(args), devices)


if __name__ == "__main__":
    main()
