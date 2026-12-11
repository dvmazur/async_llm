"""Two-rank correctness for optional symmetric buffers and graph replay."""

import multiprocessing as mp
import os
import time
import traceback
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


def _check_collectives(comm, rank, dtype, count, stream):
    pattern = torch.arange(count, device="cuda", dtype=dtype).remainder_(8)
    empty = torch.empty(0, device="cuda", dtype=dtype)
    reduced = torch.empty_like(pattern)
    source = torch.empty_like(pattern)
    gathered = torch.empty(count * 2, device="cuda", dtype=dtype)

    def collectives():
        # An empty reduction must not prevent the following real collective.
        comm.all_reduce(empty, "sum")
        comm.all_reduce(reduced, "sum")
        comm.all_gather(gathered, source)

    graph = None
    for captured in (False, True):
        if captured:
            # The eager checks warm up these exact tensors and collective paths.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                collectives()
        for offset in (0, 3):
            reduced.copy_(pattern + rank + 1 + offset)
            source.copy_(pattern + rank + 1 + offset)
            if captured:
                graph.replay()
            else:
                collectives()
            stream.synchronize()
            label = f"rank={rank}, dtype={dtype}, count={count}, graph={captured}"
            torch.testing.assert_close(
                reduced, pattern * 2 + 3 + offset * 2, rtol=0, atol=0, msg=label
            )
            torch.testing.assert_close(
                gathered,
                torch.cat((pattern + 1 + offset, pattern + 2 + offset)),
                rtol=0,
                atol=0,
                msg=label,
            )


def _worker(rank, device, mode, rendezvous, error_path):
    # Spawn imports Torch but must not initialize CUDA before this assignment.
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ["MINISGL_PYNCCL_MAX_BUFFER_SIZE"] = "0" if mode == "env_zero" else "256"
    try:
        from minisgl.kernel import init_pynccl

        assert torch.cuda.device_count() == 1, "Each worker must see only its assigned GPU"
        torch.cuda.set_device(0)
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=60),
        )
        options = {} if mode == "default" else {"max_size_bytes": 256}
        comm = init_pynccl(tp_rank=rank, tp_size=2, tp_cpu_group=dist.group.WORLD, **options)
        assert bool(comm.get_buffer()) == (mode == "positive")
        for dtype in (torch.float16, torch.bfloat16):
            # Both dtypes use two bytes: below, exactly at, and above 256 bytes.
            for count in (32, 128, 256):
                _check_collectives(comm, rank, dtype, count, stream)
        del comm
    except BaseException:
        Path(error_path).write_text(traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["default", "env_zero", "positive"])
def test_two_rank_collectives_with_optional_buffer(tmp_path, mode):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [value.strip() for value in visible.split(",")] if visible else ["0", "1"]
    context = mp.get_context("spawn")
    errors = [tmp_path / f"rank-{rank}.error" for rank in range(2)]
    workers = [
        context.Process(
            target=_worker,
            args=(rank, devices[rank], mode, f"file://{tmp_path / 'rendezvous'}", errors[rank]),
        )
        for rank in range(2)
    ]
    deadline = time.monotonic() + 300
    try:
        for worker in workers:
            worker.start()
        while True:
            failures = [path.read_text() for path in errors if path.exists()]
            codes = [worker.exitcode for worker in workers]
            if failures or any(code not in (None, 0) for code in codes):
                pytest.fail(f"PyNCCL workers exited {codes}\n" + "\n".join(failures))
            if all(code == 0 for code in codes):
                break
            if time.monotonic() >= deadline:
                pytest.fail(f"PyNCCL workers timed out after 300 seconds; exit codes: {codes}")
            for worker in workers:
                worker.join(timeout=0.1)
    finally:
        for worker in workers:
            if worker.pid is not None and worker.is_alive():
                worker.terminate()
        cleanup_deadline = time.monotonic() + 5
        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=max(0, cleanup_deadline - time.monotonic()))
        for worker in workers:
            if worker.pid is not None and worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
