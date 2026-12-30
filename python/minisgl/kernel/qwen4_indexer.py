from functools import cache
from pathlib import Path

import torch

from .utils import load_jit


@cache
def _module():
    import flashinfer

    include = Path(flashinfer.__file__).parent / "data/cutlass/include"
    return load_jit("qsa_group_gemm", cuda_files=["qsa_group_gemm.cu"],
                    cuda_wrappers=[("score", "score")],
                    extra_include_paths=[str(include)])


def score_windows(q, keys, jobs, first, groups):
    rows, _, heads, dim = q.shape
    out = q.new_empty((rows, heads, groups))
    if q.is_cuda:
        tmp = jobs.new_empty((len(jobs), 7), dtype=torch.long)
        blocks = 2 * torch.cuda.get_device_properties(q.device).multi_processor_count
        _module().score(q.transpose(0, 1).contiguous(), keys, jobs, out, tmp, first, blocks)
    else:
        for reader, seg, row, n, start, width in jobs.tolist():
            start_row = max(row, first) - first
            stop_row = min(row + n - first, rows)
            if width and start_row < stop_row:
                k = keys[reader * groups + start:reader * groups + start + width]
                out[start_row:stop_row, :, start:start+width] = q[start_row:stop_row, seg] @ k.T
    return out.relu_().sum(1)


def gather_keys(windows, slots, ratio, scratch):
    if not windows.is_cuda:
        ends = slots[:, ratio - 1 : : ratio].flatten()
        return windows[torch.nn.functional.pad(ends, (0, scratch))].float()
    from .triton.qwen4_gather import gather

    return gather(windows, slots, ratio, scratch)
