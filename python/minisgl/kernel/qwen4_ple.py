"""GPU lookup into the pinned, host-resident FP8 n-gram table."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pinned_lookup(addr, ids, output, size: tl.constexpr, dim: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(ids + row).to(tl.int64)
    offsets = tl.arange(0, block)
    base = addr.to(tl.pointer_type(tl.uint8))
    valid = (idx >= 0) & (idx < size) & (offsets < dim)
    bits = tl.load(base + idx * dim + offsets, mask=valid, other=0)
    tl.store(output + row * dim + offsets, bits, mask=offsets < dim)


def lookup(weight: torch.Tensor, ids: torch.Tensor, scale: torch.Tensor):
    size, dim = weight.shape
    rows = torch.empty((*ids.shape, dim), device=ids.device, dtype=torch.uint8)
    _pinned_lookup[(ids.numel(),)](
        weight.data_ptr(), ids.contiguous(), rows, size, dim, triton.next_power_of_2(dim)
    )
    return rows.view(weight.dtype).to(scale.dtype) * scale
