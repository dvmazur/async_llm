import torch
import triton
import triton.language as tl


@triton.jit
def _pack(K, Slots, Output, N, G, D: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    reader, first = tl.program_id(0), tl.program_id(1) * B
    cols = first + tl.arange(0, B)
    dim = tl.arange(0, D)
    slots = tl.load(Slots + reader * N + (cols + 1) * R - 1, cols < G, 0).to(tl.int64)
    keys = tl.load(K + slots[:, None] * D + dim[None, :], (cols < G)[:, None], 0.)
    tl.store(Output + (reader * G + cols[:, None]) * D + dim[None, :], keys, (cols < G)[:, None])


def gather(keys, slots, ratio, scratch):
    groups = slots.size(1) // ratio
    out = keys.new_empty((len(slots) * groups + scratch, keys.size(1)), dtype=torch.float32)
    _pack[(len(slots), triton.cdiv(groups, 32))](
        keys, slots, out, slots.size(1), groups, keys.size(1), ratio, 32)
    return out
