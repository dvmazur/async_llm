"""FA4 replay against one FP32 softmax over each query's selected token occurrences."""

from copy import deepcopy
from typing import cast

import pytest
import torch
from minisgl.training.attention.qsa import build_qsa_replay_plan
from minisgl.training.attention.qsa_indexer import select_qsa_groups
from minisgl.training.mrope import rotate
from minisgl.training.trace import ForwardBatch, ForwardRequest, Trace
from torch import Tensor, nn


def _branch() -> tuple[Trace, list[list[int]], Tensor]:
    """Source row IDs equal token IDs. Write down the views independently of the plan."""
    prompt = ForwardRequest((0, 1, 2), 0, 0, ((0, 0),))
    left = ForwardRequest(tuple(range(3, 13)), 1, 0, ((0, 3), (1, 0)))
    right = ForwardRequest(tuple(range(13, 24)), 2, 0, ((0, 3), (2, 0)))
    decode = ForwardRequest((24,), 3, 0, ((2, 11), (0, 3), (1, 10), (0, 3)))
    trace = Trace(
        batches=[
            ForwardBatch(0, "prefill", (prompt,)),
            ForwardBatch(1, "prefill", (left, right)),
            ForwardBatch(2, "decode", (decode,)),
        ]
    )
    views = [list(range(end)) for end in range(1, 14)]
    views.extend([0, 1, 2, *range(13, end)] for end in range(14, 25))
    views.append([*range(13, 24), 0, 1, 2, *range(3, 13), 0, 1, 2, 24])
    groups = torch.full((len(views), 2), -1, dtype=torch.int32)
    for row, view in enumerate(views):
        complete = len(view) // 4
        if complete:
            groups[row, 0] = complete - 1
        if complete > 1:
            groups[row, 1] = 0
    # Select both occurrences of prompt token 0, skip the entire left branch.
    groups[-1, 1] = 2
    return trace, views, groups


def _positions(view: list[int], groups: list[int]) -> list[int]:
    selected = [4 * group + i for group in groups if group >= 0 for i in range(4)]
    return sorted(selected) + list(range(len(view) // 4 * 4, len(view)))


class _Indexer(nn.Module):
    index_n_heads, index_kv_heads, index_head_dim = 4, 1, 128
    compress_ratio, token_budget = 4, 8

    def __init__(self) -> None:
        super().__init__()
        self.index_qk_proj = nn.Linear(64, 5 * 128, bias=False)
        self.q_layernorm = nn.RMSNorm(128, eps=1e-6)
        self.k_layernorm = nn.RMSNorm(128, eps=1e-6)


def test_indices_preserve_selected_occurrences_and_tail() -> None:
    from minisgl.training.attention.qsa_layer import pack_qsa_indices

    trace, views, groups = _branch()
    plan = build_qsa_replay_plan(trace)
    indices = pack_qsa_indices(groups, plan)
    width = 4 * groups.size(1) + 3
    assert indices.dtype == torch.int32 and indices.shape == (len(plan.flash.q_indices), width)
    for read, row in enumerate(plan.flash.q_indices.tolist()):
        # A repeated token is a distinct softmax occurrence in each read.
        start, end = int(plan.logical_start[read]), int(plan.logical_end[read])
        selected = _positions(views[row], groups[row].tolist())
        positions = [pos for pos in selected if start <= pos < end]
        keys = [pos + int(plan.key_offset[read]) for pos in positions]
        assert indices[read].tolist() == keys + [-1] * (width - len(keys))
        assert plan.flash.k_indices[keys].tolist() == [views[row][pos] for pos in positions]


@pytest.fixture
def hopper() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("QSA replay requires Hopper")
    return torch.device("cuda")


@pytest.fixture
def fa4_hopper(hopper: torch.device) -> torch.device:
    pytest.importorskip("flash_attn.cute")
    return hopper


def _assert_relative(actual: Tensor, expected: Tensor, name: str, limit: float) -> None:
    assert actual.shape == expected.shape
    error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)
    assert error.item() < limit, f"{name} relative L2 error {error.item():.4g} >= {limit}"


def test_fa4_full_partial_and_skipped_tiles(fa4_hopper: torch.device) -> None:
    from minisgl.training.attention.fa4.qsa import sparse_attention_parts

    torch.manual_seed(23)
    q, k, v = (
        torch.randn(n, heads, 256, device=fa4_hopper, dtype=torch.bfloat16, requires_grad=True)
        for n, heads in ((130, 16), (243, 2), (243, 2))
    )
    # One full 128x80 forward tile, an empty middle and a short final tile.
    # The last two queries cross both 80-key forward and 64-key backward boundaries.
    indices = torch.full((130, 83), -1, device=fa4_hopper, dtype=torch.int32)
    indices[:128, :80] = torch.arange(80, device=fa4_hopper)
    indices[128:, :6] = torch.tensor([79, 80, 191, 192, 241, 242], device=fa4_hopper)
    out, lse = sparse_attention_parts(q, k, v, indices, 1 / 16)

    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    visible = torch.zeros((130, 243), device=fa4_hopper, dtype=torch.bool)
    visible[:128, :80] = True
    visible[128:, [79, 80, 191, 192, 241, 242]] = True
    scores = torch.einsum("qghd,kgd->qghk", qr.view(130, 2, 8, 256), kr) / 16
    scores = scores.masked_fill(~visible[:, None, None], -torch.inf)
    expected = torch.einsum("qghk,kgd->qghd", scores.softmax(-1), vr).reshape_as(qr)
    ref_lse = scores.logsumexp(-1).flatten(1).T
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=1e-4)
    _assert_relative(out, expected, "output", 0.01)
    do, dlse = torch.randn_like(out), torch.randn_like(lse)
    observed = torch.autograd.grad((out, lse), (q, k, v), (do, dlse))
    reference = torch.autograd.grad((expected, ref_lse), (qr, kr, vr), (do.float(), dlse))
    for name, a, b in zip(("dQ", "dK", "dV"), observed, reference, strict=True):
        _assert_relative(a, b, name, 0.01)
    assert all(not g[~visible.any(0)].count_nonzero() for g in observed[1:])


class _Layer(nn.Module):
    head_dim = 256
    scaling = head_dim**-0.5

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(64, 16 * 2 * self.head_dim, bias=False)
        self.k_proj = nn.Linear(64, 2 * self.head_dim, bias=False)
        self.v_proj = nn.Linear(64, 2 * self.head_dim, bias=False)
        self.o_proj = nn.Linear(16 * self.head_dim, 64, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)


def _reference(
    layer: _Layer, x: Tensor, views: list[list[int]], groups: Tensor, inv_freq: Tensor
) -> Tensor:
    """Use one global RoPE frame and one softmax, with no packed reads or LSE merge."""
    q, gate = layer.q_proj(x).view(len(x), 16, 2, layer.head_dim).unbind(2)
    q = layer.q_norm(q)
    k = layer.k_norm(layer.k_proj(x).view(len(x), 2, layer.head_dim))
    v = layer.v_proj(x).view_as(k)
    outputs: list[Tensor] = []
    for row, view in enumerate(views):
        selected = _positions(view, groups[row].tolist())
        sources = [view[i] for i in selected]
        # The final decode has an implicit self at the last explicit RoPE position.
        position = len(view) - 1 - int(row == len(views) - 1)
        relative = torch.tensor(selected, device=x.device).clamp_max(position) - position
        keys = rotate(k[sources], relative, inv_freq).repeat_interleave(8, dim=1)
        weights = ((q[row] * keys).sum(-1) * layer.scaling).softmax(0)
        outputs.append((weights[..., None] * v[sources].repeat_interleave(8, dim=1)).sum(0))
    return cast(Tensor, layer.o_proj((torch.stack(outputs) * gate.sigmoid()).flatten(1)))


def test_fa4_replay_layer_forward_and_gradients(fa4_hopper: torch.device) -> None:
    from minisgl.training.attention.qsa_layer import replay_qsa

    torch.manual_seed(31)
    trace, views, groups = _branch()
    plan = build_qsa_replay_plan(trace.to(fa4_hopper))
    layer = _Layer().to(fa4_hopper, dtype=torch.bfloat16)
    x = torch.randn(len(views), 64, device=fa4_hopper, dtype=torch.bfloat16, requires_grad=True)
    inv_freq = 10_000_000 ** (-torch.arange(0, 64, 2, device=fa4_hopper).float() / 64)
    actual = replay_qsa(layer, x, plan, inv_freq, groups=groups.to(fa4_hopper), checkpointing=True)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    ref_layer = deepcopy(layer).float()
    ref_x = x.detach().float().requires_grad_()
    expected = _reference(ref_layer, ref_x, views, groups, inv_freq)
    expected.backward(grad.float())

    _assert_relative(actual, expected, "output", 0.02)
    assert x.grad is not None and ref_x.grad is not None
    _assert_relative(x.grad, ref_x.grad, "dX", 0.025)
    _assert_relative(x.grad[:3], ref_x.grad[:3], "shared prefix dX", 0.025)
    for name, parameter in layer.named_parameters():
        reference = ref_layer.get_parameter(name)
        assert parameter.grad is not None and reference.grad is not None
        _assert_relative(parameter.grad, reference.grad, name, 0.025)


def test_cudnn_indexer_preserves_groups_across_image_copies(hopper: torch.device) -> None:
    from tests.training.workloads import cache_image_trace

    pytest.importorskip("cudnn.QSA.selection")
    torch.manual_seed(429)
    trace: Trace = cache_image_trace().to(hopper)
    plan = build_qsa_replay_plan(trace)
    indexer = _Indexer().to(hopper, dtype=torch.bfloat16)
    x = torch.randn(trace.num_tokens, 64, device=hopper, dtype=torch.bfloat16)
    freq = 10_000_000 ** (-torch.arange(0, 64, 2, device=hopper).float() / 64)
    actual = select_qsa_groups(indexer, x, plan, freq, mrope_section=(11, 11, 10), backend="cudnn")
    expected = select_qsa_groups(indexer, x, plan, freq, mrope_section=(11, 11, 10))
    torch.testing.assert_close(actual.sort(1).values, expected.sort(1).values)
