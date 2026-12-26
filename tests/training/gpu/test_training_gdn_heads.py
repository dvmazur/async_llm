from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import pytest
import torch
from minisgl.training import Trace, replay_trace
from minisgl.training.gdn import GDNReplay, delta

from tests.training.models import tiny_hybrid
from tests.training.workloads import (
    causal_trace,
    example_trace,
    mutation_trace,
    randomized_trace,
    repeated_view_trace,
    uneven_history_trace,
)

gdn_kernel = pytest.importorskip("minisgl.training.gdn_kernel")

Tensors = tuple[torch.Tensor, ...]
NAMES = ("output", "query", "key", "value", "alpha", "beta")
HEADS = 4
SINGLE_HEAD_TOLERANCE = 5e-7
TRACES: dict[str, Callable[[], Trace]] = {
    "example": example_trace,
    "mutation": mutation_trace,
    "repeated": repeated_view_trace,
    "uneven": uneven_history_trace,
    "random": partial(randomized_trace, 0),
    "causal": partial(causal_trace, 150),
}


def cuda_replay(name: str) -> GDNReplay:
    trace = TRACES[name]()
    return GDNReplay.from_trace(trace, trace.to().order, device="cuda", read_backend="triton")


def make_inputs(n: int, width: int = 128) -> tuple[Tensors, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(1)
    query, key, value, weights = (
        torch.randn(n, HEADS, width, device="cuda", generator=generator) for _ in range(4)
    )
    alpha, beta = (torch.rand(n, HEADS, device="cuda", generator=generator) for _ in range(2))
    alpha[::5], alpha[1::5] = 0.0, 1.0
    beta[::4], beta[1::4] = 0.0, 1.0
    return (query, key, value, alpha, beta), weights


def run_delta(inputs: Tensors, weights: torch.Tensor, replay: GDNReplay) -> Tensors:
    leaves = tuple(x.detach().requires_grad_() for x in inputs)
    output = delta(*leaves, replay)
    return output.detach(), *torch.autograd.grad((output * weights).sum(), leaves)


def assert_identical(actual: Tensors, expected: Tensors) -> None:
    for label, value, target in zip(NAMES, actual, expected):
        assert value.dtype == target.dtype and torch.equal(value, target), label


@pytest.mark.parametrize("heads_per_pass", [1, 2, 3, HEADS, 9])
@pytest.mark.parametrize("name", TRACES)
def test_head_passes_match_full_replay(name: str, heads_per_pass: int) -> None:
    replay = cuda_replay(name)
    inputs, weights = make_inputs(len(replay.reads))
    expected = run_delta(inputs, weights, replay)
    actual = run_delta(inputs, weights, replace(replay, heads_per_pass=heads_per_pass))
    exact = len(NAMES) if HEADS % heads_per_pass != 1 and heads_per_pass > 1 else 4
    assert_identical(actual[:exact], expected[:exact])
    for label, value, target in zip(NAMES[exact:], actual[exact:], expected[exact:], strict=True):
        error = (value - target).abs().max() / target.abs().max()
        assert error <= SINGLE_HEAD_TOLERANCE, label


@pytest.mark.parametrize("precision,tape", [("mixed", "float16"), ("bf16", "bfloat16")])
def test_head_passes_keep_precision_and_input_dtypes(precision: str, tape: str) -> None:
    dtype = getattr(torch, tape)
    replay = replace(
        cuda_replay("causal"), precision=precision, tape_dtype=dtype, inverse_dtype=dtype
    )
    (query, key, value, alpha, beta), weights = make_inputs(len(replay.reads))
    inputs = (query.bfloat16(), key.bfloat16(), value.bfloat16(), alpha, beta.bfloat16())
    expected = run_delta(inputs, weights, replay)
    actual = run_delta(inputs, weights, replace(replay, heads_per_pass=2))
    assert [x.dtype for x in actual] == [torch.float32, *(x.dtype for x in inputs)]
    assert_identical(actual, expected)


def test_head_passes_save_only_inputs() -> None:
    replay = replace(cuda_replay("causal"), heads_per_pass=1)
    inputs, _ = make_inputs(len(replay.reads))
    leaves = tuple(x.requires_grad_() for x in inputs)
    saved: list[torch.Tensor] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        with torch.no_grad():
            detached = delta(*leaves, replay)
        assert not saved
        output = delta(*leaves, replay)
    assert torch.equal(output, detached)
    assert len(saved) == len(leaves)
    assert all(torch.equal(left, right) for left, right in zip(saved, leaves, strict=True))


def test_head_passes_lower_peak_memory() -> None:
    replay = cuda_replay("causal")
    inputs, weights = make_inputs(len(replay.reads))
    peaks = []
    for heads_per_pass in (0, 1):
        plan = replace(replay, heads_per_pass=heads_per_pass)
        run_delta(inputs, weights, plan)
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        run_delta(inputs, weights, plan)
        peaks.append(torch.cuda.max_memory_allocated() - start)
    assert peaks[1] < 0.6 * peaks[0]


@pytest.mark.parametrize("checkpointing", [False, True])
def test_head_passes_replay_model_like_full_replay(checkpointing: bool) -> None:
    results, calls = [], []
    for heads_per_pass in (0, 2):
        model = tiny_hybrid().cuda().train()
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        plan = mutation_trace().to(
            "cuda",
            attention_backend="torch",
            gdn_read_backend="triton",
            gdn_heads_per_pass=heads_per_pass,
        )
        with patch.object(gdn_kernel, "chunk_states", wraps=gdn_kernel.chunk_states) as states:
            logits = replay_trace(model, plan, hidden_only=False)
            gradients = torch.autograd.grad(logits.square().sum(), tuple(model.parameters()))
        results.append((logits, *gradients))
        calls.append(states.call_count)
    passes = model.config.linear_num_value_heads // 2
    assert calls == ([2, 3 * passes] if checkpointing else [1, 2 * passes])
    for value, target in zip(results[1], results[0], strict=True):
        assert torch.equal(value, target)
