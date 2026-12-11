import inspect
from contextlib import contextmanager, nullcontext
from functools import partial

import pytest
import torch

from tests.training.references import Float64AttentionMath


@pytest.fixture(autouse=True)
def cpu_profiling(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda.nvtx, "range", lambda *args, **kwargs: nullcontext())


@pytest.fixture
def fp64_attention(monkeypatch):
    from minisgl.training.attention import torch as attention_module

    monkeypatch.setattr(
        attention_module,
        "checkpoint",
        partial(
            attention_module.checkpoint,
            context_fn=lambda: (Float64AttentionMath(), Float64AttentionMath()),
        ),
    )


def _torch_reference_function(module, name):
    fn = getattr(module, name)
    if isinstance(fn, torch.nn.Module):
        # kernels wraps HF functions as modules. Their forward closes over the
        # original dispatcher, whose __wrapped__ is the PyTorch implementation.
        fn = inspect.getclosurevars(type(fn).forward).nonlocals["func"]
    return inspect.unwrap(fn)


@pytest.fixture(autouse=True)
def native_torch_kernels(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5

    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        monkeypatch.setattr(modeling_qwen3_5, name, _torch_reference_function(modeling_qwen3_5, name))


@pytest.fixture
def cuda_delta_math():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@contextmanager
def reference_math():
    """Keep FP32 reference arithmetic independent of optional inference kernels."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    with pytest.MonkeyPatch.context() as patch:
        native = ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"]
        if hasattr(modeling_qwen3_5, "torch_causal_conv1d_update"):
            # Older Transformers selects optional kernels via module-level aliases.
            for name in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                         "fused_recurrent_gated_delta_rule", "FusedRMSNormGated"):
                patch.setattr(modeling_qwen3_5, name, None)
            native.append("torch_causal_conv1d_update")
        else:
            # Transformers 5.26 wraps the reference functions themselves.
            native.extend(("causal_conv1d_fn", "causal_conv1d_update"))
        for name in native:
            patch.setattr(modeling_qwen3_5, name, _torch_reference_function(modeling_qwen3_5, name))
        patch.setattr(torch.backends.cudnn, "allow_tf32", False)
        yield


@pytest.fixture(scope="module", autouse=True)
def torch_reference_kernels():
    with reference_math():
        yield
