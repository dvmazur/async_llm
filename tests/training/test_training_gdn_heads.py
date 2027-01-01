from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from minisgl.training import Trace
from minisgl.training.gdn import GDNReplay, delta
from minisgl_examples.training import sft, sft_hf

from tests.training.workloads import example_trace

TRAINERS = [sft, sft_hf]
TRITON = ["--gdn-read-backend", "triton"]


def hf_arguments(**options: Any) -> SimpleNamespace:
    defaults = {
        "query_chunk_size": Trace.query_chunk_size,
        "replay_attention_backend": Trace.attention_backend,
        "attention_checkpointing": Trace.attention_checkpointing,
        "cache_replay_plans": Trace.cache_plans,
        "gdn_segment_size": Trace.gdn_segment_size,
        "gdn_read_mode": Trace.gdn_read_mode,
        "gdn_cache_reused": Trace.gdn_cache_reused,
        "gdn_read_backend": Trace.gdn_read_backend,
    }
    return SimpleNamespace(**(defaults | options))


def prepare_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, module: ModuleType, flags: list[str]
) -> list[Any]:
    received: list[Any] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["sft", "train", *flags])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(module, "train", received.append)
    return received


def test_all_heads_run_at_once_by_default() -> None:
    trace = example_trace()
    assert trace.to().gdn_heads_per_pass == 0
    assert GDNReplay.from_trace(trace, trace.to().order).heads_per_pass == 0
    assert sft_hf._trace_options(hf_arguments())["gdn_heads_per_pass"] == 0


@pytest.mark.parametrize(
    "options,message",
    [
        ({"gdn_heads_per_pass": -1, "gdn_read_backend": "triton"}, "must be nonnegative"),
        ({"gdn_heads_per_pass": 4}, "requires gdn_read_backend triton"),
    ],
)
def test_invalid_heads_per_pass_is_rejected(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        example_trace().to(**options)
    with pytest.raises(ValueError, match=message):
        sft.train(SimpleNamespace(data=None, **options))
    with pytest.raises(ValueError, match=message):
        sft_hf._trace_options(hf_arguments(**options))


@pytest.mark.parametrize("heads_per_pass,message", [(-1, "nonnegative"), (1, "triton")])
def test_delta_rejects_invalid_heads_per_pass(heads_per_pass: int, message: str) -> None:
    trace = example_trace().to()
    replay = replace(GDNReplay.from_trace(trace, trace.order), heads_per_pass=heads_per_pass)
    vectors, gates = torch.ones(trace.num_tokens, 2, 3), torch.ones(trace.num_tokens, 2)
    with pytest.raises(ValueError, match=message):
        delta(vectors, vectors, vectors, gates, gates, replay)


@pytest.mark.parametrize("module", TRAINERS)
@pytest.mark.parametrize("flags,expected", [([], 0), ([*TRITON, "--gdn-heads-per-pass", "4"], 4)])
def test_cli_passes_heads_per_pass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ModuleType,
    flags: list[str],
    expected: int,
) -> None:
    received = prepare_cli(monkeypatch, tmp_path, module, flags)
    module.main()
    assert [args.gdn_heads_per_pass for args in received] == [expected]


@pytest.mark.parametrize("module", TRAINERS)
@pytest.mark.parametrize(
    "flags", [["--gdn-heads-per-pass", "4"], [*TRITON, "--gdn-heads-per-pass", "-1"]]
)
def test_cli_rejects_invalid_heads_per_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, module: ModuleType, flags: list[str]
) -> None:
    received = prepare_cli(monkeypatch, tmp_path, module, flags)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2 and not received
