"""Validate the unbalanced handoff split and the actual 9B architecture on meta."""

import importlib
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForImageTextToText

from tests.training.fixtures import cpu_profiling as cpu_profiling
from tests.training.fixtures import torch_reference_kernels as torch_reference_kernels


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "steering_sft"))
    return importlib.import_module("training_setup")


def unequal_manifest(setup):
    tasks, heldout = setup.catalog()
    available = [(i, t) for i, t in enumerate(tasks) if t["id"] not in heldout]
    records = [
        {"id": task["id"], "idx": idx, "k": k}
        for k, (idx, task) in zip(setup.POSITIONS[1:], available)
    ]
    records.append({**records[1], "k": 16})
    return {
        "teacher_model_id": setup.TEACHER_ID,
        "teacher_revision": setup.TEACHER_REV,
        "dataset_sha256": setup.DATA_SHA,
        "heldout_ids": heldout,
        "positions": list(setup.POSITIONS[1:]),
        "selection": "all_successful",
        "selected_by_k": {"16": 2, "32": 1, "64": 1, "128": 1, "256": 1, "512": 1},
        "per_k": None,
        "records": records,
    }


def test_all_successful_keeps_unequal_groups_and_repeated_tasks(tmp_path, setup):
    manifest = unequal_manifest(setup)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    _, records = setup.load_manifest(path)
    assert records == manifest["records"]
    assert len(records) == 7 and len({r["id"] for r in records}) == 6
    manifest.update(selection="balanced", per_k=1)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training split"):
        setup.load_manifest(path)


@pytest.mark.parametrize("violation", ["heldout", "duplicate", "counts", "missing_k"])
def test_all_successful_preserves_split_guards(tmp_path, setup, violation):
    manifest = unequal_manifest(setup)
    if violation == "heldout":
        manifest["records"][0]["id"] = manifest["heldout_ids"][0]
    elif violation == "duplicate":
        manifest["records"][-1] = manifest["records"][0].copy()
    elif violation == "counts":
        manifest["selected_by_k"]["16"] = 3
    else:
        manifest["records"] = [r for r in manifest["records"] if r["k"] != 512]
        del manifest["selected_by_k"]["512"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training split"):
        setup.load_manifest(path)


@pytest.mark.parametrize("size", ["9B", "4B"])
def test_real_student_configuration_accepts_language_only_lora(setup, size):
    package = Path(__file__).resolve().parents[1] / "fixtures/steering_sft"
    config = AutoConfig.from_pretrained(package / size, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
        params, _ = setup.configure_training(model, rank=16, lr=1e-4)
    assert len(model.model.language_model.layers) == 32
    assert params and all("language_model.layers" in name for name in params)
    assert all(p.dtype == torch.float32 for p in params.values())
    assert all(not p.requires_grad for p in model.model.visual.parameters())
    if size == "9B":
        assert sum(p.numel() for p in params.values()) == 23724032


def test_saved_trace_training_resume_and_export(tmp_path, setup, monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace

    from minisgl.training import Trace

    from tests.training.models import tiny_image_model
    from tests.training.workloads import single_image_trace

    trainer = importlib.import_module("train")
    records = []
    for i in range(3):
        trace = single_image_trace()
        targets = [-100] * (trace.num_tokens - 2) + [3 + i, 4 + i]
        path = tmp_path / f"trace-{i}.json"
        path.write_text(json.dumps({"trace": asdict(trace), "targets": targets}))
        records.append(
            {
                "path": path.name,
                "sha256": setup.digest(path.read_bytes()),
                "tokens": 2,
                "id": str(i),
                "k": 16,
            }
        )
    model_parameters = []

    def training_run(args):
        torch.manual_seed(42)
        model = tiny_image_model()
        params, optimizer = setup.configure_training(model, rank=4, lr=1e-4)
        model_parameters.append(
            {name: p.detach().clone() for name, p in model.named_parameters() if "visual" in name}
        )
        processor = SimpleNamespace(
            save_pretrained=lambda path: (path / "processor-test.json").write_text("{}")
        )
        return setup.TrainingRun(
            records, model, processor, params, optimizer, {"experiment": "cpu-test"}
        )

    monkeypatch.setattr(trainer, "setup_training", training_run)
    trace_to, tensor = Trace.to, torch.tensor
    monkeypatch.setattr(
        Trace,
        "to",
        lambda self, device=None, **kw: trace_to(self, "cpu" if device == "cuda" else device, **kw),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda *a, **kw: (
            tensor(*a, **dict(kw, device="cpu")) if kw.get("device") == "cuda" else tensor(*a, **kw)
        ),
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def run(folder, stop=None):
        folder.mkdir(exist_ok=True)
        args = SimpleNamespace(
            out=folder,
            manifest=tmp_path / "manifest.json",
            accum=2,
            query_chunk=64,
            logit_chunk=4,
            activation_offload=False,
            save_every=1,
            stop_after_steps=stop,
        )
        trainer.train(args)
        return torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)

    complete = run(tmp_path / "full")
    first = run(tmp_path / "resumed", stop=1)
    assert first["next"] == 2
    assert not (tmp_path / "resumed/model").exists()
    resumed = run(tmp_path / "resumed")
    assert complete["next"] == resumed["next"] == 3
    for name, expected in complete["adapters"].items():
        torch.testing.assert_close(resumed["adapters"][name], expected, rtol=0, atol=0)
    expected = AutoModelForImageTextToText.from_pretrained(tmp_path / "full/model")
    actual = AutoModelForImageTextToText.from_pretrained(tmp_path / "resumed/model")
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
    for name, value in model_parameters[-1].items():
        torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
    assert (tmp_path / "resumed/model/processor-test.json").is_file()
    assert (tmp_path / "resumed/model/sft_run.json").is_file()
