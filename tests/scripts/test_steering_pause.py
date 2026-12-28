"""The real async scheduler and trace recorder with scripted CPU samples."""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from minisgl.training import RecordedAsyncLLM
from minisgl_examples.training.image_steering import pause, rollout
from minisgl_examples.training.recording import build_training_example

from tests.training.fixtures import cpu_profiling as cpu_profiling
from tests.training.fixtures import torch_reference_kernels as torch_reference_kernels
from tests.training.helpers import make_llm
from tests.training.workloads import ImageSession, image_inputs

EOS, TEXT, OPEN, OLD, NEW, CLOSE, NL, YES, NO = range(9)
OLD_BOX, NEW_BOX = [OPEN, OLD, CLOSE], [OPEN, NEW, CLOSE]


class Tokens:
    eos_token_id = EOS
    vocab = {"<|im_end|>": EOS}
    init_kwargs = {}

    def encode(self, text, **kwargs):
        ids = {"yes": [YES], "no": [NO], "\n\n": [NL]}.get(text, [TEXT, TEXT])
        return torch.tensor(ids) if kwargs.get("return_tensors") else ids

    def decode(self, ids, **kwargs):
        return "".join(["", ".", r"\boxed{", "Yes", "No", "}", "\n\n", "yes", "no"][i] for i in ids)


@pytest.fixture
def package(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "steering_sft"))
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in ("collect", "evaluate", "prepare", "training_setup")
        }
    )


def script(monkeypatch, tokens):
    writer = iter(tokens)

    async def enable_writer(self, thinker, writer):
        return True, 1.0, 0.0

    monkeypatch.setattr(rollout.SuffixProbe, "check", enable_writer)
    monkeypatch.setattr(
        rollout, "sample", lambda logits, banned, a: TEXT if EOS in banned else next(writer)
    )


def pair():
    images = {}
    for side in ("before", "after"):
        inputs = image_inputs()
        for name in ("input_ids", "mm_token_type_ids"):
            inputs[name] = inputs[name].flatten().int()
        images[side] = inputs
    images["after"]["pixel_values"].neg_()
    return images


def stream(monkeypatch, tokens, k=8, budget=16, *, legacy=False, record=False):
    script(monkeypatch, tokens)
    args = rollout.arguments(
        [
            "--output",
            "unused",
            "--k-steps",
            str(k),
            "--probe-period",
            "1",
            "--budget",
            str(budget),
            *([] if legacy else ["--pause"]),
        ]
    )

    async def run():
        engine, _ = make_llm(ImageSession())
        inputs = {"text_shard_1": "task", "text_shard_2": "corrected"}
        try:
            if record:
                with RecordedAsyncLLM(engine) as recorder:
                    samples = {}
                    raw = await rollout.generate(recorder, Tokens(), inputs, pair(), args, samples)
                    raw.update(build_training_example(recorder, samples))
            else:
                raw = await rollout.generate(engine, Tokens(), inputs, pair(), args)
        finally:
            await engine.close()
        raw.update(config=vars(args), protocol=rollout.PROTOCOL if legacy else pause.PROTOCOL)
        return raw

    return asyncio.run(run())


@pytest.mark.parametrize("early", [OLD_BOX, [TEXT, EOS], [EOS]])
def test_pause_record_matches_eval_and_replays(monkeypatch, early):
    from minisgl_examples.training.loss import compute_supervised_loss

    from tests.training.models import tiny_image_model

    row = stream(monkeypatch, early + NEW_BOX, record=True)
    plain = stream(monkeypatch, early + NEW_BOX)
    assert pause.prediction(row) == pause.prediction(plain) == "No"
    assert row["events"] == plain["events"]
    assert row["token_ids"] == plain["token_ids"]
    events = [e for e in row["events"] if e["event"] != "probe"]
    assert [e["event"] for e in events] == [
        "writer_paused",
        "image_replaced",
        "writer_reminder",
        "writer_resumed",
    ]
    before = [t for t in early if t != EOS]
    assert events[0]["reason"] == ("eos" if EOS in early else "box")
    assert [e["writer_tokens"] for e in events] == [len(before)] * 4
    assert [e["thinker_tokens"] for e in events] == [1 + len(early), 8, 8, 8]
    assert not any(
        e["event"] == "probe" and 1 + len(early) <= e["thinker_tokens"] <= 8 for e in row["events"]
    )
    assert row["stop_reason"] == "post_box" and not row["hit_eos"]
    assert row["token_ids"]["writer"] == before + NEW_BOX
    assert EOS not in row["targets"]
    assert all(t.token_id != EOS for t in row["trace"].tokens)
    for role, block in row["role_blocks"].items():
        selected = [
            v for t, v in zip(row["trace"].tokens, row["targets"]) if v != -100 and t.block == block
        ]
        assert selected == row["token_ids"][role]
    model = tiny_image_model()
    loss = compute_supervised_loss(model, row["trace"].to("cpu"), torch.tensor(row["targets"]))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.lm_head.weight.grad.norm() > 0


def test_old_mode_and_cli_defaults(monkeypatch):
    args = rollout.arguments(["--output", "out"])
    assert not args.pause and args.budget == 16384
    assert rollout.arguments(["--output", "out", "--pause"]).budget == 8192
    for invalid in (["--k-steps", "-1"], ["--no-writer-reminder"]):
        with pytest.raises(SystemExit):
            rollout.arguments(["--output", "x", "--pause", *invalid])
    row = stream(monkeypatch, OLD_BOX + [EOS], legacy=True, record=True)
    assert row["final_image"] == "before" and row["hit_eos"]
    assert row["token_ids"]["writer"] == OLD_BOX + [EOS]
    assert EOS in row["targets"] and "stop_reason" not in row


def test_only_complete_post_change_answers_count(monkeypatch):
    assert pause.last_answer(r"\boxed{old} \boxed{\frac{2}{3}} \boxed{unfinished") == r"\frac{2}{3}"
    assert pause.last_answer(r"\boxed{ }") is None
    # The first token of the box precedes the correction.
    crossing = stream(monkeypatch, NEW_BOX + [EOS], k=2)
    assert crossing["generated_text"] == r"\boxed{No}"
    assert pause.prediction(crossing) is None
    assert pause.prediction(stream(monkeypatch, NEW_BOX + [EOS])) is None
    assert pause.prediction(stream(monkeypatch, OLD_BOX + NEW_BOX + [EOS], k=0)) == "No"
    capped = stream(monkeypatch, OLD_BOX + [TEXT, TEXT], k=8, budget=2)
    assert capped["stop_reason"] == "writer_limit" and capped["post_writer_tokens"] == 2
    assert pause.prediction(capped) is None


def test_unpaused_writer_retains_deferred_reminder_and_last_answer(monkeypatch):
    row = stream(monkeypatch, [TEXT, TEXT, NL] + OLD_BOX + NEW_BOX + [EOS], k=2)
    assert row["stop_reason"] == "eos" and pause.prediction(row) == "No"
    assert not any(e["event"] == "writer_paused" for e in row["events"])
    assert next(e for e in row["events"] if e["event"] == "writer_reminder")["writer_tokens"] == 3


def test_generation_and_summary_reject_inconsistent_boundary(monkeypatch, package, tmp_path):
    row = stream(monkeypatch, OLD_BOX + NEW_BOX)
    row.update(id="x", labels={"answer_before": "Yes", "answer_after": "No", "choices": []})
    (tmp_path / "k_8").mkdir()
    path = tmp_path / "k_8/x.json"
    path.write_text(json.dumps(row, default=str))
    stats = package.evaluate.summarize(tmp_path, ["x"], [8], use_pause=True)[8]
    assert (
        stats["paused"]
        == stats["answered_after"]
        == stats["post_box"]
        == stats["correct_after"]
        == 1
    )
    with pytest.raises(ValueError, match="PAUSE"):
        package.evaluate.summarize(tmp_path, ["x"], [8])
    next(e for e in row["events"] if e["event"] == "writer_resumed")["writer_tokens"] += 1
    with pytest.raises(ValueError, match="during pause"):
        pause.prediction(row)


def test_recorded_parquet_to_single_k_manifest(monkeypatch, package, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks, _ = package.prepare.catalog()
    task = tasks[0]
    assert task["answer_after"] == "No"
    snapshot = tmp_path / "snapshots" / package.prepare.TEACHER_REV
    snapshot.mkdir(parents=True)
    data = tmp_path / "sample.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": task["id"],
                    "labels": task,
                    "inputs": {"text_shard_1": "task", "text_shard_2": "new"},
                }
            ]
        ),
        data,
    )
    out = tmp_path / "k_16"
    args = rollout.arguments(
        [
            "--dataset",
            str(data),
            "--output",
            str(out),
            "--model-name",
            str(snapshot),
            "--pause",
            "--k-steps",
            "16",
            "--end",
            "1",
            "--probe-period",
            "1",
        ]
    )
    script(monkeypatch, OLD_BOX + NEW_BOX)
    monkeypatch.setattr(rollout, "sample_ids", lambda a: [t["id"] for t in tasks])
    monkeypatch.setattr(rollout, "prepare_pair", lambda *args: pair())
    processor = SimpleNamespace(tokenizer=Tokens())
    monkeypatch.setattr(rollout.AutoProcessor, "from_pretrained", lambda name: processor)
    monkeypatch.setattr(rollout, "AsyncLLM", lambda *args, **kwargs: make_llm(ImageSession())[0])
    asyncio.run(package.collect.collect(args))
    row = json.loads((out / (task["id"] + ".json")).read_bytes())
    assert row["model_revision"] == package.prepare.TEACHER_REV
    assert row["trace"]["parquet_images"]["processor"] == package.prepare.TEACHER_ID
    assert row["trace"]["parquet_images"]["processor_revision"] == package.prepare.TEACHER_REV
    assert not row["hit_eos"] and row["stop_reason"] == "post_box"
    pixels = [
        req["pixel_values"]
        for b in row["trace"]["batches"]
        for req in b["requests"]
        if req["pixel_values"] is not None
    ]
    assert [p["column"] for p in pixels] == ["image_before", "image_after"]
    assert all("data" not in p for p in pixels)
    assert package.prepare.eligible(row, task, 0, [], use_pause=True) == "eligible"
    with pytest.raises(ValueError, match="protocol"):
        package.prepare.eligible(row, task, 0, [])
    manifest = package.prepare.prepare(
        SimpleNamespace(
            traces=[out],
            include_k0=False,
            positions=[16],
            all_successful=True,
            pause=True,
            seed=42,
            teacher_alias=[],
        )
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    _, records = package.training_setup.load_manifest(path)
    assert len(records) == 1 and records[0]["tokens"] == sum(t != -100 for t in row["targets"])
    manifest["protocol"] = rollout.PROTOCOL
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        package.training_setup.load_manifest(path)


def test_collect_skips_fixed50_and_preserves_indices(package, monkeypatch, tmp_path):
    tasks, fixed = package.collect.catalog()
    ids = [t["id"] for t in tasks]
    snapshot = tmp_path / "snapshots" / package.collect.TEACHER_REV
    snapshot.mkdir(parents=True)
    monkeypatch.setattr(rollout, "sample_ids", lambda a: ids)
    monkeypatch.setattr(package.collect, "snapshot_model", lambda *args, **kwargs: str(snapshot))
    jobs = []

    async def capture(a, indices, work, *, teacher):
        jobs.extend(work)

    monkeypatch.setattr(rollout, "run_jobs", capture)
    args = rollout.arguments(["--output", str(tmp_path / "k_512"), "--pause", "--k-steps", "512"])
    asyncio.run(package.collect.collect(args))
    assert len(jobs) == 463
    assert [idx for idx, k, _ in jobs if k == 512] == [
        i for i, sid in enumerate(ids) if sid not in fixed
    ]


def test_evaluation_resumes_only_identical_policy(package, monkeypatch, tmp_path):
    ev = package.evaluate
    tasks, _ = ev.catalog()
    monkeypatch.setattr(rollout, "sample_ids", lambda a: [t["id"] for t in tasks])
    monkeypatch.setattr(ev, "snapshot_model", lambda size: "student")
    runs = []

    async def write(a, ids, jobs):
        assert a.pause and a.unrecorded
        runs.append(a.pause)
        for i, k, out in jobs:
            row = {
                "protocol": pause.PROTOCOL,
                "config": {"k_steps": k, "pause": True},
                "id": ids[i],
                "labels": tasks[i],
                "hit_eos": True,
                "stop_reason": "eos",
                "image_replaced": True,
                "final_image": "after",
                "generated_text": r"\boxed{" + tasks[i]["answer_after"] + "}",
                "token_ids": {"thinker": [TEXT] * k, "writer": OLD_BOX + [EOS]},
                "writer_after": "",
                "post_writer_tokens": 1,
                "events": [{"event": "image_replaced", "thinker_tokens": k, "writer_tokens": 3}],
            }
            (out / (ids[i] + ".json")).write_text(json.dumps(row))

    monkeypatch.setattr(rollout, "run_jobs", write)
    args = SimpleNamespace(
        checkpoint=None,
        dataset="data",
        out=tmp_path,
        size="9B",
        kv_tokens=40960,
        port=12345,
        positions=[512],
        pause=True,
    )
    ev.run(args)
    ev.run(args)
    assert runs == [True]
    stats = json.loads((tmp_path / "summary.json").read_text())["512"]
    assert stats["completed"] == stats["delivered"] == 50
    assert stats["correct_after"] == stats["answered_after"] == 0
    args.pause = False
    with pytest.raises(ValueError, match="another model or run"):
        ev.run(args)


def test_pause_b300_kv_budget_is_in_tokens(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    args = rollout.arguments(["--output", "unused", "--pause", "--kv-tokens", "40960"])
    assert rollout.cache_pages(args) == (64, 640)
    args.kv_tokens = 0
    assert rollout.cache_pages(args) == (64, None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    args.kv_tokens = 40960
    assert rollout.cache_pages(args) == (1, 40960)
