"""Capture full-vocabulary teacher-forced logits in an isolated, single-request SGLang test."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


@contextmanager
def capture_directory():
    with TemporaryDirectory(prefix="qwen-sglang-logits-") as directory:
        old = os.environ.get("QWEN_LOGIT_CAPTURE_DIR")
        os.environ["QWEN_LOGIT_CAPTURE_DIR"] = directory
        try:
            yield Path(directory)
        finally:
            if old is None:
                os.environ.pop("QWEN_LOGIT_CAPTURE_DIR")
            else:
                os.environ["QWEN_LOGIT_CAPTURE_DIR"] = old


def generate(engine, directory, output, ids, teacher, **kwargs):
    # Write only after engine startup; warm-up forwards are outside the capture.
    plan = directory / "request.json"
    tmp = plan.with_suffix(".tmp")
    tmp.write_text(json.dumps({"teacher": teacher, "length": len(ids)}))
    tmp.replace(plan)
    result = engine.generate(input_ids=ids, sampling_params=dict(
        temperature=0, max_new_tokens=len(teacher), ignore_eos=True), **kwargs)
    assert result["output_ids"] == teacher
    assert result["meta_info"]["prompt_tokens"] == len(ids)
    output.write_bytes((directory / "logits.pt").read_bytes())
    output.with_suffix(".json").write_text((directory / "modes.json").read_text())
    return result


def install_observer():
    from sglang.srt.model_executor.model_runner import ModelRunner

    original = ModelRunner.forward
    pending, rows, modes, prefill_ranges = None, [], [], []

    def observed(self, batch, *args, **kwargs):
        nonlocal pending
        result = original(self, batch, *args, **kwargs)
        directory = os.environ.get("QWEN_LOGIT_CAPTURE_DIR")
        if directory is None:
            return result
        directory = Path(directory)
        plan = directory / "request.json"
        if pending is None:
            if not plan.exists():
                return result
            pending = json.loads(plan.read_text())
            plan.unlink()
            rows.clear()
            modes.clear()
            prefill_ranges.clear()
        assert batch.batch_size == 1
        if batch.forward_mode.is_extend():
            # Dangerous! Only the final chunk produces the logits under test.
            # Record every forward to distinguish a cache hit from a cold prefill.
            stop = int(batch.seq_lens[0])
            start = stop - batch.input_ids.numel()
            assert 0 <= start < stop <= pending["length"]
            assert not prefill_ranges or start == prefill_ranges[-1][1]
            prefill_ranges.append([start, stop])
            if stop < pending["length"]:
                return result
        logits = result.logits_output.next_token_logits
        next_id = pending["teacher"][len(rows)]
        rows.append(logits[0].detach().float().cpu())
        modes.append("decode" if batch.forward_mode.is_decode() else "prefill")
        logits.fill_(-torch.inf)
        logits[0, next_id] = 0
        if len(rows) == len(pending["teacher"]):
            torch.save(torch.stack(rows), directory / "logits.pt")
            (directory / "modes.json").write_text(json.dumps(
                {"modes": modes, "prefill_ranges": prefill_ranges}))
            pending = None
        return result

    ModelRunner.forward = observed
