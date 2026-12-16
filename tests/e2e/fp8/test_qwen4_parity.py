"""Compare short forwards to HF flat, accounting for HF's own FP8 prefill variation.

Set QWEN4_MODEL to the local Qwen4-35B-A3B-FP8 checkpoint (or QWEN38_MODEL for Flash-Next).
All three model processes use the same single visible GPU, sequentially.
"""
import json
import subprocess
import sys

import pytest
import torch

from .comparison import ERROR_METRICS, aggregate, distances
from .qwen4_forward import BRANCHES, checkpoint_path


def check_panel(directory):
    cases = json.loads((directory / "short-fixtures.json").read_text())
    reports = {}
    layouts = {"flat": cases, "split": cases, "branched": BRANCHES}
    for layout, prompts in layouts.items():
        for phase, rows in (("prefill", slice(0, 1)), ("decode", slice(1, None))):
            mini, sg = [], []
            matched, hf_drift, mini_drift = [], [], []
            for name in prompts:
                _, teacher = cases[name]

                def get(engine):
                    logits = torch.load(directory / f"{engine}-{name}.pt", weights_only=True)
                    assert logits.ndim == 2 and logits.shape[0] == len(teacher)
                    return logits[rows]
                ref = get("transformers")
                current = get(f"mini-{layout}")
                mini.append(distances(current, ref))
                sg.append(distances(get("sglang"), ref))
                if layout != "flat":
                    layout_ref = get(f"transformers-{layout}")
                    matched.append(distances(current, layout_ref))
                    hf_drift.append(distances(layout_ref, ref))
                    mini_drift.append(distances(current, get("mini-flat")))
            entry = {"mini": aggregate(mini), "sglang": aggregate(sg)}
            reports.setdefault(layout, {})[phase] = entry
            if matched:
                entry["mini_vs_matched_hf"] = aggregate(matched)
                entry["hf_layout_vs_flat"] = aggregate(hf_drift)
                entry["mini_layout_vs_flat"] = aggregate(mini_drift)

    failures = []
    for layout, phases in reports.items():
        # Flat and split cover the same four prompts. Branched has its own two-prompt HF control.
        control = "split" if layout == "flat" else layout
        hf_prefill = reports[control]["prefill"]["hf_layout_vs_flat"]
        for phase, entry in phases.items():
            limits = {}
            for metric in ERROR_METRICS:
                reference_error = entry["sglang"][metric]
                if phase == "prefill" and metric in ("mean_tv", "p95_tv"):
                    reference_error = max(reference_error, hf_prefill[metric])
                limit = 1.5 * reference_error
                limits[metric] = limit
                actual = entry["mini"][metric]
                if not actual <= limit:
                    failures.append((layout, phase, metric, actual, limit))
            entry["limits"] = limits
    (directory / "parity.json").write_text(json.dumps(reports, indent=2) + "\n")
    assert not failures, failures
    return reports


@pytest.mark.skipif(not checkpoint_path(), reason="requires a Qwen FP8 checkpoint and one H200")
def test_qwen4_external_parity(tmp_path, pytestconfig, qwen4_short_cases):
    (tmp_path / "short-fixtures.json").write_text(json.dumps(qwen4_short_cases))
    workers = {"sglang": pytestconfig.getoption("--fp8-sglang-python"),
               "transformers": pytestconfig.getoption("--fp8-transformers-python"),
               "mini": sys.executable}
    for engine, python in workers.items():
        subprocess.run([python, "-m", "tests.e2e.fp8.qwen4_forward",
                        engine, checkpoint_path(), str(tmp_path)], check=True,
                       timeout=pytestconfig.getoption("--fp8-timeout"))
    check_panel(tmp_path)
