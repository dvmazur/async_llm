"""Build the 4B correction-distillation selection without modifying source runs."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEACHER_RUN = ROOT / "training_runs/qwen38_27b_paper_async_inputs_20261130"
BASELINE_RUN = ROOT / "training_runs/qwen35_9b_paper_async_inputs_nora_20261130"
OUTPUT = ROOT / "training_runs/"
TEACHER_MODEL = "Qwen/Qwen3.8-27B"
STUDENT_MODEL = "Qwen/Qwen3.5-9B"


def load_run(root: Path, *, exclude_smoke: bool = False):
    result = {}
    for path in sorted(root.rglob("*.json")):
        if path.name in {"config.json", "summary.json", "run_metadata.json", "validation.json"}:
            continue
        if exclude_smoke and "smoke" in path.parts:
            continue
        data = json.loads(path.read_text())
        if not data.get("examples"):
            continue
        if len(data["examples"]) != 1:
            raise ValueError(f"Expected one example in {path}")
        example = data["examples"][0]
        key = (example["dataset_index"], example["k_steps"])
        if key in result:
            raise ValueError(f"Duplicate key {key}: {result[key][0]} and {path}")
        result[key] = (path, example)
    return result


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    teacher = load_run(TEACHER_RUN / "results", exclude_smoke=True)
    baseline = load_run(BASELINE_RUN / "results/full_low_batch/traces")
    if len(teacher) != 3500 or teacher.keys() != baseline.keys():
        raise ValueError(
            f"Expected identical complete 3500-key runs, got {len(teacher)} and {len(baseline)}"
        )

    selected = []
    for key in sorted(teacher):
        teacher_path, teacher_example = teacher[key]
        baseline_path, baseline_example = baseline[key]
        teacher_label = teacher_example["answer_evaluation"]["label"]
        baseline_label = baseline_example["answer_evaluation"]["label"]
        if teacher_label == "correct" and baseline_label != "correct":
            selected.append(
                (key, teacher_path, teacher_example, baseline_path, baseline_example)
            )

    temporary = OUTPUT.with_name(f".{OUTPUT.name}.{os.getpid()}.tmp")
    temporary.mkdir(parents=True)
    trajectories = temporary / "trajectories.json"
    digest = hashlib.sha256()
    with trajectories.open("wb") as stream:
        header = {
            "format_version": 1,
            "model": TEACHER_MODEL,
            "teacher_model": TEACHER_MODEL,
            "intended_student_model": STUDENT_MODEL,
            "selection": "teacher answer_evaluation.label == correct and baseline answer_evaluation.label != correct",
        }
        prefix = json.dumps(header, ensure_ascii=False, separators=(",", ":"))[:-1]
        chunk = (prefix + ',"examples":[').encode()
        stream.write(chunk)
        digest.update(chunk)
        for position, (_, _, example, _, _) in enumerate(selected):
            if position:
                stream.write(b",")
                digest.update(b",")
            chunk = json.dumps(example, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            stream.write(chunk)
            digest.update(chunk)
        stream.write(b"]}\n")
        digest.update(b"]}\n")

    records = []
    for key, teacher_path, teacher_example, baseline_path, baseline_example in selected:
        records.append(
            {
                "dataset_index": key[0],
                "k_steps": key[1],
                "teacher_trace": relative(teacher_path),
                "teacher_label": teacher_example["answer_evaluation"]["label"],
                "teacher_stopped_reason": teacher_example["stopped_reason"],
                "teacher_answer_before_correction": teacher_example["answer_before_correction"],
                "baseline_trace": relative(baseline_path),
                "baseline_label": baseline_example["answer_evaluation"]["label"],
                "baseline_stopped_reason": baseline_example["stopped_reason"],
            }
        )
    with (temporary / "selection.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    label_stop = Counter((r["baseline_label"], r["baseline_stopped_reason"]) for r in records)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "teacher_model": TEACHER_MODEL,
        "student_model": STUDENT_MODEL,
        "teacher_run": relative(TEACHER_RUN),
        "baseline_run": relative(BASELINE_RUN),
        "source_pairs": len(teacher),
        "selected_examples": len(selected),
        "selection": {
            "teacher_label": "correct",
            "baseline_label": "not correct",
        },
        "baseline_labels": dict(Counter(r["baseline_label"] for r in records)),
        "baseline_stopped_reasons": dict(
            Counter(r["baseline_stopped_reason"] for r in records)
        ),
        "baseline_label_by_stopped_reason": {
            f"{label}/{stop}": count for (label, stop), count in sorted(label_stop.items())
        },
        "examples_by_k_steps": {
            str(k): count
            for k, count in sorted(Counter(r["k_steps"] for r in records).items())
        },
        "teacher_answer_before_correction": dict(
            Counter(str(r["teacher_answer_before_correction"]).lower() for r in records)
        ),
        "supervised_tokens": sum(
            sum(token != -100 for token in example["targets"])
            for _, _, example, _, _ in selected
        ),
        "trajectories_sha256": digest.hexdigest(),
        "notes": [
            "trajectories.json contains the original 27B traces and teacher log probabilities.",
            "The current multi-example sft train CLI treats the top-level model as both trace producer and training model; use a student-model override that skips teacher-logprob equality when training 4B.",
            "Source runs were read only and were not modified.",
        ],
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, OUTPUT)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
