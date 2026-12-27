"""Record teacher traces on the training split, preserving the original Parquet indices."""

import asyncio
from pathlib import Path

from common import POSITIONS, TEACHER_ID, TEACHER_REV, catalog, snapshot_model
from minisgl_examples.training.image_steering import rollout


async def collect(a):
    if a.unrecorded or a.k_steps not in POSITIONS or a.seed != 42:
        raise ValueError("Collection for SFT requires recorded rollouts, a supported K and seed 42")
    tasks, fixed = catalog()
    ids = rollout.sample_ids(a)
    if ids != [task["id"] for task in tasks]:
        raise ValueError("Unexpected Parquet ID order")
    indices = [i for i in range(a.start, a.end or len(ids)) if ids[i] not in fixed]
    if not indices:
        raise ValueError("This range contains only held-out samples")
    if a.model_name == TEACHER_ID:
        a.model_name = snapshot_model("27B", tokenizer_only=a.prepare_only)
    model = Path(a.model_name).resolve(strict=True)
    if model.parent.name != "snapshots" or model.name != TEACHER_REV:
        raise ValueError(
            "Expected the pinned Qwen3.8-27B snapshot; omit --model-name to resolve it"
        )
    a.model_name = str(model)
    a.output.mkdir(parents=True, exist_ok=False)
    jobs = ((i, a.k_steps, a.output) for i in indices)
    await rollout.run_jobs(a, ids, jobs, teacher=(TEACHER_ID, TEACHER_REV))


if __name__ == "__main__":
    asyncio.run(collect(rollout.arguments()))
