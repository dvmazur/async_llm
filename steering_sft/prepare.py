"""Freeze an exact, balanced sample of completed teacher rollouts."""

import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import DATA_SHA, POSITIONS, PROTOCOL, TEACHER_ID, TEACHER_REV, catalog, digest
from minisgl_examples.training.image_steering import pause
from upstream_score import boxed, equivalent


def read_trace(raw):
    try:
        import orjson
    except ImportError:
        return json.loads(raw)
    return orjson.loads(raw)


def aligned(row):
    trace = row["trace"]
    targets = row["targets"]
    roles = {value: key for key, value in row["role_blocks"].items()}
    streams = {"thinker": [], "writer": []}
    if trace["format_version"] != 2 or set(roles.values()) != set(streams):
        raise ValueError("Invalid trace format or role blocks")
    offset = 0
    for batch in trace["batches"]:
        for request in batch["requests"]:
            end = offset + len(request["input_ids"])
            role = roles.get(request["write_to"])
            for index in range(offset, end):
                token = targets[index]
                if token == -100:
                    continue
                if role is None or token < 0 or not math.isfinite(row["logprobs"][index]):
                    raise ValueError("Invalid sampled target")
                streams[role].append(token)
            offset = end
    if (
        offset != len(targets)
        or offset != len(row["logprobs"])
        or not streams["writer"]
        or streams != row["token_ids"]
    ):
        raise ValueError("Misaligned sampled tokens")
    return offset


def eligible(row, task, idx, aliases, *, use_pause=False):
    k = row["config"]["k_steps"]
    name = str(row["model"])
    model_id = row.get("model_id")
    if model_id is not None and model_id != TEACHER_ID:
        raise ValueError(f"Wrong recorded teacher: {model_id}")
    if not (
        model_id == TEACHER_ID
        or TEACHER_ID.split("/")[-1].lower() in name.lower()
        or TEACHER_REV in name
        or name in aliases
    ):
        raise ValueError(f"Unknown teacher path {name}")
    if row.get("model_revision") != TEACHER_REV:
        raise ValueError("Wrong recorded teacher revision")
    if (
        row["dataset_sha256"] != DATA_SHA
        or row["protocol"] != (pause.PROTOCOL if use_pause else PROTOCOL)
        or row["config"].get("pause", False) is not use_pause
        or row["id"] != task["id"]
        or row["idx"] != idx
        or row["sample_seed"] != 42 + idx
        or row["config"].get("unrecorded")
        or k not in POSITIONS
        or any(
            row["labels"][key] != task[key] for key in ("answer_after", "answer_before", "choices")
        )
    ):
        raise ValueError("Dataset, protocol, seed, labels or identity mismatch")
    if use_pause:
        answer = pause.prediction(row)
        if row["stop_reason"] == "writer_limit":
            return "writer_limit"
        if not equivalent(answer, task["answer_after"], task["choices"]):
            return "wrong_or_missing_answer"
        return "eligible"
    if row["hit_eos"] is not True:
        return "no_writer_eos"
    events = [e["thinker_tokens"] for e in row["events"] if e["event"] == "image_replaced"]
    if k > 0 and not events and row["image_replaced"] is False and row["final_image"] == "before":
        return "no_switch"
    if (
        events != ([k] if k else [])
        or row["image_replaced"] is not bool(k)
        or row["final_image"] != "after"
    ):
        raise ValueError("Inconsistent image or event position")
    if not equivalent(boxed(row["generated_text"]), task["answer_after"], task["choices"]):
        return "wrong_or_missing_answer"
    return "eligible"


def balanced(candidates, positions, seed):
    """Match as many distinct task IDs as possible, then fill remaining K slots."""
    by_k = {k: {} for k in positions}
    for r in candidates:
        by_k[r["k"]][r["id"]] = r
    quota = min(map(len, by_k.values()))
    if quota == 0:
        raise ValueError(
            f"No balanced set yet. Eligible counts: { {k: len(v) for k, v in by_k.items()} }"
        )

    def rank(*parts):
        return digest(":".join(map(str, (seed, *parts))).encode())

    groups = {k: [] for k in positions}
    ids = sorted(set().union(*by_k.values()), key=lambda sid: rank(sid))

    def assign(sid, visited):
        for k in sorted(positions, key=lambda k: rank(sid, k)):
            if k in visited or sid not in by_k[k]:
                continue
            visited.add(k)
            if len(groups[k]) < quota:
                groups[k].append(sid)
                return True
            for index, previous in enumerate(groups[k]):
                if assign(previous, visited):
                    groups[k][index] = sid
                    return True
        return False

    for sid in ids:
        assign(sid, set())
    count = Counter(sid for group in groups.values() for sid in group)
    for k in positions:
        spare = set(by_k[k]).difference(groups[k])
        extra = sorted(spare, key=lambda sid: (count[sid], rank(k, sid)))[: quota - len(groups[k])]
        groups[k].extend(extra)
        count.update(extra)
    return [by_k[k][sid] for k in positions for sid in groups[k]]


def prepare(args):
    import math_verify  # noqa: F401 -- fail before scanning if the scorer is unavailable.

    tasks, fixed = catalog()
    table = {r["id"]: (i, r) for i, r in enumerate(tasks)}
    held = set(fixed)
    use_pause = getattr(args, "pause", False)
    positions = [k for k in POSITIONS if k or args.include_k0]
    if getattr(args, "positions", None):
        if not use_pause or not args.all_successful or args.include_k0:
            raise ValueError("--positions requires --pause --all-successful without --include-k0")
        positions = sorted(set(args.positions))
    paths = set()
    for root in args.traces:
        if not root.is_dir():
            raise ValueError(f"Expected trace directory: {root}")
        paths.update(p.resolve() for p in root.rglob("*.json") if p.stem in table)
    if not paths:
        raise ValueError("No finalized <dataset-id>.json files under the supplied roots")
    candidates = {}
    seen = {}
    conflicts = set()
    skipped = []
    counts = defaultdict(Counter)
    for i, path in enumerate(sorted(paths)):
        if path.stem in held:
            continue
        try:
            raw = path.read_bytes()
            sha = digest(raw)
            row = read_trace(raw)
            del raw
            idx, task = table[path.stem]
            k = row["config"]["k_steps"]
            if path.parent.name.startswith("k_") and path.parent.name != f"k_{k}":
                raise ValueError("Directory/record position mismatch")
            key = path.stem, k
            if key in seen:
                if seen[key] != sha:
                    conflicts.add(key)
                continue
            status = eligible(row, task, idx, args.teacher_alias, use_pause=use_pause)
            seen[key] = sha
            counts[k][status] += 1
            if status == "eligible" and k in positions:
                n = aligned(row)
                candidates[key] = dict(
                    id=path.stem,
                    idx=idx,
                    k=k,
                    path=str(path),
                    sha256=sha,
                    rows=n,
                    tokens=sum(map(len, row["token_ids"].values())),
                )
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            skipped.append(dict(path=str(path), reason=str(exc)))
        finally:
            row = None
        if (i + 1) % 100 == 0:
            print(f"Inspected {i + 1}/{len(paths)}", flush=True)
    for key in conflicts:
        candidates.pop(key, None)
    positive = [r for r in candidates.values() if r["k"] > 0]
    all_successful = getattr(args, "all_successful", False)
    if all_successful:
        chosen = sorted(candidates.values(), key=lambda r: (r["k"], r["id"]))
        if {r["k"] for r in chosen} != set(positions):
            raise ValueError(
                f"Each requested K needs at least one successful trace. Counts: {dict(counts)}. "
                f"First invalid file: {skipped[:1]}"
            )
    else:
        chosen = balanced(positive, POSITIONS[1:], args.seed)
    if args.include_k0 and not all_successful:
        quota = len(chosen) // 6
        zeros = [r for r in candidates.values() if r["k"] == 0]
        if len(zeros) < quota:
            raise ValueError(
                f"Only {len(zeros)} eligible K=0 files for the comparison quota {quota}"
            )
        used = {r["id"] for r in chosen}
        zeros.sort(key=lambda r: (r["id"] not in used, digest(f"{args.seed}:{r['id']}".encode())))
        chosen.extend(zeros[:quota])
    return dict(
        version=3,
        teacher_model_id=TEACHER_ID,
        teacher_revision=TEACHER_REV,
        created_utc=datetime.now(timezone.utc).isoformat(),
        dataset_sha256=DATA_SHA,
        protocol=pause.PROTOCOL if use_pause else PROTOCOL,
        seed=args.seed,
        positions=positions,
        heldout_ids=fixed,
        pool_tasks=463,
        scanned_paths=len(paths),
        counts=counts,
        skipped=skipped,
        conflicts=sorted(conflicts),
        eligible_by_k=dict(Counter(k for sid, k in candidates)),
        selection="all_successful" if all_successful else "balanced",
        selected_by_k=dict(Counter(r["k"] for r in chosen)),
        per_k=None if all_successful else len(chosen) // len(positions),
        unique_tasks=len({r["id"] for r in chosen}),
        records=chosen,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-alias", action="append", default=[])
    parser.add_argument("--include-k0", action="store_true")
    parser.add_argument("--pause", action="store_true", help="Accept only verified PAUSE traces")
    parser.add_argument("--positions", type=int, choices=POSITIONS[1:], nargs="+",
                        help="Restrict --pause --all-successful to specific positive K values")
    parser.add_argument(
        "--all-successful", action="store_true", help="Keep all eligible traces without K quotas"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new manifest path")
    data = prepare(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as f:
        try:
            f.write(json.dumps(data, ensure_ascii=False, indent=2).encode())
            f.flush()
            os.link(f.name, args.out)
        finally:
            os.unlink(f.name)
    print(
        f"{len(data['records'])} rollouts, {data['unique_tasks']} tasks, "
        f"selected by K: {data['selected_by_k']}; "
        f"{len(data['skipped'])} invalid files, {len(data['conflicts'])} conflicting pairs"
    )


if __name__ == "__main__":
    main()
