"""Combine named PyDL inputs into train and validation trace-replay datasets."""

import gzip
import importlib
import json
import random
import shutil
import tempfile


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))


def rows(path):
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        data = json.loads(path.read_text())
        yield from data["examples"] if isinstance(data, dict) else data


def adapter(spec):
    module, func = spec.split(":")
    return getattr(importlib.import_module(module), func)


def example(row, tok):
    if "trace" in row and "targets" in row:
        return {key: row[key] for key in ("trace", "targets")}
    encode = lambda s: list(tok.encode(s, add_special_tokens=False))
    if "messages" in row:
        messages = row["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError("Chat training needs a final assistant turn")
        kwargs = {"tokenize": True, "enable_thinking": False}
        prefix = list(tok.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs))
        ids = list(tok.apply_chat_template(messages, add_generation_prompt=False, **kwargs))
        if ids[: len(prefix)] != prefix:
            raise ValueError("Chat template changes the prompt boundary; supply a dataset adapter")
    elif "prompt" in row and "completion" in row:
        prefix = encode(row["prompt"])
        ids = prefix + encode(row["completion"])
    else:
        prefix = []
        ids = encode(row["text"])
    if tok.eos_token_id is not None and (not ids or ids[-1] != tok.eos_token_id):
        ids.append(tok.eos_token_id)
    labels = [-100 if i < len(prefix) else token for i, token in enumerate(ids) if i]
    if not any(t != -100 for t in labels):
        raise ValueError("Example has no supervised next tokens")
    request = {"input_ids": ids[:-1], "write_to": 0, "write_start": 0, "cache_view": [[0, 0]]}
    return {
        "trace": {
            "format_version": 2,
            "batches": [{"kind": "prefill", "step": 0, "requests": [request]}],
            "steps": 1,
            "updates": [],
        },
        "targets": labels,
    }


def split(ids, qualified, config):
    all_ids, good = set(ids), set(qualified)
    if not all_ids:
        raise ValueError("Empty dataset")
    f = config["validation_fraction"]
    if not 0 <= f < 1:
        raise ValueError("validation_fraction must be in [0,1)")
    rng = random.Random(config["seed"])
    val = set(rng.sample(sorted(good), round(len(good) * f)))
    # With small strata, rounding may otherwise request more negatives than exist.
    n = round(len(all_ids) * f) - len(val)
    other = sorted(all_ids - good)
    val.update(rng.sample(other, min(n, len(other))))
    return all_ids - val, val


def index_answers(path):
    indexed = {}
    for row in rows(path):
        i = row["index"]
        if i in indexed or not isinstance(row["correct"], bool):
            raise ValueError(f"Duplicate ID or invalid correctness at {path}, ID {i!r}")
        indexed[i] = row
    return indexed


def paired(src, root, tok, config, emit):
    teacher, student = (root / src[k] for k in ("teacher", "student"))

    def groups(path):
        return {p.parent.relative_to(path).as_posix() for p in path.rglob("answers.json")}

    keys = groups(teacher)
    if not keys or keys != groups(student):
        raise ValueError(f"Mismatched rollout groups for {src['name']}")
    # Original vocab fingerprints remain useful for cross-model token-ID compatibility.
    vocab = [p / "vocab.sha256" for p in (teacher, student)]
    compatible = all(p.is_file() for p in vocab) and vocab[0].read_text() == vocab[1].read_text()
    convert = example if compatible else adapter(src["adapter"])
    eligible, datasets, ids = {}, {}, set()
    for key in sorted(keys):
        big, small = (index_answers(p / key / "answers.json") for p in (teacher, student))
        if big.keys() != small.keys() or any(
            big[i].get("answer") != small[i].get("answer") for i in big
        ):
            raise ValueError(f"Unaligned baselines for {key}")
        eligible[key] = {i for i in big if big[i]["correct"] and not small[i]["correct"]}
        datasets[key] = big, small
        ids.update(big)
    good = set.union(*eligible.values())
    train, val = split(ids, good, config)
    manifest = {
        "train": sorted(train),
        "test": sorted(val),
        "eligible_problems": len(good),
        "eligible_by_k": {k: len(v) for k, v in eligible.items()},
        "eligible_pairs": sum(map(len, eligible.values())),
    }
    for field, name in (("correct", "baseline"), ("final_box_correct", "baseline_final_box")):
        if not all(
            field in r for pair in datasets.values() for table in pair for r in table.values()
        ):
            continue
        manifest[name] = {role: {} for role in ("teacher", "small")}
        for k, pair in datasets.items():
            for role, table in zip(manifest[name], pair):
                manifest[name][role][k] = {
                    s: {
                        "total": len(ix & table.keys()),
                        "correct": sum(table[i][field] for i in ix & table.keys()),
                    }
                    for s, ix in (("train", train), ("test", val))
                }
    for key in sorted(keys, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)):
        seen = set()
        for row in rows(teacher / key / "traces.jsonl.gz"):
            i = row["dataset_index"]
            baseline = datasets[key][0].get(i)
            if (
                baseline is None
                or i in seen
                or row.get("correct", baseline["correct"]) != baseline["correct"]
                or row.get("answer", baseline.get("answer")) != baseline.get("answer")
            ):
                raise ValueError(f"Misaligned trace {key}/{i}")
            seen.add(i)
            if i in eligible[key]:
                emit(i, key, convert(row, tok), i in val)
        if seen != datasets[key][0].keys():
            raise ValueError(f"Incomplete traces in {key}")
    return manifest


def prepared(src, root, tok, config, emit):
    path = root / src["path"]
    convert = adapter(src["adapter"]) if "adapter" in src else example
    key = lambda n, r: r.get(src.get("id_field", "id"), n)
    ids = {key(n, row) for n, row in enumerate(rows(path))}
    train, val = split(ids, ids, config)
    count = 0
    for n, row in enumerate(rows(path)):
        i = key(n, row)
        emit(i, n, convert(row, tok), i in val)
        count += 1
    return {
        "train": sorted(train),
        "test": sorted(val),
        "eligible_pairs": count,
        "eligible_problems": len(ids),
    }


def prepare(config, root, output, tok):
    selected, manifests = [], {}
    with tempfile.TemporaryFile(mode="w+") as valid, output.open("w") as out:
        out.write('{"model":"teacher-distillation","examples":[')
        counts = [0, 0]
        for src in config["sources"]:
            name = src["name"]
            if name in manifests:
                raise ValueError(f"Duplicate source name {name}")

            def emit(i, group, record, is_validation):
                target = valid if is_validation else out
                if counts[is_validation]:
                    target.write(",")
                json.dump(record, target, ensure_ascii=False, allow_nan=False)
                counts[is_validation] += 1
                if not is_validation:
                    selected.append([name, i, group])

            loader = {"paired": paired, "examples": prepared}[src["format"]]
            manifests[name] = loader(src, root, tok, config, emit)
        if not selected:
            raise ValueError("No training examples qualified")
        out.write('],"validation_examples":[')
        valid.seek(0)
        shutil.copyfileobj(valid, out)
        out.write("]}")
    primary = config.get("primary_dataset") or next(iter(manifests))
    manifest = dict(
        manifests[primary],
        datasets=manifests,
        primary_dataset=primary,
        total_eligible_pairs=sum(s["eligible_pairs"] for s in manifests.values()),
    )
    return selected, manifest
