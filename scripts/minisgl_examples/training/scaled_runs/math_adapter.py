from minisgl_examples.training.scaled_runs.math500_common import INSTRUCTIONS


def student_example(teacher, tok):
    """Retokenize both generated segments; rebuild prompt/output cache writes in the student's vocabulary."""
    k = teacher["k_steps"]
    first, second = teacher["problem_shards"]
    prompt = INSTRUCTIONS + (first + second if k == 0 else first)
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    batches, targets, lengths = [], [], [0, 0]

    def emit(kind, ids, dest, view, label=-100):
        if not ids:
            raise ValueError("Empty cache write")
        req = {
            "input_ids": ids,
            "write_to": dest,
            "write_start": lengths[dest],
            "cache_view": [[b, lengths[b]] for b in view],
        }
        batches.append({"kind": kind, "step": len(batches), "requests": [req]})
        lengths[dest] += len(ids)
        targets.extend([-100] * (len(ids) - 1) + [label])

    prompt_ids = encode(prefix)
    emit("prefill", prompt_ids[:-1], 0, [0])
    previous = prompt_ids[-1]
    early = encode(teacher["text_before_delivery"])
    late = encode(teacher["text_after_delivery"])
    if teacher["ended_with_eos"]:
        late.append(tok.eos_token_id)
    for token in early:
        emit("decode", [previous], 1, [0, 1], token)
        previous = token
    if k > 0 and teacher["injection_trace_step"] is not None:
        emit("decode", [previous], 1, [0, 1])
        correction = encode("\n\nADDITIONAL INFORMATION: " + second + "\n\n")
        emit("prefill", correction, 0, [0])
        emit(
            "prefill",
            encode(" ... [SYSTEM: additional user input detected]\n"),
            1,
            [0, 1],
            late[0] if late else -100,
        )
        if late:
            previous, late = late[0], late[1:]
    for token in late:
        emit("decode", [previous], 1, [0, 1], token)
        previous = token
    return {
        "trace": {"format_version": 2, "batches": batches, "steps": len(batches), "updates": []},
        "targets": targets,
    }
