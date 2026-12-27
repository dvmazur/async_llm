"""Writer pause protocol shared by teacher collection and fixed50 evaluation."""

PROTOCOL = "four_blocks_image_replace_suffix_probe_v2_pause_v1"
POST_BUDGET = 8192
OPEN = r"\boxed{"


def last_answer(text):
    """Last complete, nonempty box, including answers with nested braces."""
    start = text.rfind(OPEN)
    while start >= 0:
        body = start + len(OPEN)
        depth = 1
        for end in range(body, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if not depth:
                answer = text[body:end].strip()
                if answer:
                    return answer
                break
        start = text.rfind(OPEN, 0, start)
    return None


def prediction(row):
    """Validate a PAUSE run and score only text decoded from post-switch IDs."""
    if row["protocol"] != PROTOCOL or row["config"].get("pause") is not True:
        raise ValueError("Expected a PAUSE rollout")
    k = row["config"]["k_steps"]
    events = row["events"]
    changes = [e for e in events if e["event"] == "image_replaced"]
    if (
        k < 0
        or row["final_image"] != "after"
        or row["image_replaced"] != bool(k)
        or [e["thinker_tokens"] for e in changes] != ([k] if k else [])
    ):
        raise ValueError("Invalid PAUSE image boundary")
    cut = changes[0]["writer_tokens"] if k else 0
    writer = row["token_ids"]["writer"]
    if not 0 <= cut <= k or cut >= len(writer) or len(row["token_ids"]["thinker"]) < k:
        raise ValueError("Invalid PAUSE token counts")
    # The switch can split a multibyte character. Only decode the suffix during
    # generation, with the exact tokenizer that produced the tokens.
    if row["post_writer_tokens"] != len(writer) - cut:
        raise ValueError("Inconsistent PAUSE suffix length")
    checkpoints = [e for e in events if e["event"] in ("writer_paused", "writer_resumed")]
    if checkpoints:
        if not k or [e["event"] for e in checkpoints] != ["writer_paused", "writer_resumed"]:
            raise ValueError("Unpaired writer pause")
        pause, resume = checkpoints
        reminders = [e for e in events if e["event"] == "writer_reminder"]
        if (
            len(reminders) != 1
            or not events.index(pause)
            < events.index(changes[0])
            < events.index(reminders[0])
            < events.index(resume)
            or pause["reason"] not in ("box", "eos")
            or not 0 <= pause["thinker_tokens"] <= k
            or pause["writer_tokens"] != cut
            or any(
                (e["thinker_tokens"], e["writer_tokens"]) != (k, cut)
                for e in (reminders[0], resume)
            )
        ):
            raise ValueError("Writer advanced during pause or missed immediate reminder")
    answer = last_answer(row["writer_after"])
    reason = row["stop_reason"]
    if (
        reason not in ("eos", "post_box", "writer_limit")
        or row["hit_eos"] != (reason == "eos")
        or (reason == "post_box" and (not checkpoints or answer is None))
    ):
        raise ValueError("Inconsistent PAUSE termination")
    return answer
