"""Play one Health Gathering episode using the H+Delta agent."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .environment import ACTIONS, frame_hash, provenance, save_frame, snapshot


def assess(data):
    steps = data["steps"]
    recoveries = sum(row["health_after"] > row["health_before"] for row in steps)
    consolidated = sum(row["consolidated"] for row in steps)
    h_used = any(row["h_before"] > data["initial_h_tokens"] for row in steps)
    alive = bool(steps) and not steps[-1]["dead"]
    return {
        "health_recoveries": recoveries,
        "alive": alive,
        "consolidations": consolidated,
        "consolidated_h_read": h_used,
        "goal_achieved": recoveries >= 1 and alive and consolidated >= 1 and h_used,
        "actions": len(steps),
        "return": steps[-1]["return"] if steps else 0.0,
        "final_health": steps[-1]["health_after"] if steps else None,
    }


async def run_episode(port, cfg, environment, output, *, control="normal"):
    """Run the agent on consecutive frame pairs, advancing Doom once per chosen action."""
    from .agent import DoomPrompts, choose_action, commit_history, free_blocks, parallel

    if control not in {"normal", "mirror", "blank"}:
        raise ValueError("Use normal, mirror, or blank control")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    observation, _ = environment.reset(seed=cfg.seed)
    previous = current = observation["screen"].copy()
    save_frame(current, output / "frames/000.png")
    initial_state = snapshot(environment)
    prompting = DoomPrompts(port, cfg)
    for name, token in zip(prompting.decision_names, prompting.decision_token_ids, strict=True):
        if port.tokenizer.encode(name, add_special_tokens=False) != [token]:
            raise ValueError(f"Action must have exactly one token: {name}")
    prompt, history, images, delta = await parallel(*(port.create_block() for _ in range(4)))
    persistent = [prompt, history, images, delta]
    steps = []
    events = []

    def encode(text):
        return port.tokenizer(text, return_tensors="pt", add_special_tokens=False)

    def event(name, step, **extra):
        trace = port.recorded.get_trace()
        events.append(
            {
                "event": name,
                "step": step,
                "trace_step": trace.steps,
                "trace_rows": trace.num_tokens,
                "blocks": [
                    {
                        "id": b.block_id,
                        "tokens": b.num_tokens,
                        "mrope_span": getattr(b, "mrope_span", b.num_tokens),
                    }
                    for b in persistent
                ],
                **extra,
            }
        )

    try:
        await port(**encode(prompting.common_prompt), cache_view=[prompt], return_logits=False)
        await port(
            **encode(prompting.history_init), cache_view=[prompt, history], return_logits=False
        )
        initial_h_tokens = history.num_tokens
        for step in range(1, cfg.max_actions + 1):
            port.step = step
            before = snapshot(environment)
            h_before = history.num_tokens
            delta_before = delta.num_tokens
            await port.free_block(images)
            pair = (previous, current)
            if control == "mirror":
                pair = tuple(frame[:, ::-1].copy() for frame in pair)
            elif control == "blank":
                pair = tuple(frame.copy() for frame in pair)
                for frame in pair:
                    frame.fill(0)
            await port(
                **prompting.get_image_dict(*pair, without_eot=True, end_previous_turn=True),
                cache_view=[prompt, history, delta, images],
                return_logits=False,
            )
            event(
                "observation",
                step,
                previous_frame_hash=frame_hash(previous),
                current_frame_hash=frame_hash(current),
                model_pixel_hashes=[frame_hash(f) for f in pair],
            )
            temporary = None
            try:
                action_id, description, thought, probes, temporary = await choose_action(
                    port, prompting, prompt, history, delta, images, cfg
                )
                observation, reward, terminated, truncated, _ = environment.step(action_id)
                after = snapshot(environment)
                action = ACTIONS[action_id]
                event("env_action", step, action=action, probes=probes, health=after["health"])
                consolidated = await commit_history(
                    port,
                    prompting,
                    prompt,
                    history,
                    delta,
                    step,
                    description,
                    thought,
                    action,
                    f"reward={reward:+.2f}, done={terminated or truncated}",
                    cfg,
                )
                if consolidated:
                    event("delta_to_h", step)
                save_frame(observation["screen"], output / f"frames/{step:03d}.png")
                row = {
                    "step": step,
                    "action": action,
                    "action_id": int(action_id),
                    "description": description,
                    "thought": thought,
                    "probes": probes,
                    "health_before": before["health"],
                    "health_after": after["health"],
                    "game_tick": after["game_tick"],
                    "return": after["return"],
                    "reward": float(reward),
                    "dead": after["dead"],
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "previous_frame_hash": frame_hash(previous),
                    "current_frame_hash": frame_hash(current),
                    "next_frame_hash": frame_hash(observation["screen"]),
                    "h_before": h_before,
                    "delta_before": delta_before,
                    "h_after": history.num_tokens,
                    "delta_after": delta.num_tokens,
                    "consolidated": consolidated,
                }
                steps.append(row)
                print(
                    f"step={step} action={action} health={before['health']}->{after['health']} "
                    f"H={history.num_tokens} Delta={delta.num_tokens}",
                    flush=True,
                )
            finally:
                if temporary is not None:
                    await free_blocks(port, temporary)
            if terminated or truncated:
                stop_reason = "death" if after["dead"] else "episode_end"
                break
            partial = {"steps": steps, "initial_h_tokens": initial_h_tokens}
            if step >= cfg.min_actions and assess(partial)["goal_achieved"]:
                stop_reason = "health_recovered"
                break
            if history.num_tokens + delta.num_tokens >= cfg.history_token_limit:
                stop_reason = "history_limit"
                break
            previous, current = current, observation["screen"].copy()
        else:
            stop_reason = "action_budget"
        prompts = {
            name: getattr(prompting, name)
            for name in (
                "common_prompt",
                "history_init",
                "describer_init",
                "actor_init",
                "mailbox_bridge",
                "actor_probe_prompt",
            )
        }
        data = {
            "setup": asdict(cfg),
            "control": control,
            "steps": steps,
            "events": events,
            "initial_state": initial_state,
            "initial_h_tokens": initial_h_tokens,
            "prompts": prompts,
            "stop_reason": stop_reason,
            "provenance": provenance(),
        }
        data["assessment"] = assess(data)
        return data
    finally:
        await free_blocks(port, persistent)


def paired_role_decodes(trace, samples):
    """Count decode batches whose two output blocks predict labeled tokens for different roles."""
    roles = {sample["row"]: sample["role"] for sample in samples}
    paired = 0
    end = 0
    for batch in trace.batches:
        writers = {}
        for request in batch.requests:
            end += len(request.input_ids)
            if batch.kind == "decode":
                writers[roles.get(end - 1)] = request.write_to
        if (
            "descriptor" in writers
            and "thinker" in writers
            and writers["descriptor"] != writers["thinker"]
        ):
            paired += 1
    if not paired:
        raise ValueError(
            "Expected a shared decode batch with distinct descriptor and thinker writes"
        )
    return paired
