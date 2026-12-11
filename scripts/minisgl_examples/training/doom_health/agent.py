"""Descriptor, thinker and actor for the Health Gathering H+Delta protocol."""

from __future__ import annotations

import asyncio

import torch


class DoomPrompts:
    def __init__(self, llm, cfg):
        self.processor = llm.processor
        self.max_pixels = cfg.max_pixels
        actions = {
            "wait": "do nothing while the game continues.",
            "forward": "move forward in the direction you are facing.",
            "right": "turn your point-of-view character right.",
            "left": "turn your point-of-view character left.",
        }
        env_specific_hint = (
            "Your goal is to survive as long as possible. The damaging floor drains health, while "
            "health packs restore it. Use screen coordinates from the current (second) frame: a "
            "health pack left of center requires `left`, one right of center requires `right`, and "
            "a centered health pack requires `forward`. If none is visible, turn to search. The "
            "current frame overrides history."
        )
        action_info = "\n".join(
            f"- `{name}`: {description}" for name, description in actions.items()
        )
        assistant_turn_start = "<|im_start|>assistant\n<think>\n\n</think>\n"
        turn_end = "\n<|im_end|>\n"
        self.decision_names = ["continue", *actions]
        self.decision_token_ids = [llm.tokenizer.vocab[a] for a in self.decision_names]
        decision_options = ", ".join(f"`{a}`" for a in self.decision_names)
        self.eos_token_id = llm.tokenizer.vocab["<|im_end|>"]
        self.common_prompt = llm.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        "You will be playing a videogame called Doom from a first-person perspective. The "
                        "videogame requires that you observe the screen as image inputs and choose one of the "
                        f"following actions: {action_info}\n"
                        "Game time advances only when an environment action is executed; `continue` does not "
                        "advance it. Another instance of you will periodically read your reasoning to choose "
                        "its next action. This will happen repeatedly as the episode progresses.\n"
                        "Your thoughts should be compressed paragraphs because of time constraints - think "
                        "about what you should do in this situation, do not spend time double-checking "
                        "everything.\n"
                        f"{env_specific_hint}"
                    ),
                }
            ],
            add_generation_prompt=False,
        )
        self.history_init = assistant_turn_start + "Previous observations are listed below:\n"
        self.describer_init = (
            "First frame is previous; second is current. In one complete sentence of at most four "
            "words, report only the most important visible fact about health-pack position "
            "relative to screen center or its screen-space change. Left and right always mean "
            "screen coordinates. Do not infer, name, or explain the player's action. End with a "
            "period, then stop. Output no heading." + turn_end + assistant_turn_start
        )
        self.actor_init = (
            "These are the last two images (previous, then current). Use the current frame as the "
            "source of truth. Apply exactly: health pack left -> `left`; health pack right -> "
            "`right`; centered health pack -> `forward`; none visible -> turn to search. Say what "
            "you should do and choose action in one quick sentence."
            + turn_end
            + assistant_turn_start
            + "The next thing I should do is"
        )
        self.mailbox_bridge = turn_end + "<|im_start|>user\n"
        self.actor_probe_prompt = (
            "Use the current frame as the source of truth. Apply exactly: health pack left -> "
            "`left`;\n"
            "health pack right -> `right`; centered health pack -> `forward`; none visible -> turn "
            "to search.\n"
            "...\n"
            "**Actor:** I must now choose the action, based on the current game state (image) and "
            "the partial reasoning above.\n"
            f"My options are: {decision_options}. `continue` means keep reasoning without taking a "
            "game action yet.\n"
            "\n"
            "Action: `"
        )

    def get_image_dict(
        self, *images, without_eot: bool = False, end_previous_turn: bool = False
    ) -> dict[str, torch.Tensor]:
        """Convert image into a VLM-friendly dictionary of tensors that ends BEFORE eos"""
        input_dict = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": image} for image in images],
                }
            ],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": 65536, "longest_edge": self.max_pixels}},
        )
        eot_id = self.eos_token_id
        if without_eot:
            end_of_turn_pos = input_dict["input_ids"][0].tolist().index(eot_id)
            for field in ("input_ids", "mm_token_type_ids", "attention_mask"):
                input_dict[field] = input_dict[field][..., :end_of_turn_pos]
        if end_previous_turn:
            input_dict["input_ids"] = torch.cat(
                [input_dict["input_ids"].new_tensor([[eot_id]]), input_dict["input_ids"]], dim=1
            )
            input_dict["mm_token_type_ids"] = torch.cat(
                [
                    input_dict["mm_token_type_ids"].new_tensor([[0]]),
                    input_dict["mm_token_type_ids"],
                ],
                dim=1,
            )
            input_dict["attention_mask"] = torch.cat(
                [input_dict["attention_mask"].new_tensor([[1]]), input_dict["attention_mask"]],
                dim=1,
            )
        return input_dict


async def parallel(*jobs):
    group = asyncio.gather(*jobs, return_exceptions=True)
    try:
        results = await asyncio.shield(group)
    except BaseException:
        await asyncio.shield(group)
        raise
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


async def free_blocks(llm, blocks):
    await parallel(*(llm.free_block(block) for block in blocks))


async def choose_action(llm, prompting, prompt, history, delta, images, cfg):

    def tokenize(text):
        return llm.tokenizer(
            text, return_tensors="pt", add_special_tokens=False, padding="do_not_pad"
        )

    def visible_text(prediction):
        llm.emit(prediction)
        text = llm.tokenizer.decode([prediction.token])
        return "" if prediction.token == prompting.eos_token_id or "<|im_" in text else text

    def descriptor_will_stop(token, text, count):
        return (
            token.token == prompting.eos_token_id
            or "\n" in text
            or (count > 50 and "." in text)
            or (count >= cfg.description_length)
        )

    def thinker_will_stop(token, text):
        return token.token == prompting.eos_token_id or "<|im_end|>" in text

    context = [prompt, history, delta, images]
    probes = []
    (
        descriptor_prefix,
        descriptor_tail,
        bridge,
        thinker_prefix,
        thinker_tail,
        probe,
    ) = await parallel(*(llm.create_block() for _ in range(6)))
    round_blocks = [descriptor_prefix, descriptor_tail, bridge, thinker_prefix, thinker_tail, probe]
    try:
        (descriptor_start, thinker_start) = await parallel(
            llm(**tokenize(prompting.describer_init), cache_view=[*context, descriptor_prefix]),
            llm(**tokenize(prompting.actor_init), cache_view=[*context, thinker_prefix]),
        )
        descriptor_token = llm.greedy(descriptor_start, role="descriptor")
        thinker_token = llm.greedy(thinker_start, role="thinker")
        (descriptor_step, thinker_step, _) = await parallel(
            llm(
                [descriptor_token.token], cache_view=[*context, descriptor_prefix, descriptor_tail]
            ),
            llm([thinker_token.token], cache_view=[*context, thinker_prefix, thinker_tail]),
            llm(
                **tokenize(prompting.mailbox_bridge),
                cache_view=[*context, descriptor_prefix, bridge],
                return_logits=False,
            ),
        )
        description_pieces = [visible_text(descriptor_token)]
        thought_pieces = [visible_text(thinker_token)]
        descriptor_count = thinker_count = 1
        last_thinker_text = llm.tokenizer.decode([thinker_token.token])
        descriptor_token = llm.greedy(descriptor_step, role="descriptor")
        thinker_token = llm.greedy(thinker_step, role="thinker")
        next_checkpoint = cfg.readiness_interval
        mailbox_published = False
        descriptor_active = True
        while True:
            descriptor_text = (
                llm.tokenizer.decode([descriptor_token.token]) if descriptor_active else ""
            )
            thinker_text = llm.tokenizer.decode([thinker_token.token])
            descriptor_terminal = descriptor_active and descriptor_will_stop(
                descriptor_token, descriptor_text, descriptor_count + 1
            )
            thinker_terminal = thinker_will_stop(thinker_token, thinker_text)
            hard_limit = thinker_count + 1 >= cfg.thought_length
            checkpoint = (
                thinker_count >= next_checkpoint
                or "." in last_thinker_text
                or thinker_terminal
                or hard_limit
            )
            if checkpoint:
                next_thinker_tail = await llm.create_block()
                next_descriptor_tail = await llm.create_block() if descriptor_active else None
                round_blocks.extend(
                    block
                    for block in (next_descriptor_tail, next_thinker_tail)
                    if block is not None
                )
                descriptor_chain = (
                    [descriptor_prefix]
                    if descriptor_tail is None
                    else [descriptor_prefix, descriptor_tail]
                )
                shared_context = [*context, *descriptor_chain, bridge, thinker_prefix, thinker_tail]
                # The actor reads the published prefixes while each writer advances its own tail.
                checkpoint_jobs = []
                if descriptor_active:
                    checkpoint_jobs.append(
                        llm(
                            [descriptor_token.token],
                            cache_view=[*context, *descriptor_chain, next_descriptor_tail],
                        )
                    )
                checkpoint_jobs.extend(
                    (
                        llm([thinker_token.token], cache_view=[*shared_context, next_thinker_tail]),
                        llm(
                            **tokenize(prompting.actor_probe_prompt),
                            cache_view=[*shared_context, probe],
                        ),
                    )
                )
                checkpoint_results = await parallel(*checkpoint_jobs)
                if descriptor_active:
                    (descriptor_step, thinker_step, readiness_step) = checkpoint_results
                    description_piece = visible_text(descriptor_token)
                    description_pieces.append(description_piece)
                    descriptor_count += 1
                else:
                    (thinker_step, readiness_step) = checkpoint_results
                thought_piece = visible_text(thinker_token)
                thought_pieces.append(thought_piece)
                thinker_count += 1
                decision_logits = readiness_step.logits[prompting.decision_token_ids].float()
                force_action = thinker_terminal or hard_limit
                if force_action:
                    decision_logits[0] = -torch.inf
                decision_probs = decision_logits.softmax(0).cpu()
                decision_index = decision_probs.argmax().item()
                probabilities = dict(zip(prompting.decision_names, decision_probs.tolist()))
                llm.record_decision(readiness_step, prompting.decision_token_ids[decision_index])
                probes.append({"probabilities": probabilities, "forced_action": force_action})
                if decision_index != 0:
                    return (
                        decision_index - 1,
                        "".join(description_pieces),
                        "".join(thought_pieces),
                        probes,
                        round_blocks,
                    )
                if descriptor_tail is not None:
                    await llm.append_block(descriptor_prefix, descriptor_tail)
                await llm.append_block(thinker_prefix, thinker_tail)
                await parallel(
                    *(
                        llm.free_block(block)
                        for block in (descriptor_tail, thinker_tail, probe)
                        if block is not None
                    )
                )
                (descriptor_tail, thinker_tail) = (next_descriptor_tail, next_thinker_tail)
                if descriptor_active and descriptor_terminal:
                    await llm.append_block(descriptor_prefix, next_descriptor_tail)
                    await llm.free_block(next_descriptor_tail)
                    descriptor_tail = None
                    descriptor_active = False
                elif descriptor_active:
                    descriptor_token = llm.greedy(descriptor_step, role="descriptor")
                thinker_token = llm.greedy(thinker_step, role="thinker")
                last_thinker_text = thought_piece
                next_checkpoint += cfg.readiness_interval
                mailbox_published = True
                continue
            thinker_view = (
                [*context, descriptor_prefix, bridge, thinker_prefix, thinker_tail]
                if mailbox_published
                else [*context, thinker_prefix, thinker_tail]
            )
            if descriptor_active:
                (descriptor_step, thinker_step) = await parallel(
                    llm(
                        [descriptor_token.token],
                        cache_view=[*context, descriptor_prefix, descriptor_tail],
                    ),
                    llm([thinker_token.token], cache_view=thinker_view),
                )
                description_piece = visible_text(descriptor_token)
                description_pieces.append(description_piece)
                descriptor_count += 1
            else:
                thinker_step = await llm([thinker_token.token], cache_view=thinker_view)
            thought_piece = visible_text(thinker_token)
            thought_pieces.append(thought_piece)
            thinker_count += 1
            last_thinker_text = thinker_text
            if descriptor_active and descriptor_terminal:
                descriptor_active = False
            elif descriptor_active:
                descriptor_token = llm.greedy(descriptor_step, role="descriptor")
            thinker_token = llm.greedy(thinker_step, role="thinker")
    except BaseException:
        await free_blocks(llm, round_blocks)
        raise


async def commit_history(
    llm, prompting, prompt, history, delta, step, description, thought, action, outcome, cfg
):
    record = f"\nObservation: {description.strip()}\nThought: {thought.strip()}\nAction: {action}\nOutcome: {outcome}\n"
    inputs = llm.tokenizer(
        record, return_tensors="pt", add_special_tokens=False, padding="do_not_pad"
    )
    await llm(**inputs, cache_view=[prompt, history, delta], return_logits=False)
    consolidated = step % cfg.consolidation_steps == 0
    if consolidated:
        await llm.append_block(history, delta)
        await llm.free_block(delta)
    return consolidated
