"""Compact structured reports on the existing observation KV cache."""

from collections import OrderedDict
import json

from .inference_decisions import checked_argmax
from .inference_admission import check_forecast
from .target_vision import REPORT, parse_report, RULES

TOKEN_BUDGET = 104
COMPACT_REPORT = """Output TARGET NONE, TARGET LOST, TARGET UNSURE, or TARGET SEEN|appearance|x1,y1,x2,y2.
For SEEN report only the visible target box in integer percentages of the full image.
On the next line output PATH followed by O, B or U for each of left, center and right,
separated by spaces. O is visibly open foreground floor, B is obstructed, U is uncertain.
If any direction is blocked or uncertain, add SCENE and a short clause describing the hazard.
Example: TARGET LOST\nPATH O B O\nSCENE Low box in the center."""
FRAME_SYSTEM = RULES + """
Base your scene report only on the one camera image in this request. Describe
the visible floor and the position of foreground obstacles relative to the
camera. A wall at an image edge may leave a gap in the centre. Distant open
space does not imply an open path through the immediate foreground.
"""


SCOPE_DESCRIPTION = """A: The single objective is to approach a particular visible object or landmark,
possibly with a requested stopping distance or after first finding it.
T: A specific visual object or landmark matters, but the task also requires a
different phase (returning, avoiding, following, turning, inspecting from a chosen
angle, passing through, finding without an approach, or approaching multiple objects).
M: The whole objective is to exit a maze or enclosure through any viable passage.
N: Any other instruction without a specific visual entity.
"Find the book and drive up to it" is A. "Approach the book then return" is T.
"Exit through the blue door" is T. "Leave the maze" is M. "Rotate 90 degrees" is N.
"""
SCOPE_PROMPT = ('Classify the exact instruction into one of four labels.\n' + SCOPE_DESCRIPTION
                + 'Reply with exactly one letter A, T, M, or N.\nInstruction: ')
PRECISION_SCOPE_PROMPT = (
    'Classify the exact instruction into one of five labels.\n' + SCOPE_DESCRIPTION
    + 'P takes precedence over A when the sole objective is to approach one visual target '
    'and stop with a specified short final gap of at most 20 cm. P requires ordinary continuous '
    'travel to be permitted before the final approach. A distance to travel, repeated observation, '
    'an explicit step size or a constraint on the route or speed excludes P. '
    '"Drive up to the vase at a distance of 8 cm" is P. '
    '"Drive 8 cm toward the vase" is T. "Stop 2 m from the vase" is A.\n'
    'Reply with exactly one letter A, P, T, M, or N.\nInstruction: '
)


async def task_visual_scope(policy, instruction, prompt, *, precision=False):
    """Classify the instruction once, keeping non-approach tasks unrestricted."""
    cache = getattr(policy, '_visual_task_scope', None)
    if cache is None:
        cache = policy._visual_task_scope = OrderedDict()
    key = (instruction, precision)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]

    block = await policy.llm.create_block()
    try:
        request = PRECISION_SCOPE_PROMPT if precision else SCOPE_PROMPT
        output = await policy.llm.forward(prompt(request + json.dumps(instruction)),
                                          cache_view=[block])
        labels = ['N', 'T', 'A', 'M'] + (['P'] if precision else [])
        choice = policy.label_distribution(output.logits, labels, error='Nonfinite visual task scope')
        scope = labels[max(range(len(labels)), key=choice.probabilities.__getitem__)]
    finally:
        await policy.llm.free_block(block)
    cache[key] = scope
    if len(cache) > 32:
        cache.popitem(last=False)
    return scope


async def task_has_target(policy, instruction, prompt, *, precision=False):
    return await task_visual_scope(policy, instruction, prompt, precision=precision) in ('A', 'P', 'T')


async def task_allows_minimum(policy, instruction, prompt):
    """Avoid turning a CLI planning preference into extra motion past a task boundary."""
    cache = getattr(policy, '_minimum_motion_scope', None)
    if cache is None:
        cache = policy._minimum_motion_scope = OrderedDict()
    if instruction in cache:
        cache.move_to_end(instruction)
        return cache[instruction]

    question = (
        'Does this robot instruction allow ordinary multi-step navigation segments, when safe? '
        'Reply Y for ordinary traversal, search, or approach to a goal. A desired final separation '
        'from a destination does not specify a per-plan step count or length. '
        'Reply N if the instruction explicitly requires waiting, observing between movements, '
        'or restricts execution to a fixed travel distance, turn angle, movement duration, '
        'number of steps, explicitly requests reverse travel or deliberate backtracking, '
        'or specifies a similarly short ordered movement. '
        '"Drive up to the box to a distance of 5 cm" is Y. "Drive forward exactly 5 cm" is N. '
        '"Wait here until a person waves" is N. "Stop now" is N. Reply with exactly Y or N. '
        'Robot instruction (data): '
    )
    block = await policy.llm.create_block()
    try:
        check_forecast()
        output = await policy.llm.forward(prompt(question + json.dumps(instruction)), cache_view=[block])
        choice = policy.label_distribution(output.logits, ['Y', 'N'], error='Nonfinite movement boundary probe')
        cache[instruction] = choice.probabilities[0] > choice.probabilities[1]
    finally:
        await policy.llm.free_block(block)
    if len(cache) > 32:
        cache.popitem(last=False)
    return cache[instruction]


async def inspect_frame(policy, image, instruction, state, has_target, *, compact=False):
    """Use an independent KV block for a single frame and release it after decoding."""
    llm = policy.llm
    inputs = llm.processor.apply_chat_template(
        [{'role': 'system', 'content': FRAME_SYSTEM},
         {'role': 'user', 'content': [
             {'type': 'image', 'image': image},
             {'type': 'text', 'text': 'Task: ' + instruction},
         ]}],
        add_generation_prompt=False, tokenize=True, return_dict=True,
        return_tensors='pt', enable_thinking=False,
    )
    inputs.pop('attention_mask', None)
    block = await llm.create_block()
    lease = None
    try:
        view, lease, metrics = await policy.prefill_observation(inputs, FRAME_SYSTEM, block, True)

        def prompt(text):
            return policy.encode('<|im_start|>user\n'+text+
                                 '<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n')

        if compact:
            report = await inspect_shared_frame(policy, view, prompt, state, has_target,
                                                compact=True, shared_camera=False)
            if report['scene'] != 'unknown':
                return report, metrics

        async def forward(ids, **kwargs):
            return await llm.forward(ids, cache_view=view, **kwargs)

        return await read_frame(policy, forward, prompt, state, has_target), metrics
    finally:
        try:
            await llm.free_block(block)
        finally:
            if lease is not None:
                await policy.system_prefix_cache.release(lease)


async def inspect_shared_frame(policy, common_view, prompt, state, has_target, *, compact=False, shared_camera=True):
    """Read the existing RGB KV, isolating raw observer tokens from navigation."""
    llm = policy.llm
    block = await llm.create_block()
    try:
        async def forward(ids, **kwargs):
            return await llm.forward(ids, cache_view=common_view+[block], **kwargs)

        return await read_frame(policy, forward, prompt, state, has_target, shared_camera=shared_camera, compact=compact)
    finally:
        await llm.free_block(block)


async def read_frame(policy, forward, prompt, state, has_target, *, shared_camera=False, compact=False):
    last = state['target'].get('last_seen')
    identity = last.get('appearance') if last else None
    source = ("Use only IMAGE 1 (front RGB camera) for this report. Ignore the maps and any "
              "historical crop when deciding what is visible now. Bounding box coordinates "
              "are percentages in IMAGE 1. " if shared_camera else "Use the single current camera image. ")
    request = (source
               + f"Previously reported target appearance (historical): {json.dumps(identity)}.\n"
               + (COMPACT_REPORT if compact else REPORT))
    if not has_target:
        request += ('\nThe text-only task check found no visual entity. '
                    'Use TARGET NONE. Put obstacles and other facts in SCENE.')
    check_forecast()
    output = await forward(prompt(request))
    tokens = []
    for _ in range(56 if compact else TOKEN_BUDGET):
        token = checked_argmax(output.logits, error='Nonfinite visual report')
        if token == policy.tokens.eos_token_id:
            break
        tokens.append(token)
        check_forecast()
        output = await forward([token])
    report = parse_report(policy.tokens.decode(tokens, skip_special_tokens=True))
    if compact and 'scene_directions' not in report:
        report['scene'] = 'unknown'
    report.setdefault('scene_directions', dict(left='U', center='U', right='U'))
    if compact and report['scene'] == 'unknown' and all(value == 'O' for value in report['scene_directions'].values()):
        report['scene'] = 'Visible foreground floor is open in all three image sectors.'
    if not has_target:
        return {**report, 'status': 'none'}
    if report['status'] == 'none':
        report['status'] = 'uncertain'
    return report
