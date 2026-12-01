"""Compact only the model-facing copy of older navigation evidence."""

from collections import Counter
import math


def _target_evidence(report):
    visual = report.get("visual_state") or {}
    target = visual.get("target") or {}
    evidence = report.get("evidence") or ""
    visible = (target.get("status") == "visible" or visual.get("relevant_visible") is True
               or evidence.startswith(("Target seen in", "TARGET PRESENT")))
    return target.get("last_seen") or visual.get("last_seen"), visible


def _needs_full_history(state):
    target = (state.get("temporal_visual_state") or {}).get("target") or {}
    if target.get("status") in ("visible", "none"):
        return False
    if target.get("last_seen"):
        return True
    return any(any(_target_evidence(report))
               for report in state.get("motion_visual_memory") or []
               if isinstance(report, dict))


def _compact_path(context):
    path = context.get("recent_trajectory")
    if not isinstance(path, list) or len(path) <= 6:
        return
    selected = [path[0]]
    for index in range(1, len(path) - 3):
        a, b, c = selected[-1], path[index], path[index + 1]
        dx, dy = c[0] - a[0], c[1] - a[1]
        span = math.hypot(dx, dy)
        if span == 0 or abs(dx * (b[1] - a[1]) - dy * (b[0] - a[0])) / span > .02:
            selected.append(b)
    path_short = selected + path[-3:]
    if len(path_short) < len(path):
        context["recent_trajectory"] = path_short
        context["trajectory_sampling"] = "Historical path simplified to 2 cm; start, end, and recent steps retained."


def _compact_actions(container, key):
    rows = container.get(key)
    if not isinstance(rows, list) or len(rows) < 5 or not all(isinstance(row, dict) for row in rows):
        return
    completed = {"completed", "duration_complete", "distance_complete", "angle_complete"}
    kept = [rows[0]]
    for index in range(1, len(rows) - 2):
        row = rows[index]
        if row.get("outcome") not in completed or row.get("action") != rows[index - 1].get("action"):
            kept.append(row)
    kept.extend(rows[-2:])
    if len(kept) < len(rows):
        container[key] = kept
        container[key + "_omitted_repeated_successes"] = len(rows) - len(kept)


def _compact_visual(state):
    rows = state.get("motion_visual_memory")
    if not isinstance(rows, list) or len(rows) <= 2:
        return
    kept = []
    seen = set()
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if not isinstance(row, dict):
            kept.append(row)
            continue
        last_seen, visible = _target_evidence(row)
        last_seen = last_seen or {}
        key = (last_seen.get("frame_id"), last_seen.get("stamp"), row.get("evidence"))
        if index >= len(rows) - 2 or (visible and key not in seen):
            kept.append(row)
            if visible:
                seen.add(key)
    if len(kept) < len(rows):
        state["motion_visual_memory"] = list(reversed(kept))
        state["older_scene_reports_omitted"] = len(rows) - len(kept)


def _compact_plans(memory):
    plans = memory.get("recent_plans")
    if not isinstance(plans, list) or len(plans) <= 2 or not all(isinstance(row, dict) for row in plans):
        return
    kept = []
    omitted = Counter()
    failures = set()
    for row in reversed(plans[:-2]):
        outcome = row.get("outcome")
        key = (tuple(row.get("planned") or []), outcome)
        if outcome not in ("completed", "duration_complete") and key not in failures:
            kept.append(row)
            failures.add(key)
        else:
            omitted[str(outcome)] += 1
    if omitted:
        memory["recent_plans"] = list(reversed(kept)) + plans[-2:]
        memory["omitted_older_plan_counts_by_outcome"] = dict(omitted)


def compact_strategy5_history(state):
    """Keep full history when recent evidence cannot confirm a past target sighting."""
    if _needs_full_history(state):
        return state, "target_unconfirmed"

    return _compact_history(state)


def _compact_history(state):
    compact = dict(state)
    context = dict(state.get("task_context") or {})
    memory = dict(state.get("maneuver_memory") or {})
    _compact_path(context)
    _compact_actions(context, "recent_actions")
    _compact_actions(compact, "recent_outcomes")
    _compact_visual(compact)
    _compact_plans(memory)
    if context != (state.get("task_context") or {}):
        compact["task_context"] = context
    if memory != (state.get("maneuver_memory") or {}):
        compact["maneuver_memory"] = memory
    return (state, "unchanged") if compact == state else (compact, "compacted")



def _history_rows(state):
    context = state.get('task_context') or {}
    motion = state.get('maneuver_memory') or {}
    plan = state.get('previous_plan_outcome') or {}
    return sum(len(rows) for rows in (
        context.get('recent_actions'), state.get('recent_outcomes'),
        state.get('motion_visual_memory'), motion.get('recent_plans'),
        plan.get('step_results'), context.get('recent_trajectory'),
    ) if isinstance(rows, list))


def _bound_actions(container, field, keep_recent, *, measured_steps=False):
    rows = container.get(field)
    if not isinstance(rows, list) or len(rows) <= keep_recent or not all(isinstance(row, dict) for row in rows):
        return
    ordinary = {'completed', 'duration_complete', 'distance_complete', 'angle_complete', 'observation_requested'}
    retained = set(range(len(rows) - keep_recent, len(rows)))
    failures = set()
    for index in range(len(rows) - keep_recent - 1, -1, -1):
        row = rows[index]
        name, outcome = row.get('action'), row.get('outcome')
        if outcome not in ordinary and (name, outcome) not in failures:
            retained.add(index)
            failures.add((name, outcome))
            if len(failures) == 3:
                break
    older = [row for index, row in enumerate(rows) if index not in retained]
    if not older:
        return
    counts = Counter((str(row.get('action', 'unknown')), str(row.get('outcome', 'unknown'))) for row in older)
    summary = dict(older_action_outcomes=[[action, outcome, count] for (action, outcome), count in counts.items()])
    if measured_steps:
        for key in ('distance_m', 'signed_distance_m', 'turn_rad'):
            values = [row[key] for row in older if isinstance(row.get(key), (int, float)) and math.isfinite(row[key])]
            if values:
                summary['sum_' + key] = round(sum(values), 3)
    container[field] = [row for index, row in enumerate(rows) if index in retained]
    container[field + '_summary'] = summary


def _bound_history(state):
    """Keep current evidence, recent concrete records and summaries of older actions."""
    result = dict(state)
    context = dict(state.get('task_context') or {})
    _bound_actions(context, 'recent_actions', 4)
    _bound_actions(result, 'recent_outcomes', 4)
    path = context.get('recent_trajectory')
    if isinstance(path, list) and len(path) > 10:
        old = path[:-4]
        context['recent_trajectory'] = [old[i*(len(old)-1)//5] for i in range(6)] + path[-4:]
        context['trajectory_sampling'] = 'Older measured path sampled at six points; four latest points retained.'
    if context != (state.get('task_context') or {}):
        result['task_context'] = context

    plan = state.get('previous_plan_outcome')
    if isinstance(plan, dict):
        compact_plan = dict(plan)
        _bound_actions(compact_plan, 'step_results', 3, measured_steps=True)
        result['previous_plan_outcome'] = compact_plan

    history = state.get('maneuver_memory')
    if isinstance(history, dict):
        history = dict(history)
        plans = history.get('recent_plans')
        if isinstance(plans, list) and all(isinstance(row, dict) for row in plans):
            if len(plans) > 3:
                history['older_plan_outcome_summary'] = dict(Counter(str(p.get('outcome')) for p in plans[:-3]))
            compact_plans = [dict(row) for row in plans[-3:]]
            for row in compact_plans:
                _bound_actions(row, 'executed', 2, measured_steps=True)
            history['recent_plans'] = compact_plans
        result['maneuver_memory'] = history

    visual = state.get('motion_visual_memory')
    if isinstance(visual, list) and len(visual) > 2 and all(isinstance(row, dict) for row in visual):
        # Retain a concrete earlier sighting in addition to the two freshest
        # reports. The current temporal_visual_state and last_seen are separate.
        earlier = next((row for row in reversed(visual[:-2]) if _target_evidence(row)[1]), None)
        keep = ([earlier] if earlier is not None else []) + visual[-2:]
        if len(keep) < len(visual):
            result['motion_visual_memory'] = keep
            result['older_scene_reports_omitted'] = result.get('older_scene_reports_omitted', 0) + len(visual) - len(keep)
    return result


def strategy5_budget_fallbacks(state):
    """Offer shorter model-facing states only after the normal packing cannot fit."""
    initial_rows = _history_rows(state)
    compact, _ = _compact_history(state)
    if compact is not state:
        yield compact, 'target_preserving', max(0, initial_rows - _history_rows(compact))

    bounded = _bound_history(compact)
    if bounded != compact:
        yield bounded, 'bounded_history', max(0, initial_rows - _history_rows(bounded))
