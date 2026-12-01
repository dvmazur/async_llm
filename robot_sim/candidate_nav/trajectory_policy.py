"""Pure geometry constraints for the live evidence policy."""
import math

from .action_plan import LABELS, ACTION_LABELS, turn_delta
from .committed_plan import admissible


def fast_clear_approach(scope, visual, bearing, observation, options, allowed):
    """Omit prose only for a visible, aligned single-target approach on clear floor."""
    history = observation.get('maneuver_memory') or {}
    lanes = visual.get('scene_directions') or {}
    mission = observation.get('mission_context') or {}
    route = mission.get('route') or {}
    return (scope == 'A' and visual['target']['status'] == 'visible'
            and abs(bearing) <= .12 and all(lanes.get(side) == 'O' for side in ('left', 'center', 'right'))
            and 'F' in allowed and not route.get('turn_actions') and not mission.get('latest_measured_event')
            and not history.get('oscillation_detected') and not history.get('local_blocked_forward_attempts')
            and any(not row['turn_actions'] and row['translation_label'] == 'F'
                    and row['then_forward_steps'] >= 2 for row in options))


def open_approach_front(visual, target, observation):
    """Return the front sector minimum for a current, unobstructed approach view."""
    seen = visual['target'].get('last_seen') or {}
    bbox = seen.get('bbox_pct')
    lanes = visual.get('scene_directions', {})
    motion = observation.get('maneuver_memory') or {}
    mission = observation.get('mission_context') or {}
    if (not target.visible or observation.get('camera_pose_paired') is not True
            or seen.get('stamp') != observation['camera_stamp'] or not bbox
            or bbox[1] < 2 or bbox[3] > 98 or target.clipped
            or any(lanes.get(lane) != 'O' for lane in ('left', 'center', 'right'))
            or mission.get('latest_measured_event') or (mission.get('route') or {}).get('turn_actions')
            or motion.get('local_blocked_forward_attempts')):
        return None
    front = observation.get('sensors', {}).get('lidar_min_m', {}).get('front')
    return front if front is not None and math.isfinite(front) and front >= .60 else None


def clear_approach_budget(visual, target, observation, options, allowed):
    """Bound straight travel while the camera and measured corridor agree."""
    # A wide sector minimum limits motion without assigning depth to the target.
    front = open_approach_front(visual, target, observation)
    gate = observation.get('first_motion_checks', {}).get('forward', {})
    if front is None or 'F' not in allowed or not gate.get('allowed') or gate.get('reason') != 'clear':
        return 0.0
    bearing, spread = target.bearing(observation['pose'])
    if abs(bearing) > math.radians(18) or spread > math.radians(30):
        return 0.0
    step = observation['action_spec'][LABELS['F']]['max_distance_m']
    available = max((row['then_forward_steps'] * step for row in options
                     if not row['turn_actions'] and row['translation_label'] == 'F'), default=0.)
    budget = min(.40, available - .15, front - .35)
    if target.region:
        closest = min(math.dist(observation['pose'][:2], point) for point in target.region)
        budget = min(budget, closest - .35)
    return budget if budget >= max(.20, 2 * step) else 0.0


def clear_approach_alignment(visual, target, observation, allowed):
    """Choose one verified turn when straight travel would move away from alignment."""
    if open_approach_front(visual, target, observation) is None:
        return None
    bearing, spread = (math.degrees(angle) for angle in target.bearing(observation['pose']))
    if not 18 < abs(bearing) <= 32 or spread > 30:
        return None
    checks = observation.get('first_motion_checks', {})
    candidates = []
    for row in observation.get('heading_options', []):
        turns = row['turn_actions']
        if len(turns) != 1 or not row['turn_sweep_known_free'] or row['known_forward_m'] < .35:
            continue
        name = turns[0]
        label = ACTION_LABELS[name]
        gate = checks.get(name, {})
        if label not in allowed or not gate.get('allowed') or gate.get('reason') != 'clear':
            continue
        angle = row['turn_degrees']
        error = abs(bearing - angle)
        if abs(angle) <= 22.5 and error <= 12 and abs(bearing) - error >= 10:
            candidates.append((error, label))
    return min(candidates)[1] if candidates else None


def extend_clear_approach(first, budget, options, spec, turn_labels, horizon, *, minimum=0):
    """Complete a selected forward action with a short, checked straight segment."""
    prefix = [first]
    step = spec[LABELS['F']]['max_distance_m']
    distance = spec[LABELS[first]]['max_distance_m']
    short_step = spec.get(LABELS['G'], {}).get('max_distance_m')
    while len(prefix) < horizon:
        label, length = 'F', step
        remaining_steps = minimum - len(prefix)
        if (short_step and remaining_steps > 0
                and distance + step + (remaining_steps - 1) * short_step > budget + 1e-8):
            label, length = 'G', short_step
        if distance + length > budget + 1e-8 or label not in admissible(prefix, options, spec, turn_labels):
            break
        prefix.append(label)
        distance += length
    return prefix

def action_labels(prefix, options, route=None, inspect_only=False, turn_labels=None):
    turns_allowed = ['L','R'] if turn_labels is None else list(turn_labels)
    if inspect_only:
        return turns_allowed + ['S']
    if route is not None:
        turns = [ACTION_LABELS[name] for name in route['turn_actions']]
        if len(prefix) < len(turns):
            return [turns[len(prefix)], 'S']
        return ([route.get('translation_label','F')] if len(prefix) - len(turns) < route['then_forward_steps'] else []) + ['S']
    # Affordances are measured from the observation pose. After translating
    # and then turning, another F requires a new observation/geometry check.
    turns, count, moved = [], 0, False
    valid = True
    for label in prefix:
        if label == 'F':
            moved = True
            count += 1
        elif label in turns_allowed:
            if moved:
                valid = False
            turns.append(LABELS[label])
    forward = valid and any(row['turn_actions'] == turns and count < row['then_forward_steps']
                            for row in options)
    return (['F'] if forward else []) + turns_allowed + ['S']


def translation_options(options):
    result=[]
    for row in options:
        if not row['turn_sweep_known_free']:
            continue
        for full,short,label,creep in (
            ('full_forward_steps','short_forward_steps','F','G'),
            ('full_backward_steps','short_backward_steps','B','C')):
            count=row.get(full,0)
            if not count:
                count=row.get(short,0);selected=creep
            else:
                selected=label
            if count:
                result.append(dict(turn_actions=row.get('turn_actions', [LABELS[c] for c in row['turn_prefix']]),
                                   translation_label=selected,then_forward_steps=count,
                                   destination_map_yaw_degrees=row['map_yaw_degrees']))
    # Finite single-token menu, retain short simple maneuvers first, both directions.
    return sorted(result,key=lambda x:(len(x['turn_actions']),-x['then_forward_steps']))[:24]


def immediate_mobility(options, spec, horizon):
    """Expose measured translation budgets, without choosing or vetoing actions."""
    result=[]
    for row in options:
        if row['turn_actions']:
            continue
        label=row.get('translation_label','F')
        item=dict(action=label, measured_steps=row['then_forward_steps'])
        distance=spec.get(LABELS.get(label),{}).get('max_distance_m')
        if distance is not None:
            count=min(horizon,row['then_forward_steps'])
            item.update(nominal_step_m=distance,
                        known_translation_m=round(distance*row['then_forward_steps'],3),
                        max_steps_this_sequence=count,
                        max_translation_this_sequence_m=round(distance*count,3))
        result.append(item)
    return result


def minimum_step_choices(prefix, labels, minimum, observation, options, *,
                         distance_limit=None, scene_directions=None):
    """Extend a selected straight forward segment on visibly open floor."""
    if (not prefix or len(prefix) >= minimum or any(code not in ('F', 'G') for code in prefix)
            or (scene_directions or {}).get('center') != 'O'):
        return labels
    spec = observation['action_spec']
    used = sum(spec[LABELS[code]]['max_distance_m'] for code in prefix)
    budget = max((spec[LABELS[row['translation_label']]]['max_distance_m'] * row['then_forward_steps']
                  for row in options if not row['turn_actions'] and row['translation_label'] in ('F', 'G')),
                 default=0.)
    if distance_limit is not None:
        budget = min(budget, distance_limit)
    movements = [code for code in labels if code in ('F', 'G')
                 and used + spec[LABELS[code]]['max_distance_m'] <= budget + 1e-8]
    if 'F' in movements and 'G' in movements:
        required = minimum - len(prefix)
        small_step = spec[LABELS['G']]['max_distance_m']
        large_step = spec[LABELS['F']]['max_distance_m']
        if (used + small_step * required <= budget + 1e-8
                and used + large_step + small_step * (required - 1) > budget + 1e-8):
            movements.remove('F')
    return movements or ['S']


def approach_recovery_choices(allowed, observation, *, returned=False):
    """Keep one bounded, checked view change as an option during approach recovery."""
    if not returned:
        # A short reverse is enough to sample a different view.
        return [code for code in allowed if code != 'B' or 'C' not in allowed] or ['S']
    checked = {round(row['turn_degrees'], 2) for row in observation.get('heading_options', ())
               if row['turn_sweep_known_free']}
    spec = observation['action_spec']
    turns = []
    for code in allowed:
        action = LABELS[code]
        if 'angle_rad' in spec[action]:
            degrees = round(math.degrees(turn_delta(action, spec)), 2)
            if abs(degrees) <= 22.5 and degrees in checked:
                turns.append(code)
    return turns + ['S']
