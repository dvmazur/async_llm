"""Opt-in strategy 5 modes and conservative sensor evidence for their comparisons."""

import json
import math
import re
from pathlib import Path

GEOMETRY, SUBGOALS, INFERENCE = 1, 2, 3
CALIBRATION_FIELDS = ('fx_width', 'cx_width', 'camera_x_m', 'camera_y_m',
                      'camera_yaw_deg', 'bearing_error_deg', 'front_x_m', 'half_width_m')


def enabled(mode, group):
    return type(mode) is int and mode in (group, 4)


def validate_calibration(value):
    if not isinstance(value, dict):
        raise ValueError('Calibration must be a JSON object')
    limits = ((.25, 3), (.20, .80), (-.25, .25), (-.25, .25),
              (-30, 30), (1, 12), (.04, .25), (.03, .20))
    result = {}
    for name, (low, high) in zip(CALIBRATION_FIELDS, limits):
        number = value.get(name)
        if type(number) not in (float, int) or not low <= number <= high:
            raise ValueError(f'Invalid calibration field {name}')
        result[name] = float(number)
    return result


def load_calibration(rover_id):
    path = Path(f'/etc/rover-live/camera-{rover_id}.json')
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    return validate_calibration(value)


def calibrated_ray(sighting, calibration):
    left, _, right, _ = sighting['bbox_pct']
    fx, cx = calibration['fx_width'], calibration['cx_width']
    offset = math.radians(calibration['camera_yaw_deg'])
    error = math.radians(calibration['bearing_error_deg'])
    lo, hi = [offset + math.atan((cx - x / 100) / fx) for x in (right, left)]
    x, y, yaw = sighting['pose']
    dx, dy = calibration['camera_x_m'], calibration['camera_y_m']
    origin = (x + math.cos(yaw)*dx - math.sin(yaw)*dy,
              y + math.sin(yaw)*dx + math.cos(yaw)*dy)
    clipped = left <= 2 or right >= 98
    return (origin, yaw + lo - error - (.32 if right >= 98 else 0),
            yaw + hi + error + (.32 if left <= 2 else 0), clipped)


def matched_target_gap(observation, visual, calibration):
    """Associate a unique, bounded scan cluster with a current target box.

    Returns axial clearance to the measured front edge only when the cluster
    overlaps the straight swept width. A monocular box alone never yields range.
    """
    target = visual.get('target', {})
    sighting = target.get('last_seen') or {}
    scan = observation.get('calibration_scan') or {}
    if (not calibration or target.get('status') != 'visible' or not sighting.get('pose')
            or observation.get('camera_pose_paired') is not True
            or sighting.get('stamp') != observation.get('camera_stamp')
            or not scan.get('points') or abs(scan['stamp'] - sighting['stamp']) > .10):
        return None
    x0, _, x1, _ = sighting['bbox_pct']
    if x0 <= 2 or x1 >= 98 or x1 - x0 < 6:
        return None
    cx, fx = calibration['cx_width'], calibration['fx_width']
    yaw = math.radians(calibration['camera_yaw_deg'])
    c, s = math.cos(yaw), math.sin(yaw)
    projected = []
    for x, y in scan['points']:
        dx, dy = x-calibration['camera_x_m'], y-calibration['camera_y_m']
        ahead, left = c*dx+s*dy, -s*dx+c*dy
        if ahead <= .03:
            continue
        pixel = 100*(cx-fx*left/ahead)
        if x0-6 <= pixel <= x1+6:
            projected.append((pixel, x, y))
    projected.sort()
    clusters = []
    for point in projected:
        if not clusters or math.dist(point[1:], clusters[-1][-1][1:]) > .075:
            clusters.append([])
        clusters[-1].append(point)
    inset = min(4., (x1-x0)*.12)
    if len(clusters) != 1 or len(clusters[0]) < 4:
        return None
    points = clusters[0]
    if (points[0][0] < x0-4 or points[-1][0] > x1+4
            or points[0][0] > x0+inset or points[-1][0] < x1-inset
            or max(p[1] for p in points) - min(p[1] for p in points) > .16):
        return None
    in_path = [x-calibration['front_x_m'] for _, x, y in points
               if abs(y) <= calibration['half_width_m']]
    return round(max(0., min(in_path)), 3) if in_path else None


def explicit_final_gap(instruction):
    """Extract simple metric ranges, only after the approach intent classifier."""
    match = re.search(r'(\d+(?:[.,]\d+)?)\s*(cm|centimet(?:er|re)s?|см|m|met(?:er|re)s?|м)\b',
                      instruction, re.IGNORECASE)
    if not match or re.search(r'\d', instruction[match.end():]):
        return None
    value = float(match[1].replace(',', '.'))
    if match[2].lower() not in ('m', 'meter', 'meters', 'metre', 'metres', 'м'):
        value /= 100
    return value if 0 < value <= .20 else None


def refresh_continuation_compatible(previous, latest, pose, now, after_stamp):
    """Accept matching task evidence only from a recent measured endpoint frame."""
    frame = (latest.get('latest_frame') or {}) if latest else {}
    stamp = frame.get('stamp', -math.inf)
    if (not previous or not latest or previous.get('task_key') != latest.get('task_key')
            or not frame.get('pose') or stamp <= after_stamp or not 0 <= now-stamp <= .65
            or not frame.get('tracking_valid') or not pose
            or math.dist(frame['pose'][:2], pose[:2]) > .035
            or abs(math.remainder(frame['pose'][2]-pose[2], math.tau)) > .065):
        return False
    old_frame = previous.get('latest_frame') or {}
    if (not old_frame.get('tracking_valid') or not frame.get('anchor_epoch')
            or any(frame.get(k) != old_frame.get(k) for k in ('map_session_id', 'anchor_epoch'))):
        return False
    old_lanes, new_lanes = previous.get('scene_directions', {}), latest.get('scene_directions', {})
    if not all(old_lanes.get(k) == new_lanes.get(k) == 'O' for k in ('left', 'center', 'right')):
        return False
    old_target, new_target = previous.get('target', {}), latest.get('target', {})
    if old_target.get('status') == new_target.get('status') == 'none':
        return previous.get('scene') == latest.get('scene')
    if old_target.get('status') != 'visible' or new_target.get('status') != 'visible':
        return False
    old, new = [target.get('last_seen') or {} for target in (old_target, new_target)]
    if (not old.get('appearance') or old['appearance'].casefold() != new.get('appearance', '').casefold()
            or new.get('stamp') != stamp or old.get('stamp') != old_frame.get('stamp')
            or not old.get('bbox_pct') or not new.get('bbox_pct')):
        return False
    a, b = old['bbox_pct'], new['bbox_pct']
    center = lambda box: (box[0]+box[2])/2
    width = lambda box: box[2]-box[0]
    return (8 <= a[0] < a[2] <= 92 and 8 <= b[0] < b[2] <= 92 and 36 <= center(b) <= 64
            and abs(center(a)-center(b)) <= 8 and .75 <= width(b)/width(a) <= 1.20
            and max(a[3],b[3]) <= 85 and abs(a[3]-b[3]) <= 9)
