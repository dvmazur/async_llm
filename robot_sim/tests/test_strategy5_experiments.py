import math
from collections import deque
from unittest.mock import AsyncMock

from robot_sim.candidate_nav.live_pipeline import TurnBrake
from robot_sim.candidate_nav.mission_context import target_detour, target_return_leg
from robot_sim.candidate_nav.strategy5_experiments import (
    GEOMETRY, INFERENCE, SUBGOALS, calibrated_ray, enabled, explicit_final_gap,
    matched_target_gap, refresh_continuation_compatible, validate_calibration,
)
from robot_sim.candidate_nav.target_geometry import TargetEstimate
from robot_sim.tests.test_live_strategy5 import Agent


def calibration():
    return validate_calibration(dict(fx_width=.55, cx_width=.50, camera_x_m=.01, camera_y_m=0.,
                                     camera_yaw_deg=0., bearing_error_deg=3.,
                                     front_x_m=.10, half_width_m=.06))


def visible(stamp, pose, box=(38, 30, 62, 70)):
    frame = dict(stamp=stamp, pose=pose, frame_id=str(stamp), tracking_valid=True,
                 map_session_id='session', anchor_epoch='map1')
    sighting = dict(frame, bbox_pct=box, appearance='silver bin')
    return dict(task_key='task', latest_frame=frame, target=dict(status='visible', last_seen=sighting),
                scene_directions=dict(left='O', center='O', right='O'))


def test_modes_are_disjoint_and_full_is_union():
    for mode in (0, 1, 2, 3, 4, True, '4'):
        assert tuple(k for k in (GEOMETRY, SUBGOALS, INFERENCE) if enabled(mode, k)) == (
            (1, 2, 3) if mode == 4 and type(mode) is int else
            (mode,) if type(mode) is int and 1 <= mode <= 3 else ())


def test_calibrated_angle_and_unique_camera_lidar_match():
    profile = calibration()
    report = visible(1.0, [0, 0, 0])
    sighting = report['target']['last_seen']
    origin, low, high, clipped = calibrated_ray(sighting, profile)
    assert origin == (.01, 0)
    assert low < 0 < high and not clipped
    scan = dict(stamp=1.02, points=[[.30, y] for y in (-.064, -.04, -.02, 0., .02, .04, .064)])
    observation = dict(camera_stamp=1.0, camera_pose_paired=True, calibration_scan=scan)
    assert matched_target_gap(observation, report, profile) == .20
    scan['points'].append([.17, 0.])
    assert matched_target_gap(observation, report, profile) is None
    scan['points'].pop()
    scan['stamp'] = 1.13
    assert matched_target_gap(observation, report, profile) is None
    assert explicit_final_gap('Approach the bin to 5 centimeters.') == .05
    assert explicit_final_gap('Move 10 cm, then stop 0.05 m from the bin.') is None


def test_experimental_turn_brake_learns_from_directional_coast():
    samples = deque(maxlen=9)
    brake = TurnBrake(1, .44, samples)
    assert brake.command(0, 0, .38, 0) == .22
    assert brake.command(.10, .2, .28, .2) > 0
    assert brake.command(.29, .4, .09, .4) == 0
    assert brake.command(.34, .55, .04, .55) == 0
    assert brake.command(.35, .72, .03, .72) is None
    assert len(samples) == 1 and .16 <= samples[0] <= .55


def test_target_detour_releases_towards_remembered_heading():
    report = visible(1.0, [0., 0., 0.])
    report['scene_directions']['center'] = 'B'
    report['scene_directions']['right'] = 'B'
    target = TargetEstimate([((0, 0), -.20, .20, False)], 'visible')
    leg = dict(turn_actions=['left'], translation_label='F', then_forward_steps=3,
               goal_xy=[.27, .13], bearing_deg=26, body_heading_deg=26,
               distance_m=.30, recent_visits=0)
    observation = dict(pose=[0., 0., 0.], camera_stamp=1.0, snapshot_id=1, passage_candidates=[leg])
    goal, route = target_detour(observation, report, target)
    assert goal['then'] == 'recover_target_view' and route == leg
    report['target']['status'] = 'not_visible'
    observation.update(pose=[.27, .13, math.pi/8],
                       heading_options=[dict(turn_actions=['right'], turn_sweep_known_free=True,
                                             turn_degrees=-22.5)])
    assert target_return_leg(observation, report, goal)['turn_actions'] == ['right']
    observation['first_motion_checks'] = {'right': {'allowed': False}}
    assert target_return_leg(observation, report, goal) is None


def test_fresh_endpoint_allows_only_compatible_evidence():
    old = visible(1., [.17, 0, 0])
    latest = visible(1.2, [.20, 0, 0], (37, 30, 63, 72))
    assert refresh_continuation_compatible(old, latest, [.20, 0, 0], 1.3, 1.)
    assert not refresh_continuation_compatible(old, latest, [.20, 0, 0], 2.3, 1.)
    latest['scene_directions']['center'] = 'B'
    assert not refresh_continuation_compatible(old, latest, [.20, 0, 0], 1.3, 1.)


async def _schedule(rover):
    rover.prepare_continuation = AsyncMock()
    rover.before_trajectory_step(1, ['forward', 'stop'], [3.10, 0, 0])
    task = rover.lookahead_task
    if task:
        await task
    return task


def test_refresh_schedule_and_promotion():
    import asyncio

    async def check():
        rover = Agent()
        assert await _schedule(rover) is None
        rover.experiment = 3
        assert await _schedule(rover) is not None
        assert rover.prepare_continuation.await_args.kwargs == {'refresh': True}

        rover.now = lambda: 1.30
        rover.last_plan_outcome['outcome'] = 'observation_requested'
        old = visible(1., [.17, 0, 0])
        candidate = rover.reply(actions=['forward', 'stop'], target_visual_state=old)
        candidate.observation['pipeline']['requires_endpoint_visual_confirmation'] = True
        rover.motion_visual_state = visible(1.2, [.20, 0, 0])
        rover.control_link_ok.return_value = False
        assert rover.continuation_rejection(candidate, rover.last_plan_outcome,
                                            rover.control, rover.pose) == 'pose_sensors_or_link_unavailable'
        rover.control_link_ok.return_value = True
        rover.first_action_rejection.return_value = 'swept_margin'
        assert rover.continuation_rejection(candidate, rover.last_plan_outcome,
                                            rover.control, rover.pose) == 'swept_margin'
        rover.first_action_rejection.return_value = None
        rover.ready(candidate)
        assert await rover.finish_trajectory_planning()
        rover.queue_decision.assert_awaited_once()

    asyncio.run(check())
