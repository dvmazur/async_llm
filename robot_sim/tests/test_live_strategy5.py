import asyncio
import ast
import math
from pathlib import Path
import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock

from robot_sim.candidate_nav.action_plan import ACTION_PLAN_SPEC, PROTOCOL
from robot_sim.candidate_nav.action_plan_executor import ActionPlanExecutor
from robot_sim.candidate_nav.live_pipeline import Continuation, ContinuousPlanning, ProgressProbe, TurnBrake, can_rebase_turn, map_endpoint


def live_method(owner, name, scope):
    source = Path(__file__).resolve().parents[1] / 'candidate_nav/live_strategy5.py'
    relay_class = next(node for node in ast.parse(source.read_text()).body
                       if isinstance(node, ast.ClassDef) and node.name == owner)
    method = next(node for node in relay_class.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
    return scope[name]


class TestPipelineGates(TestCase):
    def test_samples_last_motion_before_stop_only_once(self):
        from robot_sim.candidate_nav.prepared_perception import pose_delta

        sample = live_method('ContinuousLiveAgent', 'sample_trajectory_endpoint', {'pose_delta': pose_delta})
        progress = dict(plan_id=1, step=1, total=2, actions=['forward', 'stop'])
        rover = SimpleNamespace(trajectory_progress=progress, endpoint_motion_step=None,
                                collect_motion_frame=Mock(return_value={'frame_id': 5}))
        sample(rover, 'forward', [0, 0, 0], [.10, 0, 0])
        sample(rover, 'forward', [.09, 0, 0], [.10, 0, 0])
        sample(rover, 'forward', [.097, 0, 0], [.10, 0, 0])
        rover.collect_motion_frame.assert_called_once_with(force=True, sampled_step=True)

    def test_motion_sampler_captures_every_second_completed_primitive(self):
        after = live_method('ContinuousLiveAgent', 'after_trajectory_step', {})
        rover = SimpleNamespace(motion_steps_since_frame=0, motion_frame_stride=2,
                                endpoint_motion_step=None, action_history=[], collect_motion_frame=Mock())
        for plan, actions in enumerate((['left', 'stop'], ['forward', 'forward', 'left'])):
            for step, _ in enumerate(actions, 1):
                rover.trajectory_progress = dict(actions=actions, step=step)
                after(rover, plan, actions[step:], None)
        self.assertEqual(rover.collect_motion_frame.call_count, 2)
        rover.collect_motion_frame.assert_called_with(force=True, sampled_step=True)

    def test_forecast_transforms_odom_endpoint_to_map(self):
        self.assertEqual(map_endpoint([2, 3, 0], [1, 3, 0], [4, 6, math.pi/2]), [4, 7, math.pi/2])

    def test_turn_brakes_with_delayed_feedback_and_trims_in_same_direction(self):
        target = math.pi/8
        for sign in (1, -1):
            with self.subTest(direction=sign):
                brake = TurnBrake(sign, .44)

                def tick(yaw, time):
                    return brake.command(sign*yaw, time, sign*(target-yaw), time)

                self.assertAlmostEqual(tick(0.0, 0.0), sign*.32)
                self.assertGreater(sign*tick(.17, .20), 0)
                self.assertEqual(tick(.25, .30), 0)
                self.assertEqual(tick(.30, .45), 0)
                self.assertGreater(sign*tick(.32, .61), 0)
                self.assertLessEqual(abs(tick(.32, .65)), .13)
                self.assertIsNone(tick(.38, .76))

    def test_progress_probe_tracks_direction_and_wrap(self):
        probe = ProgressProbe([0, 0, 0], ACTION_PLAN_SPEC['backward'], 0)
        self.assertFalse(probe.stalled([-.012, 0, 0], .8))
        self.assertFalse(probe.stalled([-.012, 0, 0], 1.6))
        self.assertTrue(probe.stalled([.05, 0, 0], 2.0))
        turn = ProgressProbe([0, 0, 3.12], ACTION_PLAN_SPEC['left'], 0)
        self.assertFalse(turn.stalled([0, 0, -3.10], 1.0))
        self.assertTrue(turn.stalled([0, 0, -3.10], 2.1))

    def test_watchdog_latches_distinct_causes(self):
        watchdog = live_method('ContinuousRelay', 'watchdog', {'time': SimpleNamespace(monotonic=lambda: 10.0)})
        for cause in ('healthy', 'motor_command_deadline', 'stale_sensors', 'no_measured_progress'):
            with self.subTest(cause=cause):
                agent = SimpleNamespace(get_control_pose=lambda: (0, 0, 0), get_pose=lambda: (0, 0, 0),
                                        fresh=lambda: cause != 'stale_sensors', received={'scan': 9.9},
                                        control_link_ok=lambda: True, finished=asyncio.Event(), log=Mock(),
                                        progress_probe=SimpleNamespace(stalled=lambda *_: cause == 'no_measured_progress'))
                relay = SimpleNamespace(agent=agent, moving=True, armed=True, blocked=None, stop=Mock(),
                                        competing_control=lambda: False,
                                        last_command=9.79 if cause == 'motor_command_deadline' else 9.96)
                watchdog(relay)
                if cause == 'healthy':
                    self.assertTrue(relay.armed)
                    relay.stop.assert_not_called()
                else:
                    self.assertEqual(relay.blocked, cause)
                    self.assertFalse(relay.armed)
                    relay.stop.assert_called_once()
                    self.assertEqual(agent.log.call_args.args[1]['reason'], cause)

    def test_turn_rebase_requires_real_progress_without_large_drift(self):
        spec = ACTION_PLAN_SPEC['left']
        start = (0, 0, 0)
        target = (0, 0, math.pi/8)
        self.assertTrue(can_rebase_turn(spec, start, (.01, 0, .63), target))
        for measured in ((0, 0, 0), (0, 0, -.5), (0, 0, .8), (.08, 0, .63)):
            self.assertFalse(can_rebase_turn(spec, start, measured, target))


class TestTrajectoryResume(IsolatedAsyncioTestCase):
    async def test_suffix_target_uses_measured_heading_after_turn(self):
        pose = (0, 0, 0)
        targets = []

        async def execute(action, target_pose):
            nonlocal pose
            start = pose
            targets.append(target_pose)
            pose = (0, 0, .63) if action == 'left' else target_pose
            return dict(action=action, outcome='duration_complete', start_pose=start, end_pose=pose,
                        control_start_pose=start, control_end_pose=pose)

        rover = SimpleNamespace(get_pose=lambda: pose, get_control_pose=lambda: pose, closed_loop_targets=True,
                                action_spec=ACTION_PLAN_SPEC, finished=asyncio.Event(), execution_frame='odom',
                                local_odometry=SimpleNamespace(epoch='test'), stop_pub=SimpleNamespace(stop=Mock()),
                                fresh=lambda: True, control_link_ok=lambda: True, log=Mock(), execute_action=execute,
                                can_rebase_after_turn=lambda a,*p: can_rebase_turn(ACTION_PLAN_SPEC[a],*p))
        observation = dict(snapshot_id=1, trajectory_steps=2, pose=pose,
                           control_reference=dict(pose=pose, epoch='test', valid=True))
        reply = dict(protocol=PROTOCOL, trajectory_steps=2, actions=['left', 'forward'],
                     action='left', goal_id='L', task_complete=False)
        await ActionPlanExecutor.execute_plan(rover, reply, observation, time.monotonic())
        self.assertEqual(rover.last_plan_outcome['completed_actions'], 2)
        self.assertAlmostEqual(targets[-1][0], .1*math.cos(.63))
        self.assertAlmostEqual(targets[-1][2], .63)

    async def test_retry_needs_two_new_clear_scans_and_keeps_link_guard(self):
        for link_ok in (True, False):
            with self.subTest(link_ok=link_ok):
                now = 0.
                pose = (0, 0, 0)
                relay = SimpleNamespace(armed=True, stop=Mock(), last_decision='trajectory_collision',
                                        competing_control=lambda: False, clearance=Mock(),
                                        collision_check=SimpleNamespace(reason='swept_margin'))
                relay.clearance.side_effect = [SimpleNamespace(gap_m=g) for g in (.02, .03)]
                rover = SimpleNamespace(args=SimpleNamespace(resume_trajectory=True), stop_pub=relay,
                                        fresh=lambda: True, get_pose=lambda: pose, get_control_pose=lambda: pose,
                                        control_link_ok=lambda: link_ok, action_label='forward',
                                        action_spec=ACTION_PLAN_SPEC, received={'scan': 0},
                                        log=Mock(), finished=asyncio.Event())

                async def sleep(dt):
                    nonlocal now
                    self.assertFalse(relay.armed)
                    now += dt
                    rover.received['scan'] = int(round(now/.08))

                pause = live_method('ContinuousLiveAgent', 'wait_for_step_clearance', dict(
                    asyncio=SimpleNamespace(sleep=sleep), time=SimpleNamespace(monotonic=lambda: now),
                    math=math, ProgressProbe=ProgressProbe))
                self.assertEqual(await pause(rover, .05, 0), link_ok)
                self.assertEqual(relay.armed, link_ok)
                self.assertEqual(relay.clearance.call_count, 2 if link_ok else 0)


class Agent(ContinuousPlanning):
    action_spec = ACTION_PLAN_SPEC

    def __init__(self):
        self.init_continuous_planning()
        self.pose = [.2, 0, 0]
        self.control = dict(valid=True, epoch='odom1', pose=[3., 0, 0])
        self.scope = dict(tracking_valid=True, anchor_epoch='map1', map_session_id='session')
        self.memory_scope = SimpleNamespace(export=lambda: self.scope)
        self.local_odometry = SimpleNamespace(snapshot=lambda now: self.control)
        self.mission_workers = SimpleNamespace(goal=None)
        self.stop_pub = SimpleNamespace(armed=True, moving=True, stop=Mock())
        self.trajectory_progress = dict(plan_id=1, step=2, total=2)
        self.last_plan_outcome = dict(plan_id=1, outcome='completed')
        self.action_label = 'forward'
        self.finished = asyncio.Event()
        self.visual_revision = self.visual_revision_stamp = 0
        self.execution_totals = {'forward_m': .1}
        self.latencies = [3.0]
        self.queue_decision = AsyncMock()
        self.display_plan = Mock()
        self.first_action_rejection = Mock(return_value=None)
        self.now = lambda: 1.0
        self.log = Mock()
        self.fresh = Mock(return_value=True)
        self.control_link_ok = Mock(return_value=True)

    def get_pose(self):
        return self.pose

    def get_control_pose(self):
        return self.control['pose']

    def reply(self, action='forward', **fields):
        observation = dict(pose=[.2, 0, 0], camera_stamp=1.0,
                           pipeline=dict(speculative=True, parent_plan_id=1),
                           control_reference=dict(self.control), memory_context=dict(self.scope),
                           mission_context=dict(subgoal=None))
        return Continuation(dict(action=action, task_complete=False, **fields),
                            observation, time.monotonic(), 0, ('prepared',))

    def ready(self, value):
        self.lookahead_task = asyncio.get_running_loop().create_future()
        self.lookahead_task.set_result(value)


class TestContinuousPlanning(IsolatedAsyncioTestCase):
    async def test_lookahead_uses_recent_measured_step_duration(self):
        rover = Agent()
        rover.motion_step_timings = {'forward': [.9, 1.1, 1.2]}
        rover.prepare_continuation = AsyncMock()
        rover.before_trajectory_step(1, ['forward']*5, [3.5, 0, 0])
        self.assertTrue(rover.plan_preparing)
        await rover.lookahead_task
        rover.prepare_continuation.assert_awaited_once()

    async def test_forecast_stop_requests_fresh_plan_without_enqueuing_extra_stop(self):
        rover = Agent()
        rover.ready(rover.reply('stop'))
        self.assertFalse(await rover.finish_trajectory_planning())
        self.assertEqual(rover.lookahead_status['reason'], 'fresh_observation_requested')
        rover.queue_decision.assert_not_awaited()

    async def test_lost_target_and_large_view_change_skip_lookahead_before_snapshot(self):
        rover = Agent()
        rover.prepare_continuation = AsyncMock()
        rover.motion_visual_state = {'target': {'status': 'not_visible', 'last_seen': {'frame_id': 1}}}
        rover.before_trajectory_step(1, ['forward'], [3.1, 0, 0])
        rover.motion_visual_state['target']['status'] = 'visible'
        rover.before_trajectory_step(1, ['forward']*3, [3.3, 0, 0])
        rover.before_trajectory_step(1, ['left'], [3., 0, .4])
        self.assertIsNone(rover.lookahead_task)
        rover.prepare_continuation.assert_not_awaited()

    async def test_continuation_is_built_during_motion_then_rebased_on_measured_boundary(self):
        rover = Agent()
        release = asyncio.Event()

        async def plan(*args):
            await release.wait()
            return rover.reply()

        rover.prepare_continuation = AsyncMock(side_effect=plan)
        rover.before_trajectory_step(1, ['forward'], [3.1, 0, 0])
        await asyncio.sleep(0)
        rover.prepare_continuation.assert_awaited_once()
        self.assertFalse(rover.lookahead_task.done())
        self.assertFalse(rover.keep_motion_at_step_end())
        release.set()
        await rover.lookahead_task
        self.assertTrue(rover.keep_motion_at_step_end())
        self.assertTrue(rover.keep_motion_at_plan_end())
        self.assertTrue(await rover.finish_trajectory_planning())
        _, promoted, _ = rover.queue_decision.call_args.args
        self.assertEqual(promoted['control_reference']['pose'], [3., 0, 0])
        self.assertEqual(promoted['pose'], [.2, 0, 0])
        self.assertEqual(rover.mission_pending, ('prepared',))
        rover.stop_pub.stop.assert_not_called()

    async def test_gate_rejects_changed_pose_sensors_link_geometry_and_epoch(self):
        for change in ('pose', 'link', 'sensor', 'geometry', 'odom', 'map', 'vision', 'goal', 'interrupted'):
            with self.subTest(change=change):
                rover = Agent()
                rover.ready(rover.reply())
                if change == 'pose':
                    rover.pose = [.35, 0, 0]
                elif change == 'link':
                    rover.control_link_ok.return_value = False
                elif change == 'sensor':
                    rover.fresh.return_value = False
                elif change == 'geometry':
                    rover.first_action_rejection.return_value = 'swept_margin'
                elif change == 'odom':
                    rover.control['epoch'] = 'odom2'
                elif change == 'map':
                    rover.scope['anchor_epoch'] = 'map2'
                elif change == 'vision':
                    rover.visual_revision, rover.visual_revision_stamp = 1, 2.0
                elif change == 'goal':
                    rover.mission_workers.goal = dict(goal_xy=[1., 1.])
                else:
                    rover.last_plan_outcome['outcome'] = 'trajectory_collision'
                self.assertFalse(await rover.finish_trajectory_planning())
                self.assertFalse(rover.stop_pub.armed)
                rover.stop_pub.stop.assert_called_once()
                rover.queue_decision.assert_not_awaited()

    async def test_direction_change_does_not_keep_previous_motor_command(self):
        rover = Agent()
        rover.ready(rover.reply('left'))
        self.assertFalse(rover.keep_motion_at_step_end())
        self.assertTrue(await rover.finish_trajectory_planning())

    async def test_explicit_stop_and_cancellation_leave_no_forecast_movement(self):
        rover = Agent()
        rover.before_trajectory_step(1, ['forward', 'stop'], [3.1, 0, 0])
        self.assertIsNone(rover.lookahead_task)
        task = asyncio.create_task(asyncio.Event().wait())
        rover.lookahead_task = task
        rover.last_plan_outcome['outcome'] = 'observation_requested'
        self.assertFalse(await rover.finish_trajectory_planning())
        self.assertTrue(task.cancelled())
        rover.stop_pub.stop.assert_called_once()

    async def test_expired_inflight_plan_does_not_block_a_fresh_decision(self):
        rover = Agent()
        rover.lookahead_task = asyncio.create_task(asyncio.Event().wait())
        task = rover.lookahead_task
        rover.lookahead_started = time.monotonic() - 26
        self.assertFalse(await rover.finish_trajectory_planning())
        self.assertTrue(task.cancelled())
        self.assertEqual(rover.lookahead_status['reason'], 'lookahead_deadline')
        rover.stop_pub.stop.assert_called_once()
