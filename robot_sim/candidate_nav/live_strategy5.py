"""Physical strategy 5: pipelined Qwen planning and locally gated execution."""

import asyncio
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from threading import Lock
import time

from rclpy.time import Time

from .agent import msg_time, yaw
from .live_action_plan import ActionPlanLiveAgent
from .live_pipeline import ContinuousPlanning, ProgressProbe, TurnBrake, can_rebase_turn
from .live_trajectory import check_strategy4_translation, check_sweep, scan_points
from .live_waypoint import NavRelay
from .prepared_perception import pose_delta
from .strategy5_experiments import GEOMETRY, enabled, load_calibration
from . import timing


class ContinuousRelay(NavRelay):
    def receive(self, message):
        # Only the committed primitive executor may command this relay.
        return

    def clearance(self, linear, angular, action):
        agent = self.agent
        if linear:
            return check_strategy4_translation(agent.scan, agent.scan_origin, linear, angular, action)
        return check_sweep(agent.scan, agent.scan_origin, linear, angular, .55)

    def rejection(self, linear, angular):
        self.collision_check = None
        if not math.isfinite(linear) or not math.isfinite(angular):
            return 'nonfinite_velocity'
        if (not -.031 <= linear <= .051 or abs(angular) > .8/1.8 + 1e-6
                or (linear and angular)):
            return 'velocity_bounds'
        if not self.armed or self.agent.finished.is_set():
            return self.blocked or 'not_armed'
        if self.competing_control():
            return 'other_velocity_publisher'
        if not self.agent.fresh() or self.agent.get_pose() is None:
            return 'stale_sensors_or_tf'
        self.collision_check = self.clearance(linear * 2, angular * 1.8, self.agent.action_label)
        return 'trajectory_collision' if self.collision_check.gap_m is None else None

    def watchdog(self):
        if not self.moving:
            return
        now = time.monotonic()
        age = now - self.last_command
        pose = self.agent.get_control_pose()
        if not self.armed or self.agent.finished.is_set():
            reason = 'not_armed'
        elif not self.agent.control_link_ok():
            reason = 'control_link_lost'
        elif pose is None or self.agent.get_pose() is None:
            reason = 'pose_unavailable'
        elif not self.agent.fresh():
            reason = 'stale_sensors'
        elif self.competing_control():
            reason = 'other_velocity_publisher'
        elif age > .20:
            reason = 'motor_command_deadline'
        elif self.agent.progress_probe.stalled(pose, now):
            reason = 'no_measured_progress'
        else:
            return
        self.blocked = reason
        self.armed = False
        self.stop()
        self.agent.log('events', dict(event='execution_watchdog_stop', reason=reason,
                                     command_age_s=age,
                                     sensor_age_s={name: round(now-stamp, 3)
                                                   for name, stamp in self.agent.received.items()}))


class ContinuousLiveAgent(ContinuousPlanning, ActionPlanLiveAgent):
    relay_class = ContinuousRelay
    motion_frame_stride = 2
    motion_frame_capacity = 1
    motion_batch_limit = 1
    isolated_artifacts = True

    def __init__(self, args):
        super().__init__(args)
        self.init_continuous_planning()
        self.experiment = getattr(args, 'strategy5_experiment', 0)
        self.camera_calibration = None
        if enabled(self.experiment, GEOMETRY):
            self.camera_calibration = load_calibration(getattr(args, 'rover_id', 80))
            self.turn_coast_samples = defaultdict(lambda: deque(maxlen=9))
            self.log('events', dict(event='experiment_camera_calibration',
                                    calibrated=self.camera_calibration is not None))
        self.motion_steps_since_frame = 0
        self.endpoint_motion_step = None
        self.motion_step_timings = defaultdict(lambda: deque(maxlen=8))
        self.progress_probe = None
        self.snapshot_lock = Lock()
        if getattr(args, 'profile_timing', False):
            self.timing_lock = Lock()
            self.logs['timing'] = (self.output / 'timing.jsonl').open('w')
        self.snapshot_worker = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
        self.last_global_snapshot = None
        self.last_global_context = None
        path = self.output / 'policy_inputs.json'
        policy = json.loads(path.read_text())
        policy.update(selector='qwen_strategy_5', inference_motion='speculative continuation with measured admission',
                      execution_tick_hz=25, watchdog_hz=20, resume_trajectory=args.resume_trajectory,
                      motion_frame_stride=self.motion_frame_stride, motion_batch_limit=self.motion_batch_limit)
        if self.experiment:
            policy['strategy5_experiment'] = self.experiment
        path.write_text(json.dumps(policy, indent=2))

    def include_accumulated_snapshot(self, observation):
        if self.original_slam is None:
            return True
        outcome = self.last_plan_outcome or {}
        goal = self.mission_workers.goal if self.mission_workers else None
        visual = (self.motion_visual_state if hasattr(self, 'motion_visual_state') else {}).get('target', {})
        context = (self.memory_scope.epoch, (goal or {}).get('source_snapshot'), visual.get('status'))
        significant = (outcome.get('outcome') not in (None, 'completed', 'observation_requested')
                       or any('angle_rad' in self.action_spec[a] for a in outcome.get('planned_actions', ())))
        ranges = observation['sensors']['lidar_min_m']
        branch = ranges.get('front', 0) < .45 and max(ranges.get('left', 0), ranges.get('right', 0)) > .55
        sid = observation['snapshot_id']
        if (self.last_global_snapshot is None or context != self.last_global_context
                or sid - self.last_global_snapshot >= (2 if significant or branch else 4)):
            self.last_global_snapshot, self.last_global_context = sid, context
            return True
        return False

    async def run(self):
        try:
            await super().run()
        finally:
            await asyncio.to_thread(self.snapshot_worker.shutdown, cancel_futures=True)

    def after_trajectory_step(self, plan_id, remaining, anchor):
        progress = self.trajectory_progress
        action = progress['actions'][progress['step']-1]
        if action == 'stop':
            return
        if self.action_history and self.action_history[-1]['action'] == action:
            self.motion_step_timings[action].append(self.action_history[-1]['duration_s'])
        self.motion_steps_since_frame += 1
        if self.motion_steps_since_frame == self.motion_frame_stride:
            self.motion_steps_since_frame = 0
            if self.endpoint_motion_step != (plan_id, progress['step']):
                self.collect_motion_frame(force=True, sampled_step=True)

    def sample_trajectory_endpoint(self, action, current, target):
        progress = self.trajectory_progress
        if action == 'stop' or not progress:
            return
        remaining = progress['total'] - progress['step']
        if remaining and (remaining != 1 or progress['actions'][-1] != 'stop'):
            return
        step = progress['plan_id'], progress['step']
        if step == self.endpoint_motion_step:
            return
        distance, yaw = pose_delta(current, target)
        if (distance <= .02 and yaw <= .055
                and self.collect_motion_frame(force=True, sampled_step=True)):
            self.endpoint_motion_step = step

    def begin_motion_step(self, pose):
        spec = self.action_spec[self.action_label]
        self.progress_probe = ProgressProbe(pose, spec, time.monotonic())
        angular = spec['angular_rad_s']
        if angular:
            direction = math.copysign(1, angular)
            samples = (self.turn_coast_samples[direction]
                       if enabled(getattr(self, 'experiment', 0), GEOMETRY) else None)
            self.turn_brake = TurnBrake(direction, abs(angular)/1.8, samples)
        else:
            self.turn_brake = None

    def turn_velocity(self, current, remaining):
        sample = self.local_odometry.snapshot(self.now())
        return self.turn_brake.command(current[2], sample['stamp'], remaining, time.monotonic())

    def can_rebase_after_turn(self, action, start, measured, target):
        return (self.args.resume_trajectory and not self.finished.is_set()
                and self.control_link_ok() and self.fresh()
                and can_rebase_turn(self.action_spec[action], start, measured, target))

    async def wait_for_step_clearance(self, linear, angular):
        relay = self.stop_pub
        if not self.args.resume_trajectory or relay.collision_check is None:
            return False
        reason = relay.collision_check.reason
        if reason in ('missing_scan_or_transform', 'insufficient_lidar_coverage'):
            return False
        relay.armed = False
        relay.stop()
        origin = self.get_control_pose()
        if origin is None:
            return False
        self.state = 'waiting_for_step_clearance'
        self.log('events', dict(event='trajectory_step_paused', reason=reason, action=self.action_label))
        deadline = time.monotonic() + 1.2
        last_scan = self.received.get('scan')
        clear_scans = 0
        try:
            while time.monotonic() < deadline and not self.finished.is_set():
                await asyncio.sleep(.04)
                pose = self.get_control_pose()
                if (self.finished.is_set() or pose is None or not self.control_link_ok()
                        or not self.fresh() or self.get_pose() is None or relay.competing_control()
                        or math.dist(pose[:2], origin[:2]) > .04
                        or abs(math.remainder(pose[2]-origin[2], math.tau)) > .18):
                    return False
                scan = self.received.get('scan')
                if scan is None or scan == last_scan:
                    continue
                last_scan = scan
                check = relay.clearance(linear*2, angular*1.8, self.action_label)
                clear_scans = clear_scans + 1 if check.gap_m is not None else 0
                if clear_scans == 2:
                    self.progress_probe = ProgressProbe(pose, self.action_spec[self.action_label], time.monotonic())
                    relay.last_decision = None
                    relay.armed = True
                    self.log('events', dict(event='trajectory_step_resumed', action=self.action_label))
                    return True
            return False
        finally:
            if not self.finished.is_set():
                self.state = 'action_' + self.action_label

    def first_action_rejection(self, action):
        if action == 'stop':
            return None
        if self.stop_pub.competing_control():
            return 'other_velocity_publisher'
        spec = self.action_spec[action]
        check = self.stop_pub.clearance(spec['linear_m_s'], spec['angular_rad_s'], action)
        return None if check.gap_m is not None else check.reason

    def snapshot(self, generation=False, *, forecast=False):
        # A canceled coroutine cannot interrupt its already running snapshot thread.
        if not getattr(self.args, 'profile_timing', False):
            return self._snapshot(generation, forecast=forecast)
        trace = timing.Timing()
        token = timing.current.set(trace)
        try:
            with timing.span('snapshot.total'):
                observation, candidates, created = self._snapshot(generation, forecast=forecast)
            timing.rover_event(self, 'snapshot', snapshot_id=observation['snapshot_id'],
                               speculative=forecast, spans=trace.spans)
            return observation, candidates, created
        finally:
            timing.current.reset(token)

    def add_experiment_observation(self, observation, forecast):
        if not self.experiment:
            return
        observation['strategy5_experiment'] = self.experiment
        if not self.camera_calibration:
            return
        observation['camera_calibration'] = self.camera_calibration
        scan, origin = self.scan, self.scan_origin
        if forecast or scan is None or origin is None or not observation.get('camera_pose_paired'):
            return
        stamp = msg_time(scan)
        if abs(stamp - observation['camera_stamp']) > .10:
            return
        try:
            tf = self.buffer.lookup_transform('map', 'base_link', Time(nanoseconds=int(stamp*1e9))).transform
            scan_pose = (tf.translation.x, tf.translation.y, yaw(tf.rotation))
        except Exception:
            return
        distance, change = pose_delta(scan_pose, observation['camera_pose'])
        if distance > .012 or change > .035:
            return
        points, _, _ = scan_points(scan, origin)
        observation['calibration_scan'] = dict(stamp=stamp, points=points[points[:, 0] > 0].round(4).tolist())

    def _snapshot(self, generation, *, forecast):
        with timing.span('snapshot.lock_and_input'):
            with self.snapshot_lock:
                observation, candidates, created = super().snapshot(generation, forecast=forecast)
        observation['continuous_planning'] = True
        if not forecast:
            with timing.span('snapshot.first_turn_clearance'):
                for action, spec in self.action_spec.items():
                    if 'angle_rad' in spec:
                        observation['first_motion_checks'][action] = self.stop_pub.clearance(
                            0.0, spec['angular_rad_s'], action).public()
        return observation, candidates, created

    async def execute_plan(self, reply, observation, created):
        if self.boundary_started is not None:
            self.log('events', dict(event='strategy5_boundary_latency', snapshot_id=observation['snapshot_id'],
                                   gap_s=time.monotonic()-self.boundary_started,
                                   prefetched=observation.get('pipeline', {}).get('speculative', False)))
            self.boundary_started = None
        await super().execute_plan(reply, observation, created)
