"""Strategy 5 gates one speculative plan independently of real-time motion."""

import asyncio
from dataclasses import dataclass
from functools import partial
import math
from statistics import median
import time

from .action_plan import pose_matches
from .mission_context import anchor, longitudinal_return
from .parallel_planning import continuation_observation, promotion_reason, remaining_seconds
from .prepared_perception import pose_delta
from .strategy5_experiments import INFERENCE, enabled, refresh_continuation_compatible
from . import timing


@dataclass
class Continuation:
    reply: dict
    observation: dict
    created: float
    visual_revision: int
    mission_pending: tuple


def same_translation(first, second, spec):
    speed = spec[first].get('linear_m_s')
    return bool(speed and speed == spec[second].get('linear_m_s'))


def map_endpoint(endpoint, odom_pose, map_pose):
    yaw_offset = map_pose[2] - odom_pose[2]
    c, s = math.cos(yaw_offset), math.sin(yaw_offset)
    dx, dy = endpoint[0] - odom_pose[0], endpoint[1] - odom_pose[1]
    heading = endpoint[2] + yaw_offset
    return [map_pose[0] + c*dx - s*dy, map_pose[1] + s*dx + c*dy,
            math.atan2(math.sin(heading), math.cos(heading))]


def can_rebase_turn(spec, start, measured, target):
    nominal = spec.get('angle_rad')
    if nominal is None or measured is None or not pose_matches(measured, target, .35):
        return False
    turned = math.remainder(measured[2]-start[2], math.tau)
    error = abs(math.remainder(measured[2]-target[2], math.tau))
    signed = turned * math.copysign(1, spec['angular_rad_s'])
    return signed >= nominal/2 and error >= .04 and math.dist(measured[:2], start[:2]) <= .06


class ProgressProbe:
    """Trip if the commanded direction makes no measurable progress for 1 s."""

    def __init__(self, pose, spec, now):
        self.pose = pose
        self.linear = spec['linear_m_s']
        self.angular = spec['angular_rad_s']
        self.last_change = now
        self.best = 0.0

    def stalled(self, pose, now):
        if self.linear:
            travel = ((pose[0]-self.pose[0])*math.cos(self.pose[2])
                      + (pose[1]-self.pose[1])*math.sin(self.pose[2]))
            progress = travel * math.copysign(1, self.linear)
            minimum = .008
        else:
            angle = pose[2]-self.pose[2]
            progress = math.atan2(math.sin(angle), math.cos(angle)) * math.copysign(1, self.angular)
            minimum = .035
        if progress - self.best >= minimum:
            self.best, self.last_change = progress, now
        return now - self.last_change >= 1.0


class TurnBrake:
    """Brake using measured yaw rate, then trim only in the committed direction."""

    def __init__(self, direction, limit, coast_samples=None):
        self.direction = direction
        self.limit = min(limit, .32)
        self.sample = None
        self.rate = 0.0
        self.coast_until = None
        self.trim = False
        self.coast_samples = coast_samples
        self.coast_start = None

    def command(self, yaw, stamp, remaining, now):
        if stamp is not None and (self.sample is None or stamp != self.sample[0]):
            if self.sample is not None:
                elapsed = stamp - self.sample[0]
                if .02 <= elapsed <= .35:
                    delta = self.direction * math.remainder(yaw - self.sample[1], math.tau)
                    self.rate = .4*self.rate + .6*max(0.0, min(1.4, delta/elapsed))
            self.sample = (stamp, yaw)

        distance = self.direction * remaining
        if self.coast_until is not None:
            if now < self.coast_until:
                return 0.0
            self.coast_until = None
            if self.coast_start is not None:
                before, speed, initial_stamp = self.coast_start
                travel = before - distance
                if (stamp is not None and initial_stamp is not None and stamp > initial_stamp
                        and .005 <= travel <= .17 and speed >= .08):
                    self.coast_samples.append(max(.16, min(.55, travel / speed)))
                self.coast_start = None
            if distance <= .04:
                return None
            self.trim = True
        if self.coast_samples is not None:
            # Start with a cautious coast model and adapt independently for each direction.
            seconds = median(self.coast_samples) if len(self.coast_samples) >= 3 else .36
            if not self.trim and distance <= min(.17, .018 + seconds*max(.08, self.rate)):
                self.coast_start = distance, self.rate, stamp
                self.coast_until = now + .30
                return 0.0
            if distance <= .025:
                return None
            limit = min(self.limit, .09 if self.trim else .22)
            return self.direction * min(limit, max(.06, .95*distance))
        if distance <= .025:
            return None
        if not self.trim and self.rate >= .16 and distance <= min(.18, .025 + .29*self.rate):
            self.coast_until = now + .30
            return 0.0
        limit = min(self.limit, .13) if self.trim else self.limit
        return self.direction * min(limit, max(.06, 1.15*distance))


class ContinuousPlanning:
    """Planner probe, measured-boundary admission and a single continuation slot."""

    def init_continuous_planning(self):
        self.lookahead_task = None
        self.lookahead_started = 0.0
        self.lookahead_cooldown = 0
        self.lookahead_skip = None
        self.lookahead_status = {'state': 'idle'}
        self.plan_preparing = False
        self.prefetched_handoff = False
        self.boundary_started = None

    def before_trajectory_step(self, plan_id, remaining, control_endpoint):
        speed_mode = enabled(getattr(self, 'experiment', 0), INFERENCE)
        refresh = 'stop' in remaining
        if refresh and (not speed_mode or remaining[-1] != 'stop' or 'stop' in remaining[:-1]
                        or not all(self.action_spec[action].get('linear_m_s', 0) > 0
                                   for action in remaining[:-1])):
            return
        if (self.lookahead_task is not None or self.finished.is_set() or remaining == ['stop']
                or plan_id <= self.lookahead_cooldown or not self.fresh() or not self.control_link_ok()):
            return
        if refresh:
            remaining = remaining[:-1]
        latency = max(list(self.latencies)[-4:] or [2.0])
        timings = getattr(self, 'motion_step_timings', {})
        eta = sum(median(timings[action]) if timings.get(action)
                  else .75*remaining_seconds([action], self.action_spec) for action in remaining)
        if len(remaining) > 1 and eta > min(20.0, latency + 3.0):
            return
        map_pose = self.get_pose()
        control_pose = self.get_control_pose()
        if map_pose is None or control_pose is None or anchor(self.memory_scope.export()) is None:
            return
        # The executor's endpoint is in odom; forecast from it in the map frame.
        endpoint = map_endpoint(control_endpoint, control_pose, map_pose)
        visual = getattr(self, 'motion_visual_state', {})
        target = visual.get('target', {})
        travel, turn = pose_delta(map_pose, endpoint)
        # The same image after a large viewpoint change cannot verify a visual
        # objective. Reserve GPU time for the endpoint frame in those cases.
        if (target.get('last_seen') and (target.get('status') != 'visible'
                or travel > .24 or turn > math.pi/8)
                or any('angle_rad' in self.action_spec[action] for action in remaining)):
            if self.lookahead_skip != plan_id:
                self.lookahead_skip = plan_id
                self.log('events', dict(event='lookahead_deferred', parent_plan_id=plan_id,
                                        reason='endpoint_camera_required'))
            return
        self.lookahead_status = dict(state='thinking', parent_plan_id=plan_id)
        self.lookahead_started = time.monotonic()
        self.plan_preparing = True
        self.lookahead_task = asyncio.create_task(
            self.prepare_continuation(plan_id, list(remaining), endpoint, dict(self.execution_totals),
                                      **({'refresh': True} if refresh else {})),
            name='strategy5_next_trajectory',
        )

    async def prepare_continuation(self, parent, remaining, endpoint, totals, *, refresh=False):
        try:
            captured, _, created = await asyncio.to_thread(self.snapshot, forecast=True)
            snapshot_s = time.monotonic() - self.lookahead_started
            revision = self.visual_revision
            work = partial(continuation_observation, captured, endpoint, parent, remaining,
                           self.action_spec, self._snapshot_grid, totals)
            forecast = await asyncio.get_running_loop().run_in_executor(getattr(self, 'snapshot_worker', None), work)
            geometry_s = time.monotonic() - self.lookahead_started - snapshot_s
            forecast['memory_update'] = {}
            if refresh:
                forecast['pipeline']['requires_endpoint_visual_confirmation'] = True
            mission_started = time.monotonic()
            mission = self.mission_workers.decorate(forecast, speculative=True)
            timing.rover_event(self, 'forecast_prepare', snapshot_id=forecast['snapshot_id'],
                               parent_plan_id=parent, snapshot_s=snapshot_s, geometry_s=geometry_s,
                               mission_s=time.monotonic()-mission_started)
            self.log('events', dict(event='lookahead_started', parent_plan_id=parent,
                                   snapshot_id=forecast['snapshot_id'], planned_start_pose=endpoint,
                                   prepare_s=time.monotonic()-self.lookahead_started,
                                   snapshot_s=snapshot_s, geometry_s=geometry_s))
            reply = await self.infer_plan(forecast)
            self.lookahead_status = dict(state='ready', parent_plan_id=parent, latency_s=reply['latency_s'])
            return Continuation(reply, forecast, created, revision, mission)
        except Exception as error:
            self.log('events', dict(event='lookahead_error', parent_plan_id=parent, error=repr(error)))
            return None
        finally:
            self.plan_preparing = False

    def candidate_ready(self):
        task = self.lookahead_task
        return task.result() if task is not None and task.done() and not task.cancelled() else None

    def continuation_rejection(self, candidate, parent, control, pose):
        previous = candidate.observation
        if not control['valid'] or previous['control_reference']['epoch'] != control['epoch']:
            return 'control_odometry_unavailable_or_reset'
        current_scope = anchor(self.memory_scope.export())
        if current_scope is None or current_scope != anchor(previous['memory_context']):
            return 'map_anchor_changed'
        if self.mission_workers.goal != previous['mission_context']['subgoal']:
            return 'subgoal_changed'
        speed_mode = enabled(getattr(self, 'experiment', 0), INFERENCE)
        refresh = previous['pipeline'].get('requires_endpoint_visual_confirmation', False)
        new_evidence = (candidate.visual_revision != self.visual_revision
                        and self.visual_revision_stamp > previous['camera_stamp'])
        if refresh or (speed_mode and new_evidence):
            if refresh and parent.get('outcome') != 'observation_requested':
                return 'requested_observation_pending'
            actions = candidate.reply.get('actions', ())
            walk = actions[:-1] if actions and actions[-1] == 'stop' else actions
            if (not walk or any(self.action_spec[action].get('linear_m_s', 0) <= 0 for action in walk)
                    or sum(self.action_spec[action]['max_distance_m'] for action in walk) > .201):
                return 'continuation_depends_on_new_geometry'
            latest = getattr(self, 'motion_visual_state', {})
            compatible = refresh_continuation_compatible(
                candidate.reply.get('target_visual_state'), latest, pose, self.now(), previous['camera_stamp'])
            if not compatible:
                return 'fresh_endpoint_visual_confirmation_required' if refresh else 'new_visual_evidence'
            new_evidence = False
        reason = promotion_reason(candidate.reply, previous, pose, parent,
                                  age=time.monotonic()-candidate.created,
                                  fresh=not self.finished.is_set() and self.fresh(),
                                  link_ok=self.control_link_ok(), new_evidence=new_evidence)
        if reason:
            return reason
        if candidate.reply['action'] == 'stop':
            return 'fresh_observation_requested'
        if (candidate.reply.get('ordinary_target_approach')
                and longitudinal_return(getattr(self, 'plan_history', ()), control, previous['snapshot_id'])):
            return 'measured_longitudinal_return'
        return self.first_action_rejection(candidate.reply['action'])

    def keep_motion_at_step_end(self):
        progress = self.trajectory_progress
        if not progress or progress['step'] != progress['total'] or not self.stop_pub.moving:
            return False
        candidate = self.candidate_ready()
        if candidate is None or not same_translation(self.action_label, candidate.reply['action'], self.action_spec):
            return False
        parent = dict(plan_id=progress['plan_id'], outcome='completed')
        control = self.local_odometry.snapshot(self.now())
        self.prefetched_handoff = self.continuation_rejection(candidate, parent, control, self.get_pose()) is None
        return self.prefetched_handoff

    def keep_motion_at_plan_end(self):
        return self.prefetched_handoff and self.stop_pub.armed and self.stop_pub.moving

    async def finish_trajectory_planning(self):
        boundary = time.monotonic()
        self.boundary_started = boundary
        task = self.lookahead_task
        parent = self.last_plan_outcome or {}
        reason = 'no_continuation'
        promoted = False
        try:
            if task is None:
                return False
            outcome = parent.get('outcome')
            refresh_ready = (outcome == 'observation_requested'
                             and enabled(getattr(self, 'experiment', 0), INFERENCE))
            if self.finished.is_set() or (outcome != 'completed' and not refresh_ready):
                reason = 'parent_interrupted'
                return False
            if not task.done():
                self.state = 'waiting_for_continuation'
                # An unfinished server request already holds the GPU. Bound the
                # wait by recent model latency and the forecast freshness budget.
                elapsed = boundary - self.lookahead_started
                estimate = max(list(self.latencies)[-4:] or [2.0])
                grace = max(0.0, min(.15, 25.0 - elapsed, estimate + 1.5 - elapsed))
                await asyncio.wait({task}, timeout=grace)
            candidate = self.candidate_ready()
            if candidate is None:
                reason = 'lookahead_error' if task.done() else 'lookahead_deadline'
                return False
            control = self.local_odometry.snapshot(self.now())
            pose = self.get_pose()
            reason = self.continuation_rejection(candidate, parent, control, pose)
            if (reason == 'fresh_endpoint_visual_confirmation_required'
                    and (getattr(self, 'motion_inflight', False) or self.motion_frames.pending)):
                # The endpoint frame was sampled while driving. Give that already
                # queued report a short chance before starting a full new inference.
                self.vision_progress.clear()
                try:
                    await asyncio.wait_for(self.vision_progress.wait(), timeout=.25)
                except asyncio.TimeoutError:
                    pass
                control = self.local_odometry.snapshot(self.now())
                pose = self.get_pose()
                reason = self.continuation_rejection(candidate, parent, control, pose)
            if reason is not None:
                return False
            if refresh_ready and not candidate.observation['pipeline'].get('requires_endpoint_visual_confirmation'):
                reason = 'fresh_observation_requested'
                return False
            observation = dict(candidate.observation, pose=list(pose), control_reference=control)
            reply = candidate.reply
            self.display_plan(reply, prefetched=True)
            self.mission_pending = candidate.mission_pending
            await self.queue_decision(reply, observation, boundary)
            promoted = True
            return True
        finally:
            self.lookahead_task = None
            self.plan_preparing = False
            self.prefetched_handoff = False
            if not promoted:
                self.stop_pub.armed = False
                self.stop_pub.stop()
            if task is not None:
                if not promoted and reason != 'parent_interrupted' and isinstance(parent.get('plan_id'), int):
                    # Snapshot IDs are increasing, including speculative ones.
                    self.lookahead_cooldown = parent['plan_id'] + 3
                self.lookahead_status = dict(state='promoted' if promoted else 'discarded', reason=reason)
                self.log('events', dict(event='lookahead_promoted' if promoted else 'lookahead_discarded',
                                       parent_plan_id=parent.get('plan_id'), reason=reason,
                                       boundary_wait_s=time.monotonic()-boundary, motors_held=promoted and self.stop_pub.moving))
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
