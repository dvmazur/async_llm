import asyncio
import ast
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase

import numpy as np
from PIL import Image

from robot_sim.candidate_nav.geometry import Grid
from robot_sim.candidate_nav.inference_admission import (
    ForecastAbandoned, PolicyAdmission, check_forecast, forecast_abandoned,
)
from robot_sim.candidate_nav.mission_context import MEMORY
from robot_sim.candidate_nav.mission_policy import evaluate_mission
from robot_sim.candidate_nav.snapshot_media import accumulated_image, snapshot_images
from robot_sim.candidate_nav.action_plan import ACTION_PLAN_SPEC
from robot_sim.candidate_nav.trajectory_policy import (
    clear_approach_alignment, clear_approach_budget, extend_clear_approach, fast_clear_approach,
)


class AdmissionTests(IsolatedAsyncioTestCase):
    async def test_dispatcher_releases_abandoned_forecast_without_finishing_its_decode(self):
        source = Path(__file__).resolve().parents[1] / 'candidate_nav/llm.py'
        run = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.AsyncFunctionDef) and n.name == 'run')
        entered, ready = asyncio.Event(), asyncio.Event()
        servers, recorded = [], []

        class Model:
            rank, world = 0, 1

            def __init__(self, args):
                self.metadata = {}
                self.tokens = SimpleNamespace(encode=lambda *args, **kwargs: [])

            async def decide(self, packet, publish):
                if packet.get('pipeline'):
                    entered.set()
                    for _ in range(100):
                        await asyncio.sleep(.02)
                        check_forecast()
                return {'snapshot_id': packet['snapshot_id']}

            async def close(self):
                pass

        class Memory:
            def __init__(self, *args):
                pass

            async def prepare(self, packet):
                return packet

            async def record(self, packet, result):
                recorded.append(packet['snapshot_id'])

            async def close(self):
                pass

        class AsyncioProxy:
            def __getattr__(self, name):
                return getattr(asyncio, name)

            async def start_server(self, *args, **kwargs):
                server = await asyncio.start_server(*args, **kwargs)
                servers.append(server)
                ready.set()
                return server

        scope = dict(asyncio=AsyncioProxy(), torch=SimpleNamespace(set_num_threads=lambda n: None),
                     AsyncCandidatePolicy=Model, MemoryCoordinator=Memory, json=json,
                     os=os, time=time, __file__=str(source))
        exec(compile(ast.Module(body=[run], type_ignores=[]), str(source), 'exec'), scope)
        serving = asyncio.create_task(scope['run'](SimpleNamespace(port=0)))
        writers = []
        try:
            await asyncio.wait_for(ready.wait(), 1)
            port = servers[0].sockets[0].getsockname()[1]
            _, forecast = await asyncio.open_connection('127.0.0.1', port)
            writers.append(forecast)
            forecast.write(b'{"snapshot_id":1,"pipeline":{"speculative":true}}\n')
            await forecast.drain()
            await asyncio.wait_for(entered.wait(), 1)
            forecast.close()
            reader, current = await asyncio.open_connection('127.0.0.1', port)
            writers.append(current)
            current.write(b'{"snapshot_id":2}\n')
            await current.drain()
            result = json.loads(await asyncio.wait_for(reader.readline(), .8))
            self.assertEqual(result['snapshot_id'], 2)
            self.assertEqual(recorded, [2])
        finally:
            for writer in writers:
                writer.close()
            await asyncio.gather(*(writer.wait_closed() for writer in writers), return_exceptions=True)
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)

    async def test_control_is_admitted_before_queued_background_work(self):
        queue = PolicyAdmission()
        order = []

        async def request(priority):
            async with queue.slot(priority):
                order.append(priority)

        async with queue.slot(0):
            background = asyncio.create_task(request(2))
            forecast = asyncio.create_task(request(1))
            current = asyncio.create_task(request(0))
            canceled = asyncio.create_task(request(0))
            await asyncio.sleep(0)
            canceled.cancel()
            await asyncio.gather(canceled, return_exceptions=True)
        await asyncio.gather(background, forecast, current)
        self.assertEqual(order, [0, 1, 2])

    async def test_abandoned_forecast_does_not_affect_another_request(self):
        token = forecast_abandoned.set(lambda: True)
        try:
            with self.assertRaises(ForecastAbandoned):
                check_forecast()
        finally:
            forecast_abandoned.reset(token)
        check_forecast()

    async def test_measured_memory_has_no_model_dependency(self):
        base = dict(protocol=MEMORY, snapshot_id=2, map_version=3, measured_only=True,
                    event={'kind': 'blocked', 'plan_id': 1})
        self.assertEqual((await evaluate_mission(None, dict(base, notes=[])))['choice'], 'K')
        self.assertEqual((await evaluate_mission(None, dict(base, notes=[base['event']])))['choice'], 'S')


class PerceptionTests(TestCase):
    def test_stable_map_pixels_do_not_change_when_only_pose_and_version_change(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            grid = Grid(np.zeros((20, 30), dtype=np.int16), .025, (0, 0), stamp=3)
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as worker:
                worker.submit(snapshot_images, Image.new('RGB', (16, 12)), grid,
                              (.1, .1, 0), [], [], None, [], folder).result(timeout=15)
                before, a = worker.submit(accumulated_image, grid, (.1, .1, 0), [], grid, 3, folder).result(timeout=15)
                grid.version += 1
                after, b = worker.submit(accumulated_image, grid, (.2, .2, 1), [], grid, 4, folder).result(timeout=15)
            self.assertEqual(before, after)
            self.assertNotEqual(a['rover_pixel'], b['rover_pixel'])
            self.assertFalse(b['overlays_in_image'])
            self.assertTrue((folder / 'camera.png').exists())

    def test_fast_path_keeps_full_assessment_for_blocked_or_compound_tasks(self):
        clear = dict(target={'status': 'visible'}, scene_directions=dict(left='O', center='O', right='O'))
        options = [dict(turn_actions=[], translation_label='F', then_forward_steps=3)]
        self.assertTrue(fast_clear_approach('A', clear, .02, {}, options, ['F']))
        self.assertFalse(fast_clear_approach('T', clear, .02, {}, options, ['F']))
        self.assertFalse(fast_clear_approach('A', clear, .40, {}, options, ['F']))
        clear['scene_directions']['center'] = 'B'
        self.assertFalse(fast_clear_approach('A', clear, .02, {}, options, ['F']))

    def test_clear_progress_finishes_with_normal_steps_and_respects_budget(self):
        visual = dict(target={'last_seen': {'stamp': 2., 'bbox_pct': [53, 33, 68, 63]}},
                      scene_directions=dict(left='O', center='O', right='O'))
        target = SimpleNamespace(visible=True, clipped=False, region=[], bearing=lambda _: (-.22, .33))
        observation = dict(camera_pose_paired=True, camera_stamp=2., pose=[0, 0, 0],
                           first_motion_checks={'forward': {'allowed': True, 'reason': 'clear'}},
                           sensors={'lidar_min_m': {'front': 1.448}}, action_spec=ACTION_PLAN_SPEC)
        options = [dict(turn_actions=[], translation_label='F', then_forward_steps=10)]
        budget = clear_approach_budget(visual, target, observation, options, ['F', 'G', 'S'])
        self.assertEqual(budget, .40)
        self.assertEqual(extend_clear_approach('G', budget, options, ACTION_PLAN_SPEC, [], 7), list('GFFF'))
        self.assertEqual(extend_clear_approach('F', budget, options, ACTION_PLAN_SPEC, [], 2), list('FF'))
        self.assertEqual(extend_clear_approach('F', budget, [dict(options[0], then_forward_steps=2)],
                                               ACTION_PLAN_SPEC, [], 7), list('FF'))

        for changed in ('stale_camera', 'blocked_camera', 'near', 'blocked_scan', 'short_map'):
            with self.subTest(changed=changed):
                frame, packet, routes = copy.deepcopy((visual, observation, options))
                if changed == 'stale_camera':
                    packet['camera_stamp'] += .5
                elif changed == 'blocked_camera':
                    frame['scene_directions']['center'] = 'B'
                elif changed == 'near':
                    packet['sensors']['lidar_min_m']['front'] = .188
                elif changed == 'blocked_scan':
                    packet['first_motion_checks']['forward']['allowed'] = False
                else:
                    routes[0]['then_forward_steps'] = 2
                self.assertEqual(clear_approach_budget(frame, target, packet, routes, ['F', 'G', 'S']), 0.)

    def test_off_axis_target_uses_one_clear_turn_before_advancing(self):
        visual = dict(target={'last_seen': {'stamp': 2., 'bbox_pct': [22, 18, 44, 53]}},
                      scene_directions=dict(left='O', center='O', right='O'))
        target = SimpleNamespace(visible=True, clipped=False, bearing=lambda _: tuple(map(math.radians, (18.3, 22.4))))
        gate = dict(allowed=True, reason='clear')
        observation = dict(camera_pose_paired=True, camera_stamp=2., pose=[0, 0, 0],
                           sensors={'lidar_min_m': {'front': 1.005}},
                           first_motion_checks={'left': gate, 'left_11_25': gate, 'right': gate},
                           heading_options=[dict(turn_actions=[name], turn_sweep_known_free=True,
                                                 known_forward_m=.95, turn_degrees=angle)
                                            for name, angle in (('left', 22.5), ('left_11_25', 11.25), ('right', -22.5))])
        allowed = ['L', 'Q', 'R', 'F', 'S']
        self.assertEqual(clear_approach_alignment(visual, target, observation, allowed), 'L')
        self.assertEqual(clear_approach_alignment(visual, target, observation, allowed[1:]), 'Q')

        for changed in ('camera', 'scan', 'map', 'reliable_forward_space', 'near'):
            with self.subTest(changed=changed):
                frame, packet = copy.deepcopy((visual, observation))
                if changed == 'camera':
                    frame['scene_directions']['left'] = 'B'
                elif changed == 'scan':
                    packet['first_motion_checks'] = {'left': dict(allowed=False, reason='swept_margin')}
                elif changed == 'map':
                    for row in packet['heading_options']:
                        row['turn_sweep_known_free'] = False
                elif changed == 'reliable_forward_space':
                    for row in packet['heading_options']:
                        row['known_forward_m'] = .30
                else:
                    packet['sensors']['lidar_min_m']['front'] = .19
                self.assertIsNone(clear_approach_alignment(frame, target, packet, allowed))
