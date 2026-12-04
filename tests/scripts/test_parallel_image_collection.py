import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from minisgl_examples.training.image_steering import collect


def write_tickets(device, port, args, indices, counter, total, destinations):
    # Exclusive creation makes a duplicate ticket an error even across processes.
    for idx, k, output in collect.assigned_jobs(counter, args.start, total, destinations):
        with (output / f"{indices[idx]}.json").open("x") as f:
            json.dump([idx, k, port], f)
    (args.output / f"worker-{device}").write_text(str(port))


def failing_worker(*args):
    raise SystemExit(7)


class ParallelImageCollectionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.args = Namespace(
            start=3, end=8, k_steps=None, budget=1024, distributed_port=12345,
            output=Path(directory.name) / "rollouts",
        )
        self.ids = [f"id-{i}" for i in range(10)]

    def test_sweep_covers_each_pair_once_across_noncontiguous_devices(self):
        with patch.object(collect, "worker", write_tickets):
            collect.collect(self.args, self.ids, ["2", "5", "7"])
        for k in collect.POSITIONS:
            records = list((self.args.output / f"k_{k}").glob("*.json"))
            self.assertEqual({p.stem for p in records}, set(self.ids[3:8]))
            for path in records:
                idx, position, port = json.loads(path.read_text())
                self.assertEqual((self.ids[idx], position), (path.stem, k))
                self.assertIn(port, range(12345, 12348))
        for rank, device in enumerate(["2", "5", "7"]):
            self.assertEqual((self.args.output / f"worker-{device}").read_text(), str(12345 + rank))

    def test_single_position_and_more_devices_than_jobs(self):
        self.args.end = 4
        self.args.k_steps = 16
        with patch.object(collect, "worker", write_tickets):
            collect.collect(self.args, self.ids, ["3", "5"])
        self.assertEqual({p.name for p in self.args.output.iterdir()}, {"id-3.json", "worker-3"})
        self.assertEqual(json.loads((self.args.output / "id-3.json").read_text()), [3, 16, 12345])

    def test_worker_failure_fails_collection(self):
        with patch.object(collect, "worker", failing_worker), self.assertRaisesRegex(RuntimeError, "status 7"):
            collect.collect(self.args, self.ids, ["1", "3"])
