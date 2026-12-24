"""The shipped cluster profile remains usable without a configured host."""

import unittest
from pathlib import Path

from guided_streaming_policy.slurm import prepare


class ExampleProfileTests(unittest.TestCase):
    def test_example_queues_gpu_allocation(self):
        root = Path(__file__).resolve().parents[2]
        plan = prepare(root / "lab/slurm/example.json", ["lab", "run"])
        self.assertIn("--gres=gpu:1", plan.command[-1])
        self.assertIn("--partition=gpu", plan.command[-1])
        self.assertIn("torch.cuda.is_available()", plan.script)
