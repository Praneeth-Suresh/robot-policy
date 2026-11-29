"""The worker's run hook against stand-in research modules: recording must not change a run."""

import importlib.util
import json
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from gsp_lab_robomimic import trial, worker
from test_recording import FakeWrapper

from guided_streaming_policy.lab.tasks.base import TrialCrashed, TrialRequest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
ACTION = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0]

SI_SOURCE = """
def run_si_inference(sigma_infer, title, render=True, save_path=None):
    wrapper.seed(7)
    wrapper.reset()
    rewards = []
    for _ in range(5):
        _, reward, done, _ = wrapper.step(ACTION)
        rewards.append(reward)
    if FAIL:
        raise RuntimeError("runner failed")
    return rewards, []
"""


def fake_module(name: str, source: str, wrapper: FakeWrapper, **extra: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(wrapper=wrapper, ACTION=ACTION, FAIL=False, **extra)
    exec(textwrap.dedent(source), vars(module))  # noqa: S102 - a stand-in for a research script
    return module


class RunHookTests(unittest.TestCase):
    def run_hook(self, module: types.ModuleType, policy: str = "robomimic/si") -> Any:
        request = {"policy": policy, "settings": {"sigma_infer": 0.0}, "condition": "can",
                   "seed": 7, "root": "/unused"}
        with mock.patch.dict(sys.modules, {"inference.inference_si": module}), \
                mock.patch.object(worker, "_seed"):
            return worker._run(request)

    def test_the_run_is_recorded_and_the_wrapper_global_is_restored(self) -> None:
        original = FakeWrapper()
        module = fake_module("inference.inference_si", SI_SOURCE, original)
        record = self.run_hook(module)
        self.assertIs(module.wrapper, original)
        self.assertEqual(len(record.steps), 5)
        self.assertTrue(record.native_success)
        self.assertEqual(record.reason, "task_success")
        self.assertIsNone(record.geometry)

    def test_the_wrapper_global_is_restored_when_the_runner_fails(self) -> None:
        original = FakeWrapper()
        module = fake_module("inference.inference_si", SI_SOURCE, original)
        module.FAIL = True
        with self.assertRaisesRegex(RuntimeError, "runner failed"):
            self.run_hook(module)
        self.assertIs(module.wrapper, original)

    def test_recording_does_not_change_what_reaches_the_environment(self) -> None:
        recorded, unrecorded = FakeWrapper(), FakeWrapper()
        self.run_hook(fake_module("inference.inference_si", SI_SOURCE, recorded))
        module = fake_module("inference.inference_si", SI_SOURCE, unrecorded)
        rewards, _ = module.run_si_inference(0.0, "title", render=False)
        self.assertEqual(recorded.calls, unrecorded.calls)
        self.assertIn("step 7", recorded.calls)
        self.assertEqual(rewards, [0.0, 0.0, 1.0, 1.0, 1.0])


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class ObstacleTests(unittest.TestCase):
    def test_the_obstacle_uses_the_runners_random_calls_in_the_runners_order(self) -> None:
        import numpy

        trajectory = numpy.arange(300.0).reshape(100, 3)
        numpy.random.seed(4)
        placed = worker.place_obstacle(trajectory, 0.02, 0.0, numpy.float32)
        numpy.random.seed(4)
        index = numpy.random.randint(2, 4)
        jitter = numpy.random.uniform(-0.02, 0.02, size=2)
        expected = trajectory[index] + numpy.array([jitter[0], jitter[1], 0.0], dtype=numpy.float32)
        self.assertTrue(numpy.array_equal(placed, expected))

    def test_a_short_unguided_rollout_is_skipped_as_the_runners_skip_it(self) -> None:
        import numpy

        with self.assertRaises(worker.SeedSkipped):
            worker.place_obstacle(numpy.zeros((9, 3)), 0.02, 0.0, numpy.float64)

    def test_the_whole_obstacle_flow_records_the_guided_pass_only(self) -> None:
        import numpy

        source = """
        def run_ssip_teg_inference(obstacle_pos_phys, guidance_scale=15.0, activation_dist=0.6,
                                   N_ensemble=16, update_interval=4, K_horizon=3, seed=0,
                                   collect_trajectory=False, render=True):
            wrapper.seed(seed)
            wrapper.reset()
            for _ in range(3):
                wrapper.step(ACTION)
            if collect_trajectory:
                return [], UNGUIDED_MAX, numpy.arange(300.0).reshape(100, 3), False
            return [], 1.0, numpy.zeros((0, 3)), True
        """
        wrapper = FakeWrapper()
        module = fake_module("inference.inference_steg", source, wrapper, numpy=numpy,
                             UNGUIDED_MAX=1.0)
        settings = {"guidance_scale": 10.0, "activation_dist": 0.3, "N_ensemble": 32,
                    "update_interval": 1, "K_horizon": 4}
        request = {"policy": "robomimic/steg", "settings": settings, "condition": "can",
                   "seed": 1, "root": "/unused"}
        with mock.patch.dict(sys.modules, {"inference.inference_steg": module}), \
                mock.patch.object(worker, "_seed"):
            record = worker._run(request)
        self.assertEqual(len(record.steps), 3)
        self.assertEqual(record.native["guided_collision"], True)
        self.assertIn("geometry", record.fields_present)
        self.assertEqual(len(record.geometry["obstacles"][0]["position"]), 3)
        module.UNGUIDED_MAX = 0.0
        with mock.patch.dict(sys.modules, {"inference.inference_steg": module}), \
                mock.patch.object(worker, "_seed"), self.assertRaises(worker.SeedSkipped):
            worker._run(request)


class TrialProcessTests(unittest.TestCase):
    def test_a_missing_result_file_is_a_crashed_trial_with_the_worker_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Robomimic").mkdir()
            request = TrialRequest("robomimic/si", {"sigma_infer": 0.0}, "can", 0)
            with mock.patch.object(trial, "subprocess") as fake:
                fake.run.return_value = types.SimpleNamespace(returncode=-9, stdout="killed")
                fake.TimeoutExpired = TimeoutError
                fake.DEVNULL = -3
                with self.assertRaisesRegex(TrialCrashed, "exited with code -9.*killed"):
                    trial.run_robomimic_trial(request, root)

    def test_a_record_survives_the_json_round_trip(self) -> None:
        document = {"steps": [{"step": 0}], "reset_state_fingerprint": "f", "native_success": True,
                    "terminated": False, "truncated": False, "reason": "task_success",
                    "native": {}, "geometry": None, "fields_present": ["obs"]}
        record = trial.record_from_document(json.loads(json.dumps(document)))
        self.assertEqual((record.native_success, record.fields_present), (True, ("obs",)))

    @unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "the worker seeds numpy and torch")
    def test_a_stand_in_checkout_runs_end_to_end_in_a_worker_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "Robomimic" / "inference"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "inference_si.py").write_text(textwrap.dedent('''
                import sys
                sys.path.insert(0, %r)
                from test_recording import FakeWrapper
                wrapper = FakeWrapper()
                ACTION = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0]
                def run_si_inference(sigma_infer, title, render=True, save_path=None):
                    wrapper.seed(1)
                    wrapper.reset()
                    rewards = [wrapper.step(ACTION)[1] for _ in range(4)]
                    return rewards, []
            ''' % str(Path(__file__).parent)), encoding="utf-8")
            request = TrialRequest("robomimic/si", {"sigma_infer": 0.0}, "can", 1)
            record = trial.run_robomimic_trial(request, root)
        self.assertEqual(len(record.steps), 4)
        self.assertTrue(record.native_success)
        self.assertEqual(record.reason, "task_success")


if __name__ == "__main__":
    unittest.main()
