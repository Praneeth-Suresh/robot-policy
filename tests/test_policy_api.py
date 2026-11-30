"""Policy API, lock-step runner and monitor hooks on the pinned pusht/dp checkpoint (#11 #12 #28).

The checkpoint tests are skipped where torch, diffusers or the checkpoint are absent.
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "Push-T"))

from core import monitor  # noqa: E402

_HAVE = (all(importlib.util.find_spec(m) for m in ("torch", "diffusers", "zarr", "pymunk"))
         and (_ROOT / "Push-T/checkpoints/pusht_state_100ep_dp.ckpt").is_file()
         and (_ROOT / "Push-T/data/pusht_cchi_v7_replay.zarr.zip").is_file())


class MonitorTests(unittest.TestCase):
    def test_dispersion_signal_alarm_and_scalars(self) -> None:
        watcher = monitor.DispersionMonitor(n_samples=4, alarm=1.0)
        tight = np.zeros((4, 16, 2))
        wide = np.stack([np.full((16, 2), v) for v in (-5.0, 5.0, -5.0, 5.0)])
        watcher.on_replan(np.zeros((2, 5)), tight)
        watcher.on_step({})
        watcher.on_step({})
        watcher.on_replan(np.zeros((2, 5)), wide)
        self.assertEqual([t["value"] for t in watcher.trace], [0.0, 5.0])
        self.assertEqual(watcher.first_alarm_step, 2)
        self.assertEqual(watcher.scalars(), {"monitor_dispersion_max": 5.0,
                                            "monitor_first_alarm_step": 2.0})
        self.assertEqual(monitor.lead_time(2, 10), 8)
        self.assertIsNone(monitor.lead_time(None, 10))

    def test_base_monitor_is_a_no_op(self) -> None:
        base = monitor.Monitor()
        base.on_replan(None, None)
        base.on_step({})
        self.assertEqual((base.step, base.trace, base.scalars()), (1, [], {}))


@unittest.skipUnless(_HAVE, "needs torch, diffusers, zarr, pymunk and the pinned checkpoint")
class PolicyApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from core import policy_api
        cls.api = policy_api
        cls.policy = policy_api.load_policy("pusht/dp", device="cpu")
        cls.obs = np.array([[256.0, 400.0, 256.0, 300.0, 0.5]] * 2)

    def test_shapes_seed_determinism_and_sampler_options(self) -> None:
        a = self.policy.sample(self.obs, n=3, seed=1, sampler="ddim", num_inference_steps=4)
        b = self.policy.sample(self.obs, n=3, seed=1, sampler="ddim", num_inference_steps=4)
        c = self.policy.sample(self.obs, n=3, seed=2, sampler="ddim", num_inference_steps=4)
        self.assertEqual(a.shape, (3, 16, 2))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(((a >= -1) & (a <= 513)).all())
        batch = self.policy.sample(np.stack([self.obs, self.obs]), n=2, seed=1,
                                   sampler="ddim", num_inference_steps=4)
        self.assertEqual(batch.shape, (2, 2, 16, 2))

    def test_history_of_any_length(self) -> None:
        one = self.policy.sample(self.obs[:1], n=1, seed=1, sampler="ddim", num_inference_steps=2)
        two = self.policy.sample(self.obs, n=1, seed=1, sampler="ddim", num_inference_steps=2)
        longer = self.policy.sample(np.vstack([self.obs, self.obs]), n=1, seed=1,
                                    sampler="ddim", num_inference_steps=2)
        self.assertTrue(np.array_equal(one, two))
        self.assertTrue(np.array_equal(two, longer))

    def test_guide_callback_moves_the_samples(self) -> None:
        import torch
        plain = self.policy.sample(self.obs, seed=1, sampler="ddim", num_inference_steps=4)
        pushed = self.policy.sample(self.obs, seed=1, sampler="ddim", num_inference_steps=4,
                                    guide=lambda x0, t: torch.full_like(x0, -0.05))
        self.assertGreater(float(np.abs(pushed - plain).mean()), 1.0)

    def test_unsupported_conditioning_is_refused_not_ignored(self) -> None:
        with self.assertRaisesRegex(ValueError, "cond_dim=0"):
            self.policy.sample(self.obs, cond=[0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "Unknown sampler"):
            self.policy.sample(self.obs, sampler="euler")

    def test_describe_records_what_a_manifest_needs(self) -> None:
        self.assertEqual(
            self.policy.describe("ddim", 8),
            {"policy": "pusht/dp", "checkpoint_sha256": self.policy.checkpoint_sha256,
             "sampler": "ddim", "num_inference_steps": 8})

    def test_a_changed_checkpoint_fails_the_pin_check(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "Push-T/checkpoints"
            target.mkdir(parents=True)
            (target / "pusht_state_100ep_dp.ckpt").write_bytes(b"not the pinned weights")
            with self.assertRaisesRegex(ValueError, "pin changed"):
                self.api.load_policy("pusht/dp", root=temporary)

    def test_lockstep_runner_returns_one_result_per_seed(self) -> None:
        from core.batched import run_lockstep
        results = run_lockstep(self.policy, [100000, 100001], max_steps=16, sampler="ddim",
                               num_inference_steps=4)
        self.assertEqual([r["seed"] for r in results], [100000, 100001])
        self.assertTrue(all(r["steps"] == 16 and r["sampler"] == "ddim" for r in results))
        self.assertTrue(all(0.0 <= r["max_coverage"] <= 1.0 for r in results))
        again = run_lockstep(self.policy, [100000, 100001], max_steps=16, sampler="ddim",
                             num_inference_steps=4)
        self.assertEqual(results, again)


if __name__ == "__main__":
    unittest.main()
