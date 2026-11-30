"""Rotation symmetry, replay buffer, LoRA adapters, fine-tuning and visit runner (#25, #29)."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "Push-T"))

from core import replay, symmetry, visits  # noqa: E402

_CKPT = _ROOT / "Push-T/checkpoints/pusht_state_100ep_dp.ckpt"
_ZARR = _ROOT / "Push-T/data/pusht_cchi_v7_replay.zarr.zip"
_TORCH = importlib.util.find_spec("torch") is not None
_HAVE_ENV = all(importlib.util.find_spec(m) for m in
                ("pymunk", "pygame", "gym", "cv2", "shapely", "skimage"))
_HAVE_ASSETS = _TORCH and _CKPT.is_file() and _ZARR.is_file()


class SymmetryTests(unittest.TestCase):
    def test_rotations_compose_to_identity_and_preserve_distances(self) -> None:
        state = np.array([[100.0, 380.0, 220.0, 150.0, 1.0]])
        self.assertTrue(np.allclose(symmetry.rotate_states(state, 4), state))
        self.assertTrue(np.allclose(
            symmetry.rotate_states(symmetry.rotate_states(state, 1), 3), state))
        rotated = symmetry.rotate_states(state, 1)
        self.assertAlmostEqual(np.linalg.norm(state[0, :2] - state[0, 2:4]),
                               np.linalg.norm(rotated[0, :2] - rotated[0, 2:4]))
        self.assertTrue(np.allclose(symmetry.rotated_goal_pose(0), [256, 256, np.pi / 4]))

    @unittest.skipUnless(_HAVE_ENV, "needs the pusht simulator extra")
    def test_physics_is_equivariant_under_quarter_turns(self) -> None:
        from core.pusht_env import PushTEnv
        for turns in (1, 2, 3):
            env = PushTEnv()
            env.seed(4)
            env.reset()
            twin = PushTEnv(goal_pose=symmetry.rotated_goal_pose(turns))
            twin.seed(4)
            twin.reset()
            start = env.get_state()
            twin.set_state({
                **twin.get_state(),
                "agent_pos": tuple(symmetry.rotate_points(start["agent_pos"], turns)),
                "block_pos": tuple(symmetry.rotate_points(start["block_pos"], turns)),
                "block_angle": float(start["block_angle"] + turns * np.pi / 2),
                "agent_vel": (0.0, 0.0), "block_vel": (0.0, 0.0), "block_angvel": 0.0})
            env.set_state({**start, "agent_vel": (0.0, 0.0), "block_vel": (0.0, 0.0),
                           "block_angvel": 0.0})
            target = np.array(start["block_pos"])
            for step in range(25):
                action = target + np.array([0.0, -40.0 + 3 * step])
                obs, reward, *_ = env.step(action)
                obs_t, reward_t, *_ = twin.step(symmetry.rotate_actions(action, turns))
            self.assertTrue(np.allclose(symmetry.rotate_states(obs, turns)[:4], obs_t[:4],
                                        atol=1e-3), (turns, obs, obs_t))
            self.assertAlmostEqual(float(reward), float(reward_t), places=4)

    def test_canonical_policy_rotates_inputs_back_and_outputs_forward(self) -> None:
        class Probe:
            seen = None

            def sample(self, obs_history, *_args, **_kwargs):
                Probe.seen = np.asarray(obs_history)
                return np.tile(np.array([300.0, 255.5]), (3, 1))

        obs = symmetry.rotate_states(np.array([[100.0, 380.0, 220.0, 150.0, 1.0]] * 2), 1)
        wrapped = symmetry.CanonicalPolicy(Probe(), 1)
        out = wrapped.sample(obs)
        self.assertTrue(np.allclose(Probe.seen[0], [100.0, 380.0, 220.0, 150.0, 1.0]))
        self.assertTrue(np.allclose(out[0], symmetry.rotate_points([300.0, 255.5], 1)))


class ReplayTests(unittest.TestCase):
    def test_windows_pad_like_the_demo_dataset_and_roundtrip(self) -> None:
        buffer = replay.RolloutBuffer()
        for length in (10, 12):
            obs = np.arange(length * 5, dtype=float).reshape(length, 5)
            buffer.record_episode(obs, obs[:, :2], obs, np.linspace(0, 0.9, length),
                                  {"object": "T"})
        self.assertEqual(len(buffer), 22)
        windows = buffer.windows()
        self.assertEqual(windows["obs"].shape[1:], (2, 5))
        self.assertEqual(windows["action"].shape[1:], (16, 2))
        self.assertTrue(np.array_equal(windows["obs"][0][0], windows["obs"][0][1] * 0
                                       + buffer.arrays()["obs"][0]))  # padded start
        only_second = buffer.windows(episodes=[1])
        self.assertLess(len(only_second["obs"]), len(windows["obs"]))
        self.assertEqual(buffer.final_coverage(), [0.9, 0.9])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "b.npz"
            buffer.save(path)
            again = replay.RolloutBuffer.load(path)
        self.assertTrue(np.array_equal(again.arrays()["obs"], buffer.arrays()["obs"]))
        with self.assertRaises(ValueError):
            buffer.record_episode(np.zeros((3, 5)), np.zeros((2, 2)), np.zeros((3, 5)), np.zeros(3))
        with self.assertRaises(ValueError):
            buffer.windows(episodes=[9])


@unittest.skipUnless(_TORCH, "needs torch")
class AdapterTests(unittest.TestCase):
    def test_lora_starts_as_identity_trains_only_adapters_and_merges_exactly(self) -> None:
        import torch
        from torch import nn

        from core import adapters
        torch.manual_seed(0)
        class Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
                self.conv = nn.Conv1d(4, 6, 3, padding=1)

            def forward(self, x, y):
                return self.mlp(x), self.conv(y)

        base = Wrapper()
        x, y = torch.randn(5, 8), torch.randn(5, 4, 9)
        before = [t.clone() for t in base(x, y)]
        self.assertEqual(adapters.add_lora(base, rank=2), 3)
        self.assertTrue(all(torch.allclose(a, b) for a, b in zip(before, base(x, y), strict=True)))
        trainable = {id(p) for p in base.parameters() if p.requires_grad}
        self.assertEqual(trainable, {id(p) for p in adapters.lora_parameters(base)})
        for p in adapters.lora_parameters(base):
            p.data.add_(torch.randn_like(p) * 0.1)
        adapted = [t.detach().clone() for t in base(x, y)]
        self.assertFalse(torch.allclose(adapted[0], before[0]))
        self.assertEqual(adapters.merge_lora(base), 3)
        merged = [t.detach() for t in base(x, y)]
        self.assertTrue(all(torch.allclose(a, b, atol=1e-5) for a, b in zip(adapted, merged,
                                                                            strict=True)))


@unittest.skipUnless(_HAVE_ASSETS, "needs torch, the pinned checkpoint and the dataset")
class FineTuneTests(unittest.TestCase):
    def test_unet_adapter_is_identity_small_and_finetune_never_touches_the_pin(self) -> None:
        import torch

        from core import adapters, finetune
        from core.dataset import PushTDataset
        from core.models import ConditionalUnet1D
        digest = hashlib.sha256(_CKPT.read_bytes()).hexdigest()
        net = ConditionalUnet1D(input_dim=2, global_cond_dim=10, updownsample_type="Conv",
                                sin_embedding_scale=1)
        net.load_state_dict(torch.load(_CKPT, map_location="cpu"))
        net.eval()
        sample = torch.randn(2, 16, 2)
        cond = torch.randn(2, 10)
        t = torch.tensor([3, 40])
        reference = net(sample, t, global_cond=cond)
        total = sum(p.numel() for p in net.parameters())
        adapters.add_lora(net, rank=4)
        self.assertTrue(torch.allclose(net(sample, t, global_cond=cond), reference, atol=1e-5))
        self.assertLess(sum(p.numel() for p in adapters.lora_parameters(net)), total * 0.2)
        stats = PushTDataset(dataset_path=str(_ZARR), pred_horizon=16, obs_horizon=2,
                             action_horizon=8).stats
        self.assertEqual(len(stats["obs"]["min"]), 5)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "tuned.ckpt"
            losses = finetune.finetune_from_checkpoint(
                _CKPT, _ZARR, [0, 1], steps=3, out_path=out, quarter_turns=1, lora_rank=4)
            self.assertEqual(len(losses), 3)
            self.assertTrue(out.is_file())
            self.assertTrue(all(np.isfinite(losses)))
            with self.assertRaises(ValueError):
                finetune.finetune_from_checkpoint(_CKPT, _ZARR, [0], 1, _CKPT)
        self.assertEqual(hashlib.sha256(_CKPT.read_bytes()).hexdigest(), digest)

    def test_rotated_demo_windows_are_the_rotation_of_the_originals(self) -> None:
        from core import finetune
        plain = finetune.demo_windows(_ZARR, [0])
        turned = finetune.demo_windows(_ZARR, [0], quarter_turns=1)
        self.assertEqual(plain["obs"].shape, turned["obs"].shape)
        self.assertTrue(np.allclose(symmetry.rotate_states(plain["obs"], 1), turned["obs"]))
        self.assertTrue(np.allclose(symmetry.rotate_actions(plain["action"], 1), turned["action"]))

    def test_cli_episode_parser(self) -> None:
        sys.path.insert(0, str(_ROOT / "Push-T"))
        from train.finetune_from_rollouts import parse_episodes
        self.assertEqual(parse_episodes("0-2,5"), [0, 1, 2, 5])


class VisitTests(unittest.TestCase):
    def test_flags_distinguish_first_return_and_new_object(self) -> None:
        rows = visits.visit_flags(list("ABAC"))
        self.assertEqual([r["return_visit"] for r in rows], [False, False, True, False])
        self.assertEqual([r["new_object"] for r in rows], [True, True, False, True])
        self.assertEqual(rows[2]["visit_number"], 2)

    def test_state_carries_and_a_resumed_run_skips_finished_visits(self) -> None:
        calls = []

        def visit(label, state):
            state = (state or 0) + 1
            calls.append(label)
            return {"coverage": 0.1 * state}, state

        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "visits.jsonl"
            first = visits.run_visits(list("ABA"), visit, log)
            self.assertEqual([round(r["coverage"], 1) for r in first], [0.1, 0.2, 0.3])
            calls.clear()
            resumed = visits.run_visits(list("ABACB"), visit, log,
                                        on_resume=lambda rows: len(rows))
            self.assertEqual(calls, ["C", "B"])
            self.assertEqual([round(r["coverage"], 1) for r in resumed][-2:], [0.4, 0.5])
            self.assertEqual(len(log.read_text().splitlines()), 5)
            self.assertEqual(json.loads(log.read_text().splitlines()[2])["return_visit"], True)
            with self.assertRaisesRegex(ValueError, "does not match"):
                visits.run_visits(list("XBACB"), visit, log)


if __name__ == "__main__":
    unittest.main()
