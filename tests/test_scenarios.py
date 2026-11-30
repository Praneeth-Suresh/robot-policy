"""Scenario, trigger, latency and fault helpers for Push-T (issues #18, #19, #20, #27)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
_PUSHT = Path(__file__).resolve().parents[1] / "Push-T"
sys.path.insert(0, str(_PUSHT))

from core import faults, latency, obstacles, scenario  # noqa: E402

try:
    from core.pusht_env import PushTEnv
except ImportError:
    PushTEnv = None


def _path() -> np.ndarray:
    return np.stack([np.linspace(50, 400, 120), np.linspace(50, 400, 120)], axis=1)


class ObstacleParameterTests(unittest.TestCase):  # issue #20
    def test_defaults_match_the_pinned_constants(self) -> None:
        manager = obstacles.DynamicObstacleManager(1, baseline_traj=_path(), seed=1)
        self.assertEqual((manager.sine_amp, manager.sine_freq, manager.chase_speed), (40.0, 0.03, 1.0))

    def test_speed_can_be_swept_without_editing_files(self) -> None:
        slow = obstacles.DynamicObstacleManager(3, seed=2, chase_speed=0.5)
        fast = obstacles.DynamicObstacleManager(3, seed=2, chase_speed=4.0)
        agent = np.array([256.0, 256.0])
        for step in range(20):
            slow.update(step, agent)
            fast.update(step, agent)
        moved = lambda m: float(np.linalg.norm(m.pos - m.start_pos))  # noqa: E731
        self.assertGreater(moved(fast), moved(slow) * 2)

    def test_triggers_hold_the_obstacle_until_the_phase(self) -> None:
        manager = obstacles.DynamicObstacleManager(
            1, baseline_traj=_path(), seed=1, trigger={"block_displacement": 10.0})
        start = manager.pos.copy()
        still = {"block_displacement": 3.0}
        for step in range(5):
            self.assertTrue(np.array_equal(manager.update(step, phase=still), start))
        manager.update(5, phase={"block_displacement": 12.0})
        self.assertEqual(manager.fired_step, 5)
        moved = manager.update(25, phase={"block_displacement": 12.0})
        self.assertFalse(np.array_equal(moved, start))

    def test_every_trigger_form_and_unknown_is_refused(self) -> None:
        reached = obstacles.phase_reached
        self.assertTrue(reached({"step": 3}, 3, None))
        self.assertFalse(reached({"step": 3}, 2, None))
        self.assertTrue(reached({"contact": True}, 0, {"contact": True}))
        self.assertFalse(reached({"contact": True}, 0, {"contact": False}))
        self.assertTrue(reached({"coverage": 0.5}, 0, {"coverage": 0.6}))
        with self.assertRaises(ValueError):
            reached({"mood": 1}, 0, {})

    def test_phase_tracker_reads_info_and_reward(self) -> None:
        tracker = obstacles.PhaseTracker({"block_pose": [100.0, 100.0, 0.0]})
        state = tracker.observe({"block_pose": [103.0, 104.0, 0.0], "n_contacts": 2}, reward=1.0)
        self.assertEqual((state["block_displacement"], state["contact"]), (5.0, True))
        self.assertAlmostEqual(state["coverage"], 0.95)


class ScenarioTests(unittest.TestCase):  # issue #18
    def test_scenario_depends_on_seed_and_reset_only_and_is_hash_stable(self) -> None:
        a = scenario.build_scenario(3, 1, (256, 400), (200, 300))
        b = scenario.build_scenario(3, 1, (256, 400), (200, 300))
        self.assertEqual(scenario.scenario_sha256(a), scenario.scenario_sha256(b))
        self.assertNotEqual(scenario.scenario_sha256(a),
                            scenario.scenario_sha256(scenario.build_scenario(4, 1, (256, 400), (200, 300))))
        self.assertEqual(len(a["path"]), scenario.PATH_STEPS)
        self.assertEqual(a["path"][0], [256.0, 400.0])
        self.assertEqual(a["path"][-1], [256.0, 256.0])

    def test_roundtrip_and_frozen_hash_check(self) -> None:
        built = scenario.build_scenario(1, 2, (10, 10), (100, 100), params={"travel_duration": 30})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "s.json"
            digest = scenario.save_scenario(built, path)
            self.assertEqual(scenario.load_scenario(path, digest), built)
            with self.assertRaises(ValueError):
                scenario.load_scenario(path, "0" * 64)

    def test_manager_runs_from_a_scenario_with_no_policy(self) -> None:
        built = scenario.build_scenario(1, 2, (256, 400), (200, 300))
        manager = obstacles.DynamicObstacleManager(
            2, baseline_traj=scenario.scenario_baseline_traj(built), seed=1)
        self.assertEqual(manager.steps_to_impact, 91)


class LatencyTests(unittest.TestCase):  # issue #19
    def test_observation_delay_returns_older_values(self) -> None:
        delayed = latency.DelayedObservations(2)
        self.assertEqual([delayed.push(i) for i in range(5)], [0, 0, 0, 1, 2])
        self.assertEqual(latency.DelayedObservations(0).push(7), 7)

    def test_splice_drops_the_elapsed_actions_and_keeps_one(self) -> None:
        chunk = [1, 2, 3, 4]
        self.assertEqual(latency.splice_chunk(chunk, 0), chunk)
        self.assertEqual(latency.splice_chunk(chunk, 2), [3, 4])
        self.assertEqual(latency.splice_chunk(chunk, 10), [4])
        with self.assertRaises(ValueError):
            latency.splice_chunk(chunk, -1)

    def test_inference_seconds_to_steps(self) -> None:
        self.assertEqual(latency.inference_delay_steps(0.25), 3)
        self.assertEqual(latency.inference_delay_steps(5.0), 50)


class FaultTests(unittest.TestCase):  # issue #27
    def test_split_and_labels(self) -> None:
        env_kwargs, obs_fault = faults.split_fault({"damping": 0.9, "obs_bias": [1, 0, 0, 0, 0]})
        self.assertEqual((env_kwargs, list(obs_fault)), ({"damping": 0.9}, ["obs_bias"]))
        self.assertEqual(faults.cause_labels({"damping": 0.9}), {"cause_damping": True})
        self.assertEqual(faults.cause_labels({}), {"cause_none": True})
        with self.assertRaises(ValueError):
            faults.split_fault({"gravity": 1})

    @unittest.skipIf(PushTEnv is None, "pusht extra not installed")
    def test_observation_bias_and_noise_are_seeded_and_truth_is_kept(self) -> None:
        def run():
            env = faults.FaultyObservation(PushTEnv(), obs_bias=[5, 0, 0, 0, 0], obs_noise=1.0, seed=7)
            env.seed(2)
            obs, _ = env.reset()
            return obs, env.true_obs
        (seen, truth), (again, _) = run(), run()
        self.assertTrue(np.array_equal(seen, again))
        self.assertGreater(abs(seen[0] - truth[0]), 0.0)
        self.assertLess(abs(seen[0] - truth[0] - 5.0), 6.0)

    def test_calibration_scores(self) -> None:
        self.assertEqual(faults.brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(faults.brier_score([0.5, 0.5], [1, 0]), 0.25)
        self.assertAlmostEqual(faults.expected_calibration_error([0.9] * 10, [1] * 9 + [0]), 0.0)
        self.assertGreater(faults.expected_calibration_error([0.9] * 10, [0] * 10), 0.8)

    @unittest.skipIf(PushTEnv is None, "pusht extra not installed")
    def test_goal_pose_override_moves_the_goal_only_when_asked(self) -> None:
        default = PushTEnv()
        default.reset()
        moved = PushTEnv(goal_pose=(300.0, 200.0, 1.0))
        moved.reset()
        self.assertEqual(list(default.goal_pose), [256.0, 256.0, np.pi / 4])
        self.assertEqual(list(moved.goal_pose), [300.0, 200.0, 1.0])


if __name__ == "__main__":
    unittest.main()
