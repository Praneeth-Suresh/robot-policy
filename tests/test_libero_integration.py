"""LIBERO integration behavior without loading model weights or a renderer."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packs/libero"))

import numpy as np
from gsp_lab_libero import runner, spaces

from guided_streaming_policy.lab.tasks.base import TrialRequest


def observation():
    return {
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.array([0.01, 0.02]),
        "agentview_image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
    }


class Environment:
    def __init__(self):
        self.actions = []

    def get_sim_state(self):
        return np.array([1.0, 2.0, 3.0])

    def step(self, action):
        self.actions.append(action)
        return observation(), 1.0, len(self.actions) == 2, {}


class LiberoIntegrationTests(unittest.TestCase):
    def test_task_pack_offline_conformance(self):
        from gsp_lab_libero.adapter import LiberoTask

        from guided_streaming_policy.lab.testing import run_conformance

        failures = [
            r for r in run_conformance(LiberoTask(), run_trials=False) if r.status == "fail"
        ]
        self.assertEqual(failures, [])

    def test_checkpoint_content_changes_are_rejected(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from gsp_lab_libero.assets import prepare_checkpoint
        from gsp_lab_libero.models import verified_checkpoint

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"GSP_VLA_ASSETS": directory}),
        ):
            checkpoint = Path(directory) / "weights"
            checkpoint.mkdir()
            weight = checkpoint / "weights.bin"
            weight.write_bytes(b"known checkpoint")
            prepare_checkpoint("libero/pi0", checkpoint)
            self.assertEqual(verified_checkpoint("libero/pi0"), checkpoint)
            weight.write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                verified_checkpoint("libero/pi0")

    def test_state_and_image_preprocessing_match_libero_contract(self):
        raw = observation()
        obs = spaces.policy_observation(raw)
        np.testing.assert_allclose(obs["observation/state"], [0.1, 0.2, 0.3, 0, 0, 0, 0.01, 0.02])
        np.testing.assert_array_equal(obs["observation/image"][0, 0], [9, 10, 11])
        np.testing.assert_array_equal(raw["agentview_image"][0, 0], [0, 1, 2])

    def test_rollout_records_real_outcomes_and_reset_state(self):
        env = Environment()
        req = TrialRequest("libero/pi0", {"max_steps": 3}, "libero_spatial_0", 7)
        record = runner.rollout(env, lambda _obs: np.zeros(7), observation(), req, "pick up cup")
        self.assertTrue(record.native_success)
        self.assertEqual(len(record.steps), 2)
        self.assertIsNotNone(record.reset_state_fingerprint)
        self.assertEqual(record.steps[0]["action_executed"]["command"], [0.0] * 7)

    def test_bad_action_preserves_partial_trial_as_crash(self):
        from guided_streaming_policy.lab.tasks.base import TrialCrashed

        env = Environment()
        req = TrialRequest("libero/pi0", {"max_steps": 3}, "libero_spatial_0", 7)
        with self.assertRaises(TrialCrashed) as caught:
            runner.rollout(env, lambda _obs: np.ones(8), observation(), req, "pick")
        self.assertIsNotNone(caught.exception.record.reset_state_fingerprint)
        self.assertEqual(len(env.actions), 0)

    def test_condition_parser_rejects_unknown_suites_and_task_ids(self):
        self.assertEqual(runner.parse_condition("libero_spatial_0"), ("libero_spatial", 0))
        for value in ("libero_spatial_10", "bad_0", "libero_spatial_-1"):
            with self.assertRaises(ValueError):
                runner.parse_condition(value)

    def test_video_captures_rotated_initial_and_post_step_images(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        frames = []
        class Video:
            def __init__(self, path, fps):
                self.path, self.fps = path, fps
            def append(self, frame):
                frames.append(frame.copy())
            def close(self, success, _label):
                self.success = success
                return self.path
        with TemporaryDirectory() as directory, patch(
            "guided_streaming_policy.lab.video.FrameRecorder", Video
        ):
            req = TrialRequest("libero/pi0", {"max_steps": 3}, "libero_spatial_0", 7,
                               video_path=str(Path(directory) / "rollout.mp4"))
            record = runner.rollout(
                Environment(), lambda _obs: np.zeros(7), observation(), req, "pick")
        self.assertEqual(len(frames), 3)
        np.testing.assert_array_equal(frames[0][0, 0], [9, 10, 11])
        self.assertEqual(record.media[0]["kind"], "video")
