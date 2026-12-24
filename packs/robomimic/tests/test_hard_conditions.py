"""Hard scenarios preserve the original task and policy interfaces."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from gsp_lab_robomimic import availability, spaces
from gsp_lab_robomimic.policies import CONDITION_NAMES, dataset_path, si_checkpoint


def load_scenarios():
    path = Path(__file__).resolve().parents[3] / "Robomimic/core/scenarios.py"
    spec = importlib.util.spec_from_file_location("gsp_test_scenarios", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HardConditionTests(unittest.TestCase):
    def test_new_conditions_reuse_original_policy_assets(self) -> None:
        for base in ("can", "square"):
            hard = f"{base}_hard"
            with self.subTest(condition=hard):
                self.assertIn(hard, CONDITION_NAMES)
                self.assertEqual(dataset_path(hard), dataset_path(base))
                self.assertEqual(si_checkpoint(hard), si_checkpoint(base))
                self.assertEqual(availability.required_files("robomimic/si", hard),
                                 availability.required_files("robomimic/si", base))

    def test_hard_conditions_keep_original_observation_interpretation(self) -> None:
        args = (list(range(14)), [1, 2, 3], [0, 0, 0, 1], [0, 0])
        for base in ("can", "square"):
            self.assertEqual(spaces.observation_record(f"{base}_hard", *args),
                             spaces.observation_record(base, *args))


class SceneTests(unittest.TestCase):
    def test_physical_scene_is_reproducible_and_seed_dependent(self) -> None:
        scenes = load_scenarios()

        first = scenes.obstacles("can_hard", 7)
        self.assertEqual(first, scenes.obstacles("can_hard", 7))
        self.assertNotEqual(first, scenes.obstacles("can_hard", 8))
        self.assertEqual(scenes.obstacles("can", 7), ())
        self.assertEqual(len(first), 2)
        self.assertTrue(all(item["radius"] > 0 for item in first))

    def test_worker_receives_hard_condition_and_original_task(self) -> None:
        from gsp_lab_robomimic.trial import _environment

        from guided_streaming_policy.lab.tasks.base import TrialRequest

        env = _environment(TrialRequest("robomimic/si", {}, "can_hard", 7))
        self.assertEqual(env["TASK"], "can")
        self.assertEqual(env["GSP_ROBOMIMIC_CONDITION"], "can_hard")
        self.assertEqual(env["GSP_ROBOMIMIC_SEED"], "7")

    def test_contact_reports_which_object_touched_physical_clutter(self) -> None:
        from types import SimpleNamespace

        from gsp_lab_robomimic.recording import physical_contacts

        names = {1: "gsp_clutter_0", 2: "robot0_right_hand_collision", 3: "can_geom"}
        model = SimpleNamespace(geom_id2name=names.get)
        data = SimpleNamespace(ncon=2, contact=[SimpleNamespace(geom1=1, geom2=2),
                                                  SimpleNamespace(geom1=3, geom2=1)])
        self.assertEqual(physical_contacts(SimpleNamespace(model=model, data=data)),
                         [{"obstacle": "gsp_clutter_0", "other": "robot0_right_hand_collision"},
                          {"obstacle": "gsp_clutter_0", "other": "can_geom"}])

    def test_hard_trial_geometry_is_physical_and_includes_dimensions(self) -> None:
        from gsp_lab_robomimic.worker import scene_geometry

        with patch.dict(sys.modules, {"core.scenarios": load_scenarios()}):
            geometry = scene_geometry("can_hard", 3, None)
        self.assertEqual(len(geometry["obstacles"]), 2)
        self.assertEqual(geometry["obstacles"][0]["kind"], "physical_cylinder")
        self.assertIn("height=0.12", geometry["obstacles"][0]["source"])
        self.assertIsNone(scene_geometry("can", 3, None))


    def test_reset_fingerprint_includes_physical_scene_geometry(self) -> None:
        from gsp_lab_robomimic.recording import reset_fingerprint

        a = reset_fingerprint([1.0], [2.0], [0.1, 0.2, 0.3])
        b = reset_fingerprint([1.0], [2.0], [0.2, 0.2, 0.3])
        self.assertNotEqual(a, b)
