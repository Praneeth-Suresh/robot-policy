"""The hard task is the default while original task choices remain available."""

import unittest


class HardDefaultTests(unittest.TestCase):
    def test_legacy_default_and_original_choices(self) -> None:
        from guided_streaming_policy import robomimic_legacy

        self.assertEqual(robomimic_legacy.DEFAULT_TASK, "can_hard")
        self.assertTrue({"can_hard", "square_hard", "can", "square", "lift"}
                        .issubset(robomimic_legacy.TASK_CHOICES))

    def test_legacy_hard_inference_sets_base_task_and_scene(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from guided_streaming_policy import robomimic_legacy

        with patch.object(robomimic_legacy.subprocess, "run",
                          return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(robomimic_legacy.run_task("mimic-infer-si", task="square_hard"), 0)
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["TASK"], "square")
        self.assertEqual(env["GSP_ROBOMIMIC_CONDITION"], "square_hard")

    def test_legacy_dry_run_shows_environment_passed_to_child(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from guided_streaming_policy import robomimic_legacy

        output = StringIO()
        with redirect_stdout(output):
            robomimic_legacy.run_task("mimic-infer-si", task="square_hard", dry_run=True)
        self.assertIn("TASK=square\n", output.getvalue())
        self.assertIn("GSP_ROBOMIMIC_CONDITION=square_hard\n", output.getvalue())
