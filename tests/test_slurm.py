"""Submission must preserve arguments and never submit during a dry run."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from guided_streaming_policy import slurm


class SlurmTests(unittest.TestCase):
    def profile(self, directory, **updates):
        data = {
            "workdir": "/shared/policy checkout",
            "python": "/shared/venv/bin/python",
            "host": "research-cluster",
            "partition": "gpu",
            "gres": "gpu:1",
        }
        data.update(updates)
        path = Path(directory) / "profile.json"
        path.write_text(json.dumps(data))
        return path

    def test_preview_never_connects_and_preserves_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = slurm.prepare(self.profile(directory), ["lab", "run", "--out", "a; touch BAD"])
        self.assertEqual(plan.command[:4], ["ssh", "-o", "BatchMode=yes", "-o"])
        self.assertIn("'a; touch BAD'", plan.script)
        self.assertIn("torch.cuda.is_available()", plan.script)
        with patch("subprocess.run", side_effect=AssertionError("must not connect")):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(slurm.execute(plan, dry_run=True), 0)

    def test_batch_script_is_valid_shell(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = slurm.prepare(self.profile(directory), ["lab", "run", "--out", "a'b"])
        result = subprocess.run(["bash", "-n"], input=plan.script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_bad_profile_fails_before_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            for updates in (
                {"host": "-oProxyCommand=bad"},
                {"workdir": "relative"},
                {"partition": "gpu\n--exclusive"},
                {"typo": True},
                {"cpus_per_task": 0},
                {"require_gpu": "false"},
            ):
                with self.subTest(updates=updates), self.assertRaises(ValueError):
                    slurm.prepare(self.profile(directory, **updates), ["lab", "run"])

    def test_local_submission_collects_job_id_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = slurm.prepare(self.profile(directory, host=None), ["run", "infer-naive"])
        self.assertEqual(plan.command[0], "sbatch")
        with patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, "123;gpu\n", "")
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(slurm.execute(plan), 0)
            self.assertIn("123", output.getvalue())
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1, "", "denied")):
            with self.assertRaisesRegex(ValueError, "denied"):
                slurm.execute(plan)

    def test_cli_dispatches_before_loading_local_assets(self):
        from guided_streaming_policy.cli import main

        with tempfile.TemporaryDirectory() as directory:
            path = self.profile(directory)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(
                    [
                        "lab",
                        "run",
                        "--comparison",
                        "remote-only.json",
                        "--variant",
                        "candidate",
                        "--no-video",
                        "--video-panels",
                        "4",
                        "--slurm-profile",
                        str(path),
                        "--slurm-dry-run",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("remote-only.json", output.getvalue())
            self.assertIn("--no-video --video-panels 4", output.getvalue())

    def test_cli_rejects_dry_run_without_profile(self):
        from guided_streaming_policy.cli import main

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    ["lab", "run", "--comparison", "x", "--variant", "candidate", "--slurm-dry-run"]
                ),
                2,
            )
