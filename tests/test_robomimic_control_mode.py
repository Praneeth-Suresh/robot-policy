"""Controller mode must reach the arm controller in legacy and composite configs."""
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ControllerModeTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("robomimic"), "robomimic is unavailable")
    def test_mode_is_written_to_controller_consumed_by_simulator(self):
        code = '''
from core import robomimic_env as module
nested = {"type": "BASIC", "body_parts": {"right": {"type": "OSC_POSE", "control_delta": True}}}
legacy = {"type": "OSC_POSE", "control_delta": True}
for config in (nested, legacy):
    module._set_control_delta(config, False)
    arm = config["body_parts"]["right"] if "body_parts" in config else config
    assert arm["control_delta"] is False
    if "body_parts" in config:
        assert arm["input_type"] == "absolute"
    module._set_control_delta(config, True)
    assert arm["control_delta"] is True
    if "body_parts" in config:
        assert arm["input_type"] == "delta"
    module._infer_control_delta_by_replay = lambda **kwargs: False
    metadata = {"env_kwargs": {"controller_configs": config}}
    assert module.resolve_control_delta("/nonexistent/dataset", metadata) is False
    assert arm["control_delta"] is False
    if "body_parts" in config:
        assert arm["input_type"] == "absolute"
'''
        env = dict(os.environ, PYTHONPATH=str(ROOT / "Robomimic"), MUJOCO_GL="osmesa")
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
