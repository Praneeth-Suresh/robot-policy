"""Opt-in Robosuite scene tests; run with GSP_RUN_ROBOMIMIC_SIMULATOR_TESTS=1."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(os.environ.get("GSP_RUN_ROBOMIMIC_SIMULATOR_TESTS") == "1",
                     "requires Robosuite and MuJoCo")
class SimulatorSceneTests(unittest.TestCase):
    def test_both_hard_scenes_compile_with_physical_collision_geometries(self):
        program = '''
import sys
import robosuite
from core.scenarios import install_scene
condition = sys.argv[1]
install_scene(condition, 0)
env = robosuite.make("PickPlaceCan" if condition == "can_hard" else "NutAssemblySquare",
                      robots="Panda", has_renderer=False, has_offscreen_renderer=False,
                      use_camera_obs=False)
try:
    env.reset()
    for name in ("gsp_clutter_0", "gsp_clutter_1"):
        geom = env.sim.model.geom_name2id(name)
        assert env.sim.model.geom_contype[geom] != 0
        assert env.sim.model.geom_conaffinity[geom] != 0
finally:
    env.close()
'''
        env = {**os.environ, "PYTHONPATH": str(ROOT / "Robomimic"), "MUJOCO_GL": "osmesa"}
        for condition in ("can_hard", "square_hard"):
            with self.subTest(condition=condition):
                subprocess.run([sys.executable, "-c", program, condition], env=env,
                               check=True, capture_output=True, text=True)
