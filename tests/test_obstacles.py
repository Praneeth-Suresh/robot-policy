"""DynamicObstacleManager lives in core.obstacles with no import side effects (#17, #23)."""

import subprocess
import sys
import unittest
from pathlib import Path

_PUSHT = Path(__file__).resolve().parents[1] / "Push-T"
sys.path.insert(0, str(_PUSHT))

from core import obstacles  # noqa: E402

_STATS = {"min": __import__("numpy").array([0.0, 0.0]), "max": __import__("numpy").array([512.0, 512.0])}


class ObstacleTests(unittest.TestCase):
    def test_no_heavy_imports(self) -> None:
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import core.obstacles; "
                "bad = [m for m in ('torch', 'pymunk', 'zarr') if m in sys.modules]; "
                "sys.exit(1 if bad else 0)")
        self.assertEqual(subprocess.run([sys.executable, "-I", "-c", code, str(_PUSHT)]).returncode, 0)

    def test_constants_in_env_units(self) -> None:
        self.assertAlmostEqual(obstacles.PHYSICAL_RADIUS, 15.36)
        self.assertAlmostEqual(obstacles.COLLISION_THRESHOLD, 30.72)

    def test_scripts_import_instead_of_copy(self) -> None:
        for path in (_PUSHT / "inference" / "dynamic").glob("inference_*_dynamic.py"):
            text = path.read_text()
            self.assertNotIn("class DynamicObstacleManager", text, path.name)
            self.assertIn("from core.obstacles import", text, path.name)

    def test_static_and_sine_modes(self) -> None:
        static = obstacles.DynamicObstacleManager(0, start_pos_norm=[0.0, 0.0], action_stats=_STATS, seed=1)
        first = static.update(0).copy()
        self.assertTrue((static.update(10) == first).all())
        import numpy as np
        traj = np.stack([np.linspace(50, 400, 120), np.linspace(50, 400, 120)], axis=1)
        sine = obstacles.DynamicObstacleManager(1, baseline_traj=traj, seed=1)
        self.assertGreater(float(np.linalg.norm(sine.update(30) - sine.update(0))), 1.0)

    def test_start_pos_needs_stats(self) -> None:
        with self.assertRaises(ValueError):
            obstacles.DynamicObstacleManager(0, start_pos_norm=[0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
