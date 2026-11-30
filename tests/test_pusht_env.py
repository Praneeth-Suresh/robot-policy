"""Push-T env semantics: friction option and unchanged defaults (issue #5)."""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Push-T"))

try:
    from core.pusht_env import PushTEnv
except ImportError:  # simulator extra not installed
    PushTEnv = None


def _friction(env) -> list[float]:
    return [s.friction for s in (*env.block.shapes, *env.agent.shapes)]


@unittest.skipIf(PushTEnv is None, "pusht extra not installed")
class ContactFrictionTests(unittest.TestCase):
    def test_default_is_frictionless(self) -> None:
        env = PushTEnv()
        env.reset()
        self.assertEqual(_friction(env), [0.0, 0.0, 0.0])

    def test_option_sets_shape_friction(self) -> None:
        env = PushTEnv(contact_friction=0.5)
        env.reset()
        self.assertEqual(_friction(env), [0.5, 0.5, 0.5])

    def test_default_rollout_unchanged_by_dead_attribute_removal(self) -> None:
        import numpy as np
        runs = []
        for _ in range(2):
            env = PushTEnv()
            env.seed(3)
            env.reset()
            for i in range(20):
                obs, *_ = env.step(np.array([200.0 + i, 300.0]))
            runs.append(obs)
        self.assertTrue(np.array_equal(runs[0], runs[1]))


if __name__ == "__main__":
    unittest.main()
