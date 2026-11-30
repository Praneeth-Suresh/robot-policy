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


def _roll(env, steps=15, target=(256.0, 330.0)):
    import numpy as np
    env.seed(5)
    env.reset()
    for _ in range(steps):
        obs, _r, _t, _tr, info = env.step(np.array(target))
    return obs, info


@unittest.skipIf(PushTEnv is None, "pusht extra not installed")
class StateAndInfoTests(unittest.TestCase):  # issue #26
    def test_info_has_block_velocity_and_contacts(self) -> None:
        _, info = _roll(PushTEnv(), steps=12, target=(256.0, 300.0))
        self.assertEqual(info["block_vel"].shape, (2,))
        self.assertIsInstance(info["block_angvel"], float)
        self.assertIsInstance(info["contacts"], list)
        for contact in info["contacts"]:
            self.assertEqual(len(contact["normal"]), 2)
            self.assertEqual(len(contact["pair"]), 2)

    def test_state_roundtrip_is_exact_and_clone_is_independent(self) -> None:
        import numpy as np
        env = PushTEnv(damping=0.9)
        _roll(env)
        state = env.get_state()
        twin = env.clone()
        action = np.array([300.0, 200.0])
        after = [env.step(action)[0] for _ in range(5)]
        twin_after = [twin.step(action)[0] for _ in range(5)]
        self.assertTrue(np.array_equal(after, twin_after))  # the clone continues identically
        env.set_state(state)
        self.assertEqual(env.get_state(), state)
        restored = [env.step(action)[0] for _ in range(5)]
        self.assertTrue(np.allclose(after, restored))


@unittest.skipIf(PushTEnv is None, "pusht extra not installed")
class DynamicPusherTests(unittest.TestCase):  # issue #10
    def test_default_pusher_is_kinematic(self) -> None:
        env = PushTEnv()
        env.reset()
        self.assertEqual(env.agent.body_type, __import__("pymunk").Body.KINEMATIC)

    def test_force_limit_slows_the_pusher_and_speed_cap_holds(self) -> None:
        import numpy as np
        def agent_y(**kwargs):
            env = PushTEnv(**kwargs)
            env.seed(5)
            env.reset()
            env.set_state({**env.get_state(), "agent_pos": (256.0, 400.0), "agent_vel": (0.0, 0.0)})
            for _ in range(3):
                obs, *_ = env.step(np.array([256.0, 330.0]))
            return obs[1]
        free = agent_y(agent_mass=1.0)
        weak = agent_y(agent_mass=1.0, agent_force_limit=50.0)
        self.assertGreater(weak, free + 5.0)  # the capped pusher has travelled less
        env = PushTEnv(agent_max_speed=20.0)
        env.seed(5)
        env.reset()
        for _ in range(5):
            env.step(np.array([50.0, 50.0]))
            self.assertLessEqual(float(np.linalg.norm(env.agent.velocity)), 20.0 + 1e-6)

    def test_block_mass_matters_with_a_limited_pusher(self) -> None:
        import numpy as np
        def pushed(mass):
            env = PushTEnv(agent_force_limit=400.0, block_mass=mass)
            env.seed(5)
            env.reset()
            env.set_state({**env.get_state(), "block_pos": (256.0, 256.0), "block_angle": 0.0,
                           "block_vel": (0.0, 0.0), "agent_pos": (256.0, 330.0),
                           "agent_vel": (0.0, 0.0)})
            for _ in range(15):
                obs, *_ = env.step(np.array([256.0, 200.0]))
            return obs[2:4]
        self.assertGreater(np.linalg.norm(pushed(1.0) - pushed(20.0)), 1.0)


@unittest.skipIf(PushTEnv is None, "pusht extra not installed")
class ObstacleDiscTests(unittest.TestCase):  # issue #16
    def test_no_obstacle_means_no_obstacle_keys(self) -> None:
        _, info = _roll(PushTEnv(), steps=1)
        self.assertNotIn("obstacle_contact", info)

    def test_agent_contact_counts_and_moving_the_disc_clears_it(self) -> None:
        import numpy as np
        env = PushTEnv(obstacle=(256.0, 380.0, 20.0))
        env.seed(5)
        env.reset()
        env.set_state({**env.get_state(), "agent_pos": (256.0, 400.0)})
        _o, _r, _t, _tr, info = env.step(np.array([256.0, 400.0]))
        self.assertGreater(info["obstacle_contact"]["agent"], 0)
        env.set_obstacle_position((50.0, 50.0))
        _o, _r, _t, _tr, info = env.step(np.array([256.0, 400.0]))
        self.assertEqual(info["obstacle_contact"], {"agent": 0, "block": 0})

    def test_block_contact_is_counted(self) -> None:
        import numpy as np
        env = PushTEnv(obstacle=(256.0, 300.0, 30.0))
        env.seed(5)
        env.reset()
        env.set_state({**env.get_state(), "block_pos": (256.0, 300.0), "block_angle": 0.0})
        total = 0
        for _ in range(3):
            *_, info = env.step(np.array([100.0, 100.0]))
            total += info["obstacle_contact"]["block"]
        self.assertGreater(total, 0)


@unittest.skipIf(PushTEnv is None, "pusht extra not installed")
class PhysicsConditionTests(unittest.TestCase):  # issue #9
    def test_named_conditions_are_valid_env_kwargs_and_deterministic(self) -> None:
        from core import physics
        for name in physics.CONDITIONS:
            for split in ("train", "heldout"):
                params = physics.sample_physics(name, split, seed=1)
                self.assertEqual(params, physics.sample_physics(name, split, seed=1))
                PushTEnv(**params).reset()
            PushTEnv(**physics.named_physics(name)).reset()

    def test_train_and_heldout_ranges_are_disjoint(self) -> None:
        from core import physics
        for name, splits in physics.CONDITIONS.items():
            for key, train in splits["train"].items():
                held = splits["heldout"][key]
                if train == held:  # a fixed setting shared by both splits
                    continue
                if isinstance(train, tuple):
                    self.assertTrue(train[1] <= held[0] or held[1] <= train[0], (name, key))
                else:
                    self.assertFalse(set(train) & set(held), (name, key))

    def test_unknown_key_is_refused(self) -> None:
        from core import physics
        with self.assertRaises(ValueError):
            physics.validate_physics({"gravity": 9.8})

    def test_ice_stops_less_quickly_than_the_quasi_static_default(self) -> None:
        import numpy as np
        def drift(env):
            env.seed(5)
            env.reset()
            env.set_state({**env.get_state(), "block_vel": (50.0, 0.0)})
            before = np.array(env.block.position)
            for _ in range(10):
                env.step(np.array(env.agent.position))
            return float(np.linalg.norm(np.array(env.block.position) - before))
        self.assertLess(drift(PushTEnv()), drift(PushTEnv(damping=0.9)))
