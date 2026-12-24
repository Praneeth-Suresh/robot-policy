"""The recording proxy and the outcome rules, on fake wrappers: no simulator is needed."""

import unittest
from typing import Any

from gsp_lab_robomimic import outcome, recording, spaces

OBJECT_WIDTH = 14
PROPRIOCEPTION = [0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.02, -0.02]


class FakeBitGenerator:
    def __init__(self, seed: int) -> None:
        self.state: Any = ("seed", seed)


class FakeGenerator:
    def __init__(self) -> None:
        self.bit_generator = FakeBitGenerator(-1)


class FakeSimulatorEnv:
    def __init__(self, state: list[float]) -> None:
        self.env = type("Robosuite", (), {"rng": FakeGenerator()})()
        self._state = state

    def get_state(self) -> dict[str, Any]:
        return {"states": list(self._state)}


class FakeWrapper:
    """Stands in for RobomimicLowdimWrapper: a flat observation that counts the steps."""

    def __init__(self, state: list[float] | None = None) -> None:
        self.env = FakeSimulatorEnv(state or [1.0, 2.0, 3.0])
        self.calls: list[str] = []
        self.count = 0

    def _observation(self) -> list[float]:
        return [float(self.count)] * OBJECT_WIDTH + PROPRIOCEPTION

    def seed(self, seed: int) -> str:
        self.calls.append(f"seed {seed}")
        return "seeded"

    def reset(self) -> list[float]:
        self.calls.append("reset")
        self.count = 0
        return self._observation()

    def step(self, action: Any) -> tuple[list[float], float, bool, dict[str, Any]]:
        self.calls.append(f"step {len(action)}")
        self.count += 1
        reward = 1.0 if self.count >= 3 else 0.0
        return self._observation(), reward, False, {"is_success": {"task": reward > 0}}

    def render(self) -> str:
        return "image"


ACTION = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0]


class RecordingWrapperTests(unittest.TestCase):
    def test_steps_hold_the_observation_before_each_action(self) -> None:
        recorder = recording.RecordingWrapper(FakeWrapper(), "can")
        recorder.reset()
        for _ in range(4):
            recorder.step(ACTION)
        steps = recorder.segments[0].steps
        self.assertEqual([step["step"] for step in steps], [0, 1, 2, 3])
        # The observation before action i is the state after i steps.
        self.assertEqual([step["obs"]["object_pos"][0] for step in steps], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(steps[0]["obs"]["eef_pos"], PROPRIOCEPTION[0:3])
        self.assertEqual(steps[0]["obs"]["gripper_qpos_right"], -0.02)
        self.assertEqual(steps[0]["action_executed"]["target_rot"], [0.4, 0.5, 0.6])
        self.assertEqual([step["reward"] for step in steps], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual([step["info"]["is_success"] for step in steps],
                         [False, False, True, True])
        self.assertAlmostEqual(steps[3]["t"], 3 * spaces.CONTROL_DT_SECONDS)

    def test_the_proxy_delegates_everything_else_and_the_runner_still_sees_a_wrapper(self) -> None:
        fake = FakeWrapper()
        recorder = recording.RecordingWrapper(fake, "can")
        self.assertEqual(recorder.render(), "image")
        self.assertIs(recorder.env, fake.env)
        self.assertEqual(recorder.seed(3), "seeded")
        self.assertIn("seed 3", fake.calls)

    def test_each_reset_starts_a_segment_and_the_fingerprint_follows_the_start_state(self) -> None:
        recorder = recording.RecordingWrapper(FakeWrapper([1.0, 2.0]), "can")
        recorder.reset()
        recorder.step(ACTION)
        recorder.reset()
        first, second = recorder.segments
        self.assertEqual((len(first.steps), len(second.steps)), (1, 0))
        self.assertEqual(first.fingerprint, second.fingerprint)
        other = recording.RecordingWrapper(FakeWrapper([1.0, 2.5]), "can")
        other.reset()
        self.assertNotEqual(other.segments[0].fingerprint, first.fingerprint)

    def test_the_simulators_generator_follows_the_seed_at_every_reset(self) -> None:
        fake = FakeWrapper()
        recorder = recording.RecordingWrapper(fake, "can")
        recorder.reset()
        self.assertEqual(fake.env.env.rng.bit_generator.state, ("seed", -1))
        recorder.seed(5)
        recorder.reset()
        self.assertEqual(fake.env.env.rng.bit_generator.state, ("seed", 5))

    def test_a_step_before_a_reset_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "before a successful reset"):
            recording.RecordingWrapper(FakeWrapper(), "can").step(ACTION)


def record_of(rewards: list[float], terminated: bool = False) -> recording.Segment:
    recorder = recording.RecordingWrapper(FakeWrapper(), "can")
    recorder.reset()
    segment = recorder.segments[0]
    for index, reward in enumerate(rewards):
        segment.steps.append({"step": index, "t": 0.0, "reward": reward,
                              "info": {"is_success": reward >= 1.0}})
    segment.terminated = terminated
    return segment


class OutcomeTests(unittest.TestCase):
    def test_a_success_that_runs_to_the_cap_is_not_a_truncated_failure(self) -> None:
        rewards = [0.0] * 10 + [1.0] * (outcome.MAX_STEPS - 10)
        record = outcome.trial_record(record_of(rewards), 1.0, {}, None)
        self.assertTrue(record.native_success)
        self.assertEqual((record.terminated, record.truncated, record.reason),
                         (False, False, "task_success"))
        self.assertEqual(record.native["first_success_step"], 10)

    def test_the_cap_without_success_is_truncated(self) -> None:
        record = outcome.trial_record(record_of([0.0] * outcome.MAX_STEPS), 0.0, {}, None)
        self.assertEqual((record.native_success, record.truncated, record.reason),
                         (False, True, "max_steps"))

    def test_a_simulation_error_terminates_without_truncation(self) -> None:
        record = outcome.trial_record(record_of([0.0] * 5, terminated=True), 0.0, {}, None)
        self.assertEqual((record.terminated, record.truncated, record.reason),
                         (True, False, "simulation_error"))

    def test_a_disagreement_with_the_runner_is_an_error_not_a_quiet_correction(self) -> None:
        with self.assertRaisesRegex(ValueError, "disagree"):
            outcome.trial_record(record_of([0.0, 0.0]), 1.0, {}, None)

    def test_the_obstacle_adds_geometry_to_the_declared_fields(self) -> None:
        geometry = outcome.obstacle_geometry([0.1, 0.2, 0.9])
        record = outcome.trial_record(record_of([0.0]), 0.0, {"guided_collision": True}, geometry)
        self.assertIn("geometry", record.fields_present)
        self.assertEqual(record.native["guided_collision"], True)
        plain = outcome.trial_record(record_of([0.0]), None, {}, None)
        self.assertNotIn("geometry", plain.fields_present)
        obstacle = geometry["obstacles"][0]
        self.assertEqual((obstacle["units"], len(obstacle["position"])), ("m", 3))


if __name__ == "__main__":
    unittest.main()

class RecordingVideoTests(unittest.TestCase):
    def test_capture_can_be_enabled_only_for_guided_rollout(self) -> None:
        wrapper = FakeWrapper()
        frames = []
        recorder = recording.RecordingWrapper(wrapper, "can")
        recorder.reset()
        recorder.step(ACTION)
        recorder.capture = frames.append
        recorder.reset()
        recorder.step(ACTION)
        self.assertEqual(frames, ["image", "image"])
