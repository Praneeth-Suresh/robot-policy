"""Turn a recorded segment and the runner's own results into the lab's trial outcome.

Pure Python. The rules are written down in docs/lab/robomimic.md:

- Native success is the runners' own rule: the maximum step reward reaches 1.0
  (`Robomimic/inference/inference_ccg.py:424`, `inference_steg.py:522`).
- The environment never ends an episode on success (`is_done()` is always false), so a
  successful rollout still runs to the 400-step cap. `terminated` is true only after a
  simulation error, and `truncated` is true only when the cap ended a rollout that had not
  reached success, so a success is never filed as a truncated failure.
"""

from __future__ import annotations

from typing import Any

from gsp_lab_robomimic.recording import Segment
from guided_streaming_policy.lab.tasks.base import TrialRecord

__all__ = ["FIELDS_WITH_OBSTACLE", "FIELDS_WITHOUT_OBSTACLE", "MAX_STEPS", "SUCCESS_REWARD",
           "obstacle_geometry", "trial_record"]

MAX_STEPS = 400  # max_steps in inference_si.py:187, inference_ccg.py:167, inference_steg.py:192
SUCCESS_REWARD = 1.0
_BASE_FIELDS = ("obs", "action_executed", "reward", "info", "reset_state_fingerprint")
FIELDS_WITHOUT_OBSTACLE = _BASE_FIELDS
FIELDS_WITH_OBSTACLE = (*_BASE_FIELDS, "geometry")
COLLISION_DISTANCE_M = 0.02  # inference_ccg.py:154 via my_utils.py:105; inference_steg.py:161


def obstacle_geometry(position: list[float]) -> dict[str, Any]:
    """Describe the virtual obstacle point the CCG and STEG runners place for one seed."""
    return {"obstacles": [{
        "id": "obstacle_0", "kind": "virtual_point", "position": position, "radius": 0.0,
        "units": "m", "frame": "robosuite_world",
        "source": "inference_ccg.py:366-401 / inference_steg.py:468-497: a point taken from the "
                  "unguided rollout of the same seed plus a uniform x-y offset of at most "
                  f"0.02 m; the runners call it a collision when the end effector comes "
                  f"within {COLLISION_DISTANCE_M} m of this point",
    }]}


def trial_record(
    segment: Segment, runner_rewards_max: float | None, extra: dict[str, Any],
    geometry: dict[str, Any] | None,
) -> TrialRecord:
    """Build the record for one finished segment.

    `runner_rewards_max` is the maximum reward the runner itself reported; the recorded steps
    must agree with it, and a disagreement is a crash rather than a quiet correction.
    """
    rewards = [step["reward"] for step in segment.steps]
    maximum = max(rewards) if rewards else 0.0
    if runner_rewards_max is not None and abs(runner_rewards_max - maximum) > 1e-9:
        raise ValueError(f"recorded rewards (max {maximum}) disagree with the runner "
                         f"(max {runner_rewards_max})")
    success = maximum >= SUCCESS_REWARD
    first = next((index for index, value in enumerate(rewards) if value >= SUCCESS_REWARD), None)
    capped = len(segment.steps) >= MAX_STEPS
    truncated = capped and not segment.terminated and not success
    reason = ("simulation_error" if segment.terminated else "task_success" if success
              else "max_steps" if capped else "ended_without_termination")
    native: dict[str, Any] = {
        "max_reward": maximum, "first_success_step": first,
        "simulator_success_steps": sum(step["info"]["is_success"] for step in segment.steps),
        **extra,
    }
    if any("physical_contacts" in step["info"] for step in segment.steps):
        native["physical_contact_steps"] = sum(
            bool(step["info"].get("physical_contacts")) for step in segment.steps)
    return TrialRecord(
        tuple(segment.steps), segment.fingerprint, success, segment.terminated, truncated, reason,
        native, geometry, FIELDS_WITH_OBSTACLE if geometry else FIELDS_WITHOUT_OBSTACLE)
