"""Policy-independent obstacle scenarios (issue #18).

The dynamic scripts used to place sine and intercept obstacles on a clean rollout of
the policy under test, so the scenario changed with the policy. A scenario here is
built from the seed and the reset state only, and can be saved and hashed, so every
policy faces byte-identical obstacles.
"""

import hashlib
import json

import numpy as np

__all__ = ["build_scenario", "scenario_sha256", "save_scenario", "load_scenario",
           "scenario_baseline_traj"]

GOAL_XY = (256.0, 256.0)
PATH_STEPS = 200
SCHEMA = "pusht-scenario/1"


def build_scenario(seed, mode, agent_xy, block_xy, params=None, trigger=None):
    """Deterministic scenario for ``seed``.

    The reference path is the straight route agent -> block -> goal, 200 steps long, in
    env units. Modes 1 and 2 anchor to it exactly as they anchored to a policy rollout.
    ``params`` are DynamicObstacleManager keyword arguments (speed, frequency, ...).
    """
    waypoints = np.array([agent_xy, block_xy, GOAL_XY], dtype=float)
    legs = np.linspace(0.0, 1.0, PATH_STEPS)
    along = np.interp(legs, [0.0, 0.5, 1.0], [0, 1, 2])
    path = np.stack([np.interp(along, [0, 1, 2], waypoints[:, axis]) for axis in (0, 1)], axis=1)
    return {"schema": SCHEMA, "seed": int(seed), "mode": int(mode),
            "path": np.round(path, 3).tolist(), "params": dict(params or {}),
            "trigger": trigger}


def scenario_sha256(scenario):
    text = json.dumps(scenario, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_scenario(scenario, path):
    """Write the scenario as JSON and return its sha256, to be frozen in a config."""
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(scenario, stream, sort_keys=True, indent=1)
    return scenario_sha256(scenario)


def load_scenario(path, expected_sha256=None):
    with open(path, encoding="utf-8") as stream:
        scenario = json.load(stream)
    if scenario.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} scenario")
    if expected_sha256 is not None and scenario_sha256(scenario) != expected_sha256:
        raise ValueError(f"{path}: sha256 does not match the frozen value")
    return scenario


def scenario_baseline_traj(scenario):
    """The reference path as the array DynamicObstacleManager expects as baseline_traj."""
    return np.asarray(scenario["path"], dtype=float)
