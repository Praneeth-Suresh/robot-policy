"""LIBERO observation/action contracts and upstream camera/state transforms."""

import math
from typing import Any


def policy_observation(raw: Any) -> Any:
    """Use the upstream openpi/LeRobot 180 degree camera rotation and 8D state."""
    import numpy as np

    quat = np.asarray(raw["robot0_eef_quat"], dtype=float).copy()
    w = float(np.clip(quat[3], -1, 1))
    denominator = math.sqrt(max(0.0, 1 - w * w))
    rotation = np.zeros(3) if denominator < 1e-08 else quat[:3] * (2 * math.acos(w) / denominator)
    return {
        "observation/state": np.concatenate(
            (raw["robot0_eef_pos"], rotation, raw["robot0_gripper_qpos"])
        ).astype(np.float32),
        "observation/image": np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]),
        "observation/wrist_image": np.ascontiguousarray(
            raw["robot0_eye_in_hand_image"][::-1, ::-1]
        ),
    }


def observation_schema() -> Any:
    return {
        "fields": {
            "state": {
                "shape": [8],
                "dtype": "float32",
                "units": "eef m, axis-angle rad, gripper m",
                "frame": "robosuite_world",
            }
        }
    }


def action_schema() -> Any:
    return {
        "convention": "delta",
        "fields": {
            "command": {
                "shape": [7],
                "dtype": "float32",
                "units": "normalized OSC delta pose and gripper command",
                "frame": "robosuite_world",
            }
        },
    }


def timebase() -> Any:
    return {"unit": "s", "mode": "fixed_dt", "dt": 0.05}
