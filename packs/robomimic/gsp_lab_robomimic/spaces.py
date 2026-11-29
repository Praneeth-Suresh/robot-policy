"""Observation, action and time declarations, and the split of the flat Robomimic observation.

The runners observe `[object, robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos]` where
`object` has 14 values for Can and Square and 10 for Lift. The lab's schema is one fixed
declaration per pack, so the trace records the fields every condition has, with the same
shape, and leaves out `object_to_eef_quat` (Can and Square only). No field is 2-D.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = [
    "CONTROL_DT_SECONDS", "action_schema", "action_record", "observation_record",
    "observation_schema", "timebase",
]

CONTROL_DT_SECONDS = 0.05  # control_freq 20 in every dataset's env_args
_WORLD = "robosuite_world"
_OBJECT_POS_AT = {"can": 7, "square": 7, "lift": 0}
_OBJECT_QUAT_AT = {"can": 10, "square": 10, "lift": 3}
_OBJECT_TO_EEF_AT = {"can": 0, "square": 0, "lift": 7}
_POSITION_VALUES = 3
_QUATERNION_VALUES = 4
_GRIPPER_VALUES = 2


def _field(shape: list[int], units: str, frame: str) -> dict[str, Any]:
    return {"shape": shape, "dtype": "float64", "units": units, "frame": frame}


def observation_schema() -> dict[str, Any]:
    """Return the recorded observation fields; none has shape [2]."""
    position = ("m", _WORLD)
    return {"fields": {
        "object_pos": _field([3], *position),
        "object_quat": _field([4], "unit quaternion (x, y, z, w)", _WORLD),
        "object_to_eef_pos": _field([3], "m", "robosuite_object_relative_to_eef"),
        "eef_pos": _field([3], *position),
        "eef_quat": _field([4], "unit quaternion (x, y, z, w)", _WORLD),
        "gripper_qpos_left": _field([], "m", "gripper_finger_joint"),
        "gripper_qpos_right": _field([], "m", "gripper_finger_joint"),
    }}


def action_schema() -> dict[str, Any]:
    """Return the absolute end-effector command the runners send to the environment."""
    return {"convention": "absolute", "fields": {
        "target_pos": _field([3], "m", _WORLD),
        "target_rot": _field([3], "rad (axis-angle vector)", _WORLD),
        "gripper": _field([], "command in [-1, 1]", "gripper_command"),
    }}


def timebase() -> dict[str, Any]:
    """Return the 20 Hz control period."""
    return {"unit": "s", "mode": "fixed_dt", "dt": CONTROL_DT_SECONDS}


def _floats(values: Sequence[float]) -> list[float]:
    return [float(value) for value in values]


def observation_record(
    condition: str, object_state: Sequence[float], eef_pos: Sequence[float],
    eef_quat: Sequence[float], gripper_qpos: Sequence[float],
) -> dict[str, Any]:
    """Build one step's `obs` from the Robomimic `object` vector and the proprioception."""
    if condition not in _OBJECT_POS_AT:
        raise ValueError(f"Unknown condition {condition!r}")
    pos_at, quat_at = _OBJECT_POS_AT[condition], _OBJECT_QUAT_AT[condition]
    rel_at = _OBJECT_TO_EEF_AT[condition]
    if len(gripper_qpos) != _GRIPPER_VALUES:
        raise ValueError(f"Expected {_GRIPPER_VALUES} gripper values, got {len(gripper_qpos)}")
    return {
        "object_pos": _floats(object_state[pos_at:pos_at + _POSITION_VALUES]),
        "object_quat": _floats(object_state[quat_at:quat_at + _QUATERNION_VALUES]),
        "object_to_eef_pos": _floats(object_state[rel_at:rel_at + _POSITION_VALUES]),
        "eef_pos": _floats(eef_pos), "eef_quat": _floats(eef_quat),
        "gripper_qpos_left": float(gripper_qpos[0]), "gripper_qpos_right": float(gripper_qpos[1]),
    }


def action_record(action: Sequence[float]) -> dict[str, Any]:
    """Split a 7-value absolute action into position, axis-angle rotation and gripper."""
    if len(action) != _POSITION_VALUES * 2 + 1:
        raise ValueError(f"Expected 7 action values, got {len(action)}")
    return {"target_pos": _floats(action[0:3]), "target_rot": _floats(action[3:6]),
            "gripper": float(action[6])}
