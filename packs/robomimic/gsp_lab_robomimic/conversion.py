"""Turn plain Python arrays into demonstration episodes. No h5py and no numpy here.

`demonstrations.py` reads the HDF5 file and calls these functions, and the fixture builder
calls them with synthetic arrays, so the real reader and the fixtures share one conversion.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from gsp_lab_robomimic import spaces
from guided_streaming_policy.lab import schema

__all__ = ["CONDITION_OF_ENV", "SOURCE_COMMAND", "demonstration_episode", "looks_absolute"]

CONDITION_OF_ENV = {"PickPlaceCan": "can", "NutAssemblySquare": "square", "Lift": "lift"}
SOURCE_COMMAND = "gsp lab doctor {path}"
# Robomimic/core/robomimic_env.py:221 treats mean(abs(xyz)) < 0.10 as delta data.
ABSOLUTE_THRESHOLD = 0.10
_TIME_DECIMALS = 6
_XYZ_VALUES = 3


def looks_absolute(actions: Sequence[Sequence[float]]) -> bool:
    """Apply the runners' own test: absolute actions have mean(abs(xyz)) of at least 0.10."""
    values = [abs(float(row[axis])) for row in actions for axis in range(_XYZ_VALUES)]
    return bool(values) and sum(values) / len(values) >= ABSOLUTE_THRESHOLD


def _manifest(
    source_id: str, condition: str, dataset: dict[str, str], split: str | None,
    split_source: str, provenance: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": schema.SCHEMA_VERSION, "kind": schema.KIND_DEMONSTRATION,
        "episode_id": source_id, "source_episode_id": source_id, "dataset": dataset,
        "task": "robomimic", "condition": condition, "split": split,
        "split_source": split_source, "timebase": spaces.timebase(),
        "observation_schema": spaces.observation_schema(),
        "action_schema": spaces.action_schema(), "fields_present": ["obs", "action_executed"],
        "provenance": dict(provenance),
    }


def demonstration_episode(
    *, source_id: str, condition: str, dataset: dict[str, str], split: str | None,
    split_source: str, provenance: dict[str, str], object_state: Sequence[Sequence[float]],
    eef_pos: Sequence[Sequence[float]], eef_quat: Sequence[Sequence[float]],
    gripper_qpos: Sequence[Sequence[float]], actions: Sequence[Sequence[float]],
) -> schema.Episode:
    """Build one demonstration; every array has one row per control step."""
    lengths = {len(object_state), len(eef_pos), len(eef_quat), len(gripper_qpos), len(actions)}
    if len(lengths) != 1:
        raise ValueError(f"{source_id}: observation and action arrays differ in length")
    steps = tuple({
        "step": index, "t": round(index * spaces.CONTROL_DT_SECONDS, _TIME_DECIMALS),
        "obs": spaces.observation_record(condition, object_state[index], eef_pos[index],
                                         eef_quat[index], gripper_qpos[index]),
        "action_executed": spaces.action_record(actions[index]),
    } for index in range(len(actions)))
    manifest = _manifest(source_id, condition, dataset, split, split_source, provenance)
    return schema.Episode(manifest, steps)
