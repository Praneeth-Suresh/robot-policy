"""Read Robomimic absolute-action PH files lazily, without modifying them.

This is the only module that imports h5py. The file is opened read-only when iteration
starts, one demonstration is converted at a time, and the file is closed when the iterator
is exhausted, fails or is closed. Split provenance comes from the file's own `mask/train`
and `mask/valid` datasets, which are checked against the demonstration keys; with no
masks, the split is unknown and Doctor reports `split.not_checked`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from gsp_lab_robomimic import conversion
from guided_streaming_policy.lab import schema

__all__ = ["read_demonstrations", "split_assignment"]

_SPLIT_MASKS = ("train", "valid")
_ABSOLUTE_PROBE_ROWS = 2000
_ACTION_VALUES = 7
_OBJECT_VALUES = {"can": 14, "square": 14, "lift": 10}
_OBS_KEYS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def _demo_order(key: str) -> tuple[int, str]:
    suffix = key.rpartition("_")[2]
    return (int(suffix) if suffix.isdigit() else -1, key)


def split_assignment(source: Any, demos: list[str]) -> tuple[dict[str, str], str]:
    """Map demo keys to the file's own split names; check the masks against the data.

    Return an empty mapping and "none" when the file has no train and valid masks. Raise
    ValueError when a mask names a missing demonstration or two masks share one.
    """
    if "mask" not in source or any(name not in source["mask"] for name in _SPLIT_MASKS):
        return {}, "none"
    assigned: dict[str, str] = {}
    for name in _SPLIT_MASKS:
        members = [str(item.decode() if isinstance(item, bytes) else item)
                   for item in source["mask"][name][:]]
        unknown = sorted(set(members) - set(demos))
        if unknown:
            raise ValueError(f"mask/{name} names demonstrations that do not exist: {unknown[:3]}")
        clash = sorted(set(members) & assigned.keys())
        if clash:
            raise ValueError(f"mask/train and mask/valid both contain {clash[:3]}")
        assigned.update({member: name for member in members})
    return assigned, "native file: mask/train and mask/valid"


def _condition(source: Any) -> tuple[str, dict[str, Any]]:
    arguments = json.loads(source["data"].attrs["env_args"])
    environment = arguments["env_name"]
    if environment not in conversion.CONDITION_OF_ENV:
        raise ValueError(f"unsupported environment {environment!r}; "
                         f"expected one of {sorted(conversion.CONDITION_OF_ENV)}")
    return conversion.CONDITION_OF_ENV[environment], arguments


def _check_absolute(group: Any, source_id: str) -> None:
    actions = group["actions"]
    if len(actions.shape) != 2 or actions.shape[1] != _ACTION_VALUES:
        raise ValueError(f"{source_id}: actions have shape {tuple(actions.shape)}; "
                         f"expected (N, {_ACTION_VALUES})")
    if not conversion.looks_absolute(actions[:_ABSOLUTE_PROBE_ROWS].tolist()):
        raise ValueError(f"{source_id}: actions look like delta data (mean abs xyz below "
                         f"{conversion.ABSOLUTE_THRESHOLD}); the runners need absolute-action "
                         "low_dim_abs.hdf5 files")


def _convert(
    group: Any, source_id: str, condition: str, dataset: dict[str, str], split: str | None,
    split_source: str, provenance: dict[str, str],
) -> schema.Episode:
    obs = group["obs"]
    missing = [key for key in _OBS_KEYS if key not in obs]
    if missing:
        raise ValueError(f"{source_id}: missing observation keys {missing}")
    width = obs["object"].shape[-1]
    if width != _OBJECT_VALUES[condition]:
        raise ValueError(f"{source_id}: object has {width} values; {condition} has "
                         f"{_OBJECT_VALUES[condition]}")
    return conversion.demonstration_episode(
        source_id=source_id, condition=condition, dataset=dataset, split=split,
        split_source=split_source, provenance=provenance,
        object_state=obs["object"][:].tolist(), eef_pos=obs["robot0_eef_pos"][:].tolist(),
        eef_quat=obs["robot0_eef_quat"][:].tolist(),
        gripper_qpos=obs["robot0_gripper_qpos"][:].tolist(), actions=group["actions"][:].tolist())


def read_demonstrations(path: Path, created_at: str | None = None) -> Iterator[schema.Episode]:
    """Yield one episode per demonstration; raise TraceReadError for unreadable input."""
    source = None
    try:
        import h5py

        source = h5py.File(str(path), "r")
        condition, arguments = _condition(source)
        demos = sorted(source["data"].keys(), key=_demo_order)
        splits, split_source = split_assignment(source, demos)
        dataset = {"name": f"{condition}/ph/{path.name}",
                   "revision": f"unversioned (env_version {arguments.get('env_version')})",
                   "checksum": schema.sha256_file(path)}
        provenance = schema.make_provenance(conversion.SOURCE_COMMAND.format(path=path),
                                            created_at)
        _check_absolute(source["data"][demos[0]], demos[0])
        for key in demos:
            yield _convert(source["data"][key], key, condition, dataset, splits.get(key),
                           split_source if splits else "none", provenance)
    except Exception as error:
        raise schema.TraceReadError(f"Cannot read demonstrations {path}: {error}") from error
    finally:
        if source is not None:
            source.close()
