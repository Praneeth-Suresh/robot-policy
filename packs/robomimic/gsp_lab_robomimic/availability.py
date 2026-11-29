"""What can run on this machine: packages, the checkout, datasets and checkpoints.

Nothing here imports a simulator package. `find_spec` and file checks decide, so listing the
pack stays cheap. A condition is runnable when its dataset and SI checkpoint exist. A policy
is runnable when the packages and the checkout are present, at least one condition is
runnable, and every runnable condition has the policy's other files (the CCG critic).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from gsp_lab_robomimic import checkout
from gsp_lab_robomimic.policies import (
    CONDITION_DESCRIPTIONS,
    CONDITION_NAMES,
    POLICIES,
    critic_checkpoint,
    dataset_path,
    si_checkpoint,
)
from guided_streaming_policy.lab.tasks.base import ConditionSpec, PolicySpec, PolicyStatus

__all__ = ["DEPENDENCIES", "condition_specs", "dependencies", "policy_statuses", "required_files"]

DEPENDENCIES = ("torch", "numpy", "h5py", "robosuite", "robomimic", "mujoco", "gym", "diffusers",
                "scipy", "cv2", "imageio", "tqdm")


def dependencies() -> dict[str, bool]:
    """Report which Python packages are importable, without importing them."""
    return {name: importlib.util.find_spec(name) is not None for name in DEPENDENCIES}


def required_files(policy: str, condition: str) -> tuple[str, ...]:
    """Return the repository-relative files one policy needs to run one condition."""
    files = [dataset_path(condition), si_checkpoint(condition)]
    if policy == "robomimic/ccg":
        files.append(critic_checkpoint(condition))
    return tuple(files)


def _missing(root: Path | None, files: tuple[str, ...]) -> list[str]:
    return [path for path in files if root is None or not (root / path).is_file()]


def _base_missing(root: Path | None, condition: str) -> list[str]:
    return _missing(root, required_files("robomimic/si", condition))


def condition_specs(root: Path | None) -> tuple[ConditionSpec, ...]:
    """Describe the conditions; one without its dataset or SI checkpoint is not runnable."""
    specs = []
    for name in CONDITION_NAMES:
        missing = _base_missing(root, name)
        reason = f" Not runnable here: missing {', '.join(missing)}." if missing else ""
        specs.append(ConditionSpec(name, CONDITION_DESCRIPTIONS[name] + reason,
                                   runnable=not missing))
    return tuple(specs)


def _general_causes(root: Path | None) -> list[str]:
    causes = [] if root is not None else [checkout.checkout_problem()]
    absent = [name for name, present in dependencies().items() if not present]
    if absent:
        causes.append(f"missing Python packages {', '.join(absent)} (install the robomimic extra)")
    return causes


def _status(spec: PolicySpec, root: Path | None) -> PolicyStatus:
    general = _general_causes(root)
    runnable = [name for name in CONDITION_NAMES if not _base_missing(root, name)]
    extra = [f"missing {path}" for name in runnable
             for path in _missing(root, required_files(spec.name, name))]
    gaps = [f"not runnable for {name}: missing {', '.join(_base_missing(root, name))}"
            for name in CONDITION_NAMES if name not in runnable and root is not None]
    blocked = bool(general or extra or not runnable)
    causes = "; ".join(general + extra + gaps)
    return PolicyStatus(spec, "unavailable" if blocked else "runnable", causes or None)


def policy_statuses(root: Path | None) -> tuple[PolicyStatus, ...]:
    """Report each policy; a runnable policy still names the conditions it cannot run."""
    return tuple(_status(spec, root) for spec in POLICIES)
