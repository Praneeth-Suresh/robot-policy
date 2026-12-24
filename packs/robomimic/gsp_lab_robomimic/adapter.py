"""The `robomimic` task adapter: conditions, policies, schemas, probe, pins and fixtures.

Importing this module imports no simulator package, torch, numpy or h5py. The run hook and
the demonstration reader import them inside their own modules when called.
"""

from __future__ import annotations

import importlib.resources
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from gsp_lab_robomimic import availability, checkout, pins, spaces
from gsp_lab_robomimic.policies import CONDITION_NAMES, POLICIES, dataset_path
from guided_streaming_policy.lab import schema
from guided_streaming_policy.lab.tasks.base import (
    CONTRACT_VERSION,
    ConditionSpec,
    FixtureSet,
    PolicySpec,
    PolicyStatus,
    ProbeResult,
    TrialCrashed,
    TrialRecord,
    TrialRequest,
)

__all__ = ["RobomimicTask"]

_PACKAGE = "gsp_lab_robomimic"


class RobomimicTask:
    """Robomimic Can, Square and Lift behind the Policy Trace Lab task contract."""

    supports_video = True
    name = "robomimic"
    contract_version = CONTRACT_VERSION

    def __init__(self, root: Path | None = None) -> None:
        self._explicit_root = root

    def _root(self) -> Path | None:
        return self._explicit_root if self._explicit_root is not None else (
            checkout.resolve_checkout())

    def fixtures(self) -> FixtureSet:
        """Locate the synthetic fixtures packaged with this pack."""
        root = Path(str(importlib.resources.files(_PACKAGE) / "fixtures"))
        return FixtureSet(root / "demos/clean", root / "demos/corrupt",
                          root / "scenarios/seeded_regression", root)

    def conditions(self) -> tuple[ConditionSpec, ...]:
        """Return can, square and lift; a condition without its checkpoint is not runnable."""
        return availability.condition_specs(self._root())

    def run_trial(self, request: TrialRequest) -> TrialRecord:
        """Run and record one trial in a worker process; raise TrialCrashed on failure."""
        from gsp_lab_robomimic.trial import run_robomimic_trial

        root = self._root()
        if root is None:
            raise TrialCrashed(checkout.checkout_problem())
        return run_robomimic_trial(request, root)

    def policies(self) -> tuple[PolicySpec, ...]:
        """Return the three reference policies."""
        return POLICIES

    def policy_statuses(self) -> tuple[PolicyStatus, ...]:
        """Report runnable or unavailable, naming the conditions that cannot run."""
        return availability.policy_statuses(self._root())

    def probe(self) -> ProbeResult:
        """Report the Robosuite version, asset presence and package availability."""
        root = self._root()
        assets = {path for spec in POLICIES for path in spec.checkpoints}
        assets.update(dataset_path(name) for name in CONDITION_NAMES)
        return ProbeResult(
            pins.SIMULATOR_NAME, pins.simulator_version(),
            {path: root is not None and (root / path).is_file() for path in sorted(assets)},
            availability.dependencies())

    def observation_schema(self) -> dict[str, Any]:
        """Return the recorded observation fields."""
        return spaces.observation_schema()

    def action_schema(self) -> dict[str, Any]:
        """Return the absolute action fields."""
        return spaces.action_schema()

    def timebase(self) -> dict[str, Any]:
        """Return the 20 Hz control period."""
        return spaces.timebase()

    def read_demonstrations(self, path: Path) -> Iterator[schema.Episode]:
        """Convert the native HDF5 file lazily; raise TraceReadError if unreadable."""
        from gsp_lab_robomimic.demonstrations import read_demonstrations

        return read_demonstrations(path)

    def pins_path(self) -> Path:
        """Return the pin document packaged with this pack."""
        return Path(str(importlib.resources.files(_PACKAGE) / "pins.json"))

    def current_pins(self) -> dict[str, Any]:
        """Recompute the simulator version and the checkpoint and configuration hashes."""
        return pins.compute_pins(self._root())
