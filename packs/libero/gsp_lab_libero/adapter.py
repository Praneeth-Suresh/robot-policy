"""LIBERO's task contract, with inexpensive discovery and explicit asset status."""

import importlib.metadata
import importlib.util
import json
from pathlib import Path
from typing import Any

from gsp_lab_libero import models, spaces
from guided_streaming_policy.lab import adapters, schema
from guided_streaming_policy.lab.tasks.base import (
    CONTRACT_VERSION,
    ConditionSpec,
    FixtureSet,
    PolicySpec,
    PolicyStatus,
    ProbeResult,
    TunableSpec,
)


def specifications() -> Any:
    return tuple(
        (
            PolicySpec(
                name,
                f"{key} LIBERO adapter; external task-compatible weights",
                paper,
                "gsp_lab_libero.runner:run_trial",
                (key + ".json",),
                (
                    TunableSpec("max_steps", 220, "Maximum control steps after ten settling steps"),
                    TunableSpec(
                        "replan_steps", 5, "Actions executed before replanning; OpenVLA uses one"
                    ),
                    TunableSpec("device", "cuda", "Model device (LeRobot backend)"),
                ),
            )
            for (name, (key, paper)) in models.ASSETS.items()
        )
    )


class LiberoTask:
    supports_video = True
    name = "libero"
    contract_version = CONTRACT_VERSION

    def conditions(self) -> Any:
        return tuple(
            (
                ConditionSpec(f"{suite}_{index}", f"{suite} task index {index}")
                for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
                for index in range(10)
            )
        )

    def policies(self) -> Any:
        return specifications()

    def policy_statuses(self) -> Any:
        statuses = []
        for spec in self.policies():
            backend = {
                "libero/openvla": ("experiments", "tensorflow", "prismatic", "transformers"),
                "libero/pi0": ("openpi",),
                "libero/pi05": ("openpi",),
                "libero/pi05_lerobot": ("lerobot", "transformers"),
            }[spec.name]
            missing = [
                name
                for name in ("libero", "torch", *backend)
                if importlib.util.find_spec(name) is None
            ]
            path = models.manifest_path(spec.name)
            reason = "missing dependencies: " + ", ".join(missing) if missing else None
            if not path.is_file():
                reason = f"missing checkpoint manifest {path}; see LIBERO integration instructions"
            statuses.append(PolicyStatus(spec, "unavailable" if reason else "runnable", reason))
        return tuple(statuses)

    def probe(self) -> Any:
        try:
            version = importlib.metadata.version("hf-libero")
        except importlib.metadata.PackageNotFoundError:
            version = None
        return ProbeResult(
            "hf-libero",
            version,
            {
                str(models.manifest_path(s)): models.manifest_path(s).is_file()
                for s in models.ASSETS
            },
            {s: importlib.util.find_spec(s) is not None for s in ("libero", "torch")},
        )

    def run_trial(self, request: Any) -> Any:
        from gsp_lab_libero.runner import run_trial

        return run_trial(request)

    observation_schema = staticmethod(spaces.observation_schema)
    action_schema = staticmethod(spaces.action_schema)
    timebase = staticmethod(spaces.timebase)

    def read_demonstrations(self, path: Any) -> Any:
        return adapters.read_traces(path)

    def fixtures(self) -> Any:
        root = Path(__file__).parent / "fixtures"
        return FixtureSet(
            root / "demos/clean", root / "demos/corrupt", root / "scenarios/seeded_regression", root
        )

    def pins_path(self) -> Any:
        external = models.asset_root() / "pins.json"
        return external if external.is_file() else Path(__file__).with_name("pins.json")

    def current_pins(self) -> Any:
        return {
            "simulator": {"name": "hf-libero", "version": self.probe().simulator_version},
            "policies": {
                spec.name: {
                    "checkpoints": {
                        p: schema.sha256_file(models.asset_root() / p)
                        if (models.asset_root() / p).is_file()
                        else None
                        for p in spec.checkpoints
                    },
                    "config_sha256": adapters.config_sha256(
                        adapters.resolve_policy_config(spec, {})
                    ),
                }
                for spec in self.policies()
            },
        }


def write_pins() -> Any:
    """Explicit asset preparation step; run before recording comparison results."""
    task = LiberoTask()
    destination = models.asset_root() / "pins.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    adapters.write_report_file(
        destination,
        json.dumps(
            {"schema_version": schema.SCHEMA_VERSION, "tasks": {task.name: task.current_pins()}},
            indent=2,
        ),
    )
