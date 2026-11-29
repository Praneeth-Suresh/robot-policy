"""Compute simulator, checkpoint-byte and resolved-default configuration pins.

Regenerate `pins.json` with `python packs/robomimic/tools/build_fixtures.py` on a machine that
has the checkpoints; an absent checkpoint is pinned as null (Lift has none published).
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

from gsp_lab_robomimic.policies import POLICIES
from guided_streaming_policy.lab import adapters, schema

__all__ = ["SIMULATOR_NAME", "compute_pins", "pin_file_document", "simulator_version"]

SIMULATOR_NAME = "robosuite"


def simulator_version() -> str | None:
    """Return the installed Robosuite version from package metadata, or None."""
    try:
        return importlib.metadata.version(SIMULATOR_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None


def compute_pins(root: Path | None, version: str | None = None) -> dict[str, Any]:
    """Recompute task pins from disk, keeping absent checkpoints explicitly null."""
    paths = sorted({path for spec in POLICIES for path in spec.checkpoints})
    hashes = {path: (schema.sha256_file(root / path)
                     if root is not None and (root / path).is_file() else None)
              for path in paths}
    policies = {
        spec.name: {
            "checkpoints": {path: hashes[path] for path in spec.checkpoints},
            "config_sha256": adapters.config_sha256(adapters.resolve_policy_config(spec, {})),
        }
        for spec in POLICIES
    }
    return {"simulator": {"name": SIMULATOR_NAME,
                          "version": version if version is not None else simulator_version()},
            "policies": policies}


def pin_file_document(root: Path | None, version: str | None = None) -> dict[str, Any]:
    """Wrap the pins in a versioned document with a tasks map."""
    return {"schema_version": schema.SCHEMA_VERSION,
            "tasks": {"robomimic": compute_pins(root, version)}}
