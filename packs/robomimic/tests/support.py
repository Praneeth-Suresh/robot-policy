"""Shared helpers: a fake source checkout with empty checkpoint and dataset files."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PACK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACK_ROOT.parents[1]
CHILD_TIMEOUT_SECONDS = 120

__all__ = [
    "CHILD_TIMEOUT_SECONDS", "PACK_ROOT", "REPO_ROOT", "fake_checkout", "run_lab",
    "write_comparison",
]


def fake_checkout(parent: Path, files: Iterable[str]) -> Path:
    """Create `Robomimic/run_trial.py` and the listed empty files under `parent`."""
    for relative in ("Robomimic/run_trial.py", *files):
        path = parent / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return parent


def write_comparison(path: Path, condition: str, policy: str = "robomimic/si") -> Path:
    """Write a one-cell comparison config that names `condition`."""
    document: dict[str, Any] = {
        "schema_version": "0.1", "name": "check", "task": "robomimic",
        "simulator_version": "1.5.2",
        "matrix": {"conditions": [condition], "seeds": [0]},
        "variants": {"baseline": {"policy": policy}, "candidate": {"policy": policy}},
        "intended_differences": [],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


_LAB = """
import sys
from guided_streaming_policy.lab.tasks import registry
from gsp_lab_robomimic.adapter import RobomimicTask
if "robomimic" not in registry.task_names():
    registry.register("robomimic", RobomimicTask)
from guided_streaming_policy.cli import main
raise SystemExit(main(["lab", *sys.argv[1:]]))
"""


def run_lab(checkout: Path | None, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run `gsp lab <arguments>` in a fresh interpreter with the pack registered."""
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(PACK_ROOT), *(path for path in sys.path if path)])}
    environment.pop("GSP_LAB_CHECKOUT", None)
    if checkout is not None:
        environment["GSP_LAB_CHECKOUT"] = str(checkout)
    with tempfile.TemporaryDirectory() as temporary:
        return subprocess.run([sys.executable, "-c", _LAB, *arguments], capture_output=True,
                              text=True, env=environment, cwd=temporary,
                              timeout=CHILD_TIMEOUT_SECONDS, check=False)
