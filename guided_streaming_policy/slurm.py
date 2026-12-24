"""Optional Slurm submission at the CLI boundary; no simulator imports."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_OPTIONS = {
    "partition": "partition",
    "account": "account",
    "qos": "qos",
    "gres": "gres",
    "time": "time",
    "memory": "mem",
    "cpus_per_task": "cpus-per-task",
    "output": "output",
    "error": "error",
}
_KEYS = {*_OPTIONS, "host", "workdir", "python", "environment", "require_gpu", "sbatch"}


@dataclass(frozen=True)
class Submission:
    """Exact command and stdin script used for a submission."""

    command: list[str]
    script: str


def _text(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value or any(c in value for c in "\r\n\x00"):
        raise ValueError(f"{key} must be a nonempty single-line string")
    return value


def _scheduler_options(profile: dict[str, Any]) -> list[str]:
    command = []
    for key, option in _OPTIONS.items():
        if key not in profile:
            continue
        value = profile[key]
        if key == "cpus_per_task":
            if type(value) is not int or value < 1:
                raise ValueError("cpus_per_task must be a positive integer")
            value = str(value)
        command.append(f"--{option}={_text(value, key)}")
    return command


def _environment_lines(environment: Any) -> list[str]:
    if not isinstance(environment, dict):
        raise ValueError("environment must be an object of shell variable names and string values")
    lines = []
    for key, value in environment.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid environment name: {key!r}")
        lines.append(f"export {key}={shlex.quote(_text(value, key))}")
    return lines


def prepare(path: Path, arguments: list[str]) -> Submission:
    """Validate a profile and construct a job without contacting the cluster."""
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or set(profile) - _KEYS:
        raise ValueError("Slurm profile must be an object containing only documented keys")
    workdir = _text(profile.get("workdir"), "workdir")
    python = _text(profile.get("python"), "python")
    if not workdir.startswith("/") or not python.startswith("/"):
        raise ValueError("workdir and python must be absolute cluster paths")
    host = profile.get("host")
    if host is not None and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", _text(host, "host")):
        raise ValueError("host must be an SSH host alias or user@hostname")
    require_gpu = profile.get("require_gpu", True)
    if not isinstance(require_gpu, bool):
        raise ValueError("require_gpu must be a boolean")
    command = [_text(profile.get("sbatch", "sbatch"), "sbatch"), "--parsable", "--chdir=" + workdir]
    command.extend(_scheduler_options(profile))
    if require_gpu and "gres" not in profile:
        command.append("--gres=gpu:1")
    lines = ["#!/bin/bash", "set -euo pipefail", "cd -- " + shlex.quote(workdir)]
    lines.extend(_environment_lines(profile.get("environment", {})))
    if require_gpu:
        check = (
            "import torch; assert torch.cuda.is_available(), "
            "'Allocated job has no visible CUDA GPU'"
        )
        lines.append(shlex.join([python, "-c", check]))
    lines.append("exec " + shlex.join([python, "-m", "guided_streaming_policy", *arguments]))
    if host is not None:
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            shlex.join(command),
        ]
    return Submission(command, "\n".join(lines) + "\n")


def execute(plan: Submission, *, dry_run: bool = False) -> int:
    """Submit once and report the scheduler job id, or print a contact-free preview."""
    if dry_run:
        sys.stdout.write(
            json.dumps({"command": plan.command, "script": plan.script}, indent=2) + "\n"
        )
        return 0
    result = subprocess.run(
        plan.command, input=plan.script, text=True, capture_output=True, timeout=30, check=False
    )
    if result.returncode:
        raise ValueError(f"Slurm submission failed: {result.stderr.strip()}")
    job = result.stdout.strip()
    if not re.fullmatch(r"[0-9]+(?:;[A-Za-z0-9_.-]+)?", job):
        raise ValueError(
            f"Slurm returned an unrecognized job id: {job!r}; inspect scheduler before retrying"
        )
    sys.stdout.write(f"Slurm job queued: {job}. Execution has not completed yet.\n")
    return 0
