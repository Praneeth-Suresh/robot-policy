"""Find the source checkout that holds the Robomimic research scripts and checkpoints.

The research code (`Robomimic/`), the datasets and the checkpoints are not part of any
wheel. As for Push-T, the pack needs a source checkout. The Push-T adapter takes the
checkout from the location of the installed lab package, which only works for an editable
install. This pack adds one documented override: the environment variable
`GSP_LAB_CHECKOUT`, the path of the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

from guided_streaming_policy.paths import repo_root

__all__ = ["ENV_VAR", "MARKER", "checkout_problem", "resolve_checkout"]

ENV_VAR = "GSP_LAB_CHECKOUT"
MARKER = "Robomimic/run_trial.py"


def _candidate() -> Path:
    configured = os.environ.get(ENV_VAR)
    return Path(configured).expanduser() if configured else repo_root()


def resolve_checkout() -> Path | None:
    """Return the repository root holding `Robomimic/run_trial.py`, or None."""
    root = _candidate()
    return root.resolve() if (root / MARKER).is_file() else None


def checkout_problem() -> str:
    """Say why no checkout was found and how to fix it."""
    origin = f"{ENV_VAR}={os.environ[ENV_VAR]!r}" if ENV_VAR in os.environ else "the lab install"
    return (f"no source checkout with {MARKER} found via {origin}; "
            f"set {ENV_VAR} to the repository root")
