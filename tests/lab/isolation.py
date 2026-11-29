"""Test isolation from task packs installed in the surrounding environment.

`tests/lab/__init__.py` calls `install()` once, so every registry lookup in a test sees
only the lab's own packs plus the throwaway ones a test installs with `installed_packs`.
Child interpreters get the same view through `child_environment()`.
"""

import importlib.util
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

__all__ = ["child_environment", "install", "show"]

_SITE = Path(__file__).resolve().parent / "isolation_site"
_SHOWN: set[str] = set()
_STATE: dict[str, object] = {}


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gsp_test_isolation", _SITE / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install() -> None:
    """Hide installed packs for the rest of this process; calling it again does nothing."""
    if "undo" not in _STATE:
        _STATE["undo"] = _load().hide_installed_packs(lambda: tuple(_SHOWN))


@contextmanager
def show(*distributions: str) -> Iterator[None]:
    """Make throwaway distributions visible inside the block (used by `installed_packs`)."""
    added = set(distributions) - _SHOWN
    _SHOWN.update(added)
    try:
        yield
    finally:
        _SHOWN.difference_update(added)


def child_environment() -> dict[str, str]:
    """An environment for a child interpreter that hides installed packs the same way."""
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = f"{_SITE}{os.pathsep}{existing}" if existing else str(_SITE)
    return environment
