"""Run the Robomimic pack's own tests as part of `python -m unittest discover -s tests`.

The pack keeps its tests next to its code (`packs/robomimic/tests`). This module adds the
pack to `sys.path`, so the tests run from a source checkout without installing it, and hands
the suite to the test runner through the `load_tests` protocol.
"""

import sys
import unittest
from pathlib import Path

__all__: list[str] = []

_PACK = Path(__file__).resolve().parents[1] / "packs" / "robomimic"


def load_tests(
    _loader: unittest.TestLoader, tests: unittest.TestSuite, _pattern: str | None,
) -> unittest.TestSuite:
    """Discover the pack's tests; the first sys.path entry wins over any installed copy."""
    if str(_PACK) not in sys.path:
        sys.path.insert(0, str(_PACK))
    # A separate loader: discovery resets the top-level directory of the loader it runs on.
    nested = unittest.TestLoader()
    tests.addTests(nested.discover(str(_PACK / "tests"), top_level_dir=str(_PACK / "tests")))
    return tests
