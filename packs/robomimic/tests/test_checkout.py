"""Checkout resolution: one documented environment variable, then the lab's own location."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gsp_lab_robomimic import checkout


def _fake_checkout(parent: Path) -> Path:
    marker = parent / checkout.MARKER
    marker.parent.mkdir(parents=True)
    marker.write_text("", encoding="utf-8")
    return parent


class CheckoutTests(unittest.TestCase):
    def test_the_environment_variable_wins(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = _fake_checkout(Path(temporary))
            with mock.patch.dict(os.environ, {checkout.ENV_VAR: str(root)}):
                self.assertEqual(checkout.resolve_checkout(), root.resolve())

    def test_a_directory_without_the_research_scripts_is_not_a_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.dict(os.environ, {checkout.ENV_VAR: temporary}):
                self.assertIsNone(checkout.resolve_checkout())
                self.assertIn(checkout.ENV_VAR, checkout.checkout_problem())
                self.assertIn(temporary, checkout.checkout_problem())

    def test_without_the_variable_the_lab_location_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = _fake_checkout(Path(temporary))
            environment = {key: value for key, value in os.environ.items()
                           if key != checkout.ENV_VAR}
            with mock.patch.dict(os.environ, environment, clear=True), \
                    mock.patch.object(checkout, "repo_root", return_value=root):
                self.assertEqual(checkout.resolve_checkout(), root.resolve())


if __name__ == "__main__":
    unittest.main()
