"""Conditions, policy statuses and the exit code of `gsp lab run` when a file is missing."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gsp_lab_robomimic import availability
from gsp_lab_robomimic.adapter import RobomimicTask
from gsp_lab_robomimic.policies import (
    CONDITION_NAMES,
    POLICIES,
    critic_checkpoint,
    dataset_path,
    si_checkpoint,
)
from support import fake_checkout, run_lab, write_comparison

ALL_PACKAGES = {name: True for name in availability.DEPENDENCIES}
CAN_SQUARE = [path for name in ("can", "square")
              for path in (si_checkpoint(name), dataset_path(name), critic_checkpoint(name))]


class ConditionTests(unittest.TestCase):
    def test_original_and_hard_conditions_in_a_fixed_order(self) -> None:
        specs = RobomimicTask(Path("/nonexistent")).conditions()
        self.assertEqual([spec.name for spec in specs],
                         ["can_hard", "square_hard", "can", "square", "lift"])
        self.assertTrue(all(spec.description for spec in specs))

    def test_a_condition_without_its_checkpoint_names_the_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = fake_checkout(Path(temporary), CAN_SQUARE)
            specs = {spec.name: spec for spec in RobomimicTask(root).conditions()}
        self.assertTrue(specs["can"].runnable and specs["square"].runnable)
        self.assertFalse(specs["lift"].runnable)
        self.assertIn(si_checkpoint("lift"), specs["lift"].description)


class StatusTests(unittest.TestCase):
    def statuses(
        self, files: list[str], packages: dict[str, bool] | None = None,
    ) -> dict[str, tuple[str, str | None]]:
        with tempfile.TemporaryDirectory() as temporary:
            root = fake_checkout(Path(temporary), files)
            with mock.patch.object(availability, "dependencies",
                                   return_value=packages or ALL_PACKAGES):
                found = RobomimicTask(root).policy_statuses()
        return {item.spec.name: (item.status, item.reason) for item in found}

    def test_runnable_policies_name_the_lift_gap_in_the_reason(self) -> None:
        for name, (status, reason) in self.statuses(CAN_SQUARE).items():
            with self.subTest(policy=name):
                self.assertEqual(status, "runnable")
                self.assertIn("not runnable for lift", reason or "")
                self.assertIn(si_checkpoint("lift"), reason or "")

    def test_a_missing_critic_blocks_only_the_ccg_policy_and_names_the_file(self) -> None:
        files = [path for path in CAN_SQUARE if path != critic_checkpoint("can")]
        found = self.statuses(files)
        self.assertEqual(found["robomimic/si"][0], "runnable")
        self.assertEqual(found["robomimic/steg"][0], "runnable")
        self.assertEqual(found["robomimic/ccg"][0], "unavailable")
        self.assertIn(critic_checkpoint("can"), found["robomimic/ccg"][1] or "")

    def test_missing_packages_make_every_policy_unavailable_and_are_listed(self) -> None:
        packages = {**ALL_PACKAGES, "robosuite": False, "h5py": False}
        for name, (status, reason) in self.statuses(CAN_SQUARE, packages).items():
            with self.subTest(policy=name):
                self.assertEqual(status, "unavailable")
                self.assertIn("h5py, robosuite", reason or "")

    def test_no_checkpoint_at_all_is_unavailable(self) -> None:
        for status, reason in self.statuses([]).values():
            self.assertEqual(status, "unavailable")
            self.assertIn(si_checkpoint("can"), reason or "")

    def test_no_checkout_says_how_to_set_one(self) -> None:
        with mock.patch.object(availability, "dependencies", return_value=ALL_PACKAGES):
            found = availability.policy_statuses(None)
        self.assertEqual({item.spec.name for item in found}, {spec.name for spec in POLICIES})
        for item in found:
            self.assertEqual(item.status, "unavailable")
            self.assertIn("GSP_LAB_CHECKOUT", item.reason or "")

    def test_condition_names_match_the_declared_conditions(self) -> None:
        self.assertEqual(CONDITION_NAMES, ("can_hard", "square_hard", "can", "square", "lift"))


class RunSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.temporary = Path(self.directory.name)

    def run_variant(self, condition: str, files: list[str]) -> tuple[int, str]:
        root = fake_checkout(self.temporary / "checkout", files)
        config = write_comparison(self.temporary / "comparison.json", condition)
        done = run_lab(root, "run", "--comparison", str(config), "--variant", "baseline",
                       "--out", str(self.temporary / "out"))
        return done.returncode, done.stderr

    def test_run_for_lift_exits_two_and_names_the_checkpoint(self) -> None:
        code, error = self.run_variant("lift", CAN_SQUARE)
        self.assertEqual(code, 2, error)
        self.assertIn(si_checkpoint("lift"), error)

    def test_run_for_an_unknown_condition_exits_two(self) -> None:
        code, error = self.run_variant("door", CAN_SQUARE)
        self.assertEqual(code, 2, error)
        self.assertIn("supported: can_hard, square_hard, can, square, lift", error)

    def test_run_with_unpinned_files_or_no_simulator_exits_two_before_any_trial(self) -> None:
        code, error = self.run_variant("can", CAN_SQUARE)
        self.assertEqual(code, 2, error)
        # Without the extra the simulator version differs; with it the empty files fail the pin.
        self.assertRegex(error, "simulator version mismatch|pin changed")
        self.assertFalse((self.temporary / "out").exists())


if __name__ == "__main__":
    unittest.main()
