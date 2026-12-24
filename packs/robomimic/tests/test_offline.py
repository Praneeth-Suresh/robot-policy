"""Offline use: conformance kit, list, check, demo and the report, with no simulator installed."""

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from gsp_lab_robomimic.adapter import RobomimicTask
from support import run_lab

from guided_streaming_policy.lab import testing

CHROME = Path("/usr/bin/google-chrome")
BROWSER_TIMEOUT_SECONDS = 60


class PackContractTests(testing.TaskContractTests):
    """Every conformance check on the pack; trial runs need the simulator and are skipped."""

    run_trials = False

    def make_adapter(self) -> RobomimicTask:
        return RobomimicTask()


class FixtureTests(unittest.TestCase):
    def test_all_ten_cases_are_declared_and_every_episode_is_flagged_synthetic(self) -> None:
        root = RobomimicTask().fixtures().root
        cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))["cases"]
        self.assertEqual(set(cases), set(testing.FIXTURE_CASES))
        manifests = list(root.rglob("manifest.json"))
        self.assertGreater(len(manifests), 40)
        for path in manifests:
            self.assertIs(json.loads(path.read_text(encoding="utf-8"))["synthetic"], True, path)

    def test_the_fixture_gate_is_the_shipped_obstacle_gate(self) -> None:
        pack = Path(__file__).resolve().parents[1]
        shipped = (pack / "configs/gate_obstacle.json").read_text(encoding="utf-8")
        for case in testing.SCENARIO_CASES:
            gate = RobomimicTask().fixtures().root / "scenarios" / case / "gate.json"
            self.assertEqual(json.loads(gate.read_text(encoding="utf-8")), json.loads(shipped))


class CommandTests(unittest.TestCase):
    def test_tasks_list_shows_the_pack_as_ready_with_three_policies(self) -> None:
        done = run_lab(None, "tasks", "list")
        self.assertEqual(done.returncode, 0, done.stderr)
        row = next(line for line in done.stdout.splitlines() if line.startswith("robomimic"))
        self.assertRegex(row, r"\s1\s+ready\s+3\s+can_hard, square_hard, can, square, lift$")

    def test_tasks_check_passes_and_names_the_skip(self) -> None:
        done = run_lab(None, "tasks", "check", "robomimic")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("pass fixture:missing_signal", done.stdout)
        self.assertRegex(done.stdout, r"skip reset_fingerprint: no runnable policy|"
                                      r"pass reset_fingerprint")
        self.assertRegex(done.stdout.strip().splitlines()[-1], r"\d+ passed, 0 failed, \d+ skipped")

    def test_the_demo_exits_one_as_declared_and_the_gate_names_the_separation_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            done = run_lab(None, "demo", "--task", "robomimic", "--out", temporary + "/demo")
            gate = json.loads(Path(temporary, "demo/gate/gate.json").read_text(encoding="utf-8"))
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(gate["verdict"], "REGRESSION")
        failed = [rule["id"] for rule in gate["rules"] if rule["verdict"] == "fail"]
        self.assertEqual(failed, ["separation_proxy"])

    def test_policies_lists_the_three_reference_policies(self) -> None:
        done = run_lab(None, "policies", "--task", "robomimic")
        self.assertEqual(done.returncode, 0, done.stderr)
        for name in ("robomimic/ccg", "robomimic/si", "robomimic/steg"):
            self.assertRegex(done.stdout, rf"{name}\s+(runnable|unavailable)\s+ckpt ")


class ReportTests(unittest.TestCase):
    """The fixture report has signal plots and no top-down scene, and nothing raises."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        done = run_lab(None, "demo", "--task", "robomimic", "--out", cls.directory.name + "/demo")
        assert done.returncode == 1, done.stderr
        cls.page = Path(cls.directory.name, "demo/report/report.html")

    def trace_data(self) -> dict[str, object]:
        text = self.page.read_text(encoding="utf-8")
        payload = re.search(r'id="trace-data">(.*?)</script>', text, re.S)
        assert payload is not None
        data: dict[str, object] = json.loads(payload[1])
        return data

    def test_no_recorded_field_is_two_dimensional_so_the_scene_has_nothing_to_draw(self) -> None:
        pair = self.trace_data()["pairs"][0]  # type: ignore[index]
        for side in ("baseline", "candidate"):
            declared = [*pair[side]["observation_schema"]["fields"].values(),
                        *pair[side]["action_schema"]["fields"].values()]
            self.assertNotIn([2], [field["shape"] for field in declared])
        self.assertEqual(pair["separation"]["signal"], "obs.eef_pos")
        self.assertEqual(len(pair["baseline"]["obs"]["eef_pos"][0]), 3)

    @unittest.skipUnless(CHROME.is_file(), "google-chrome is not installed")
    def test_in_a_browser_the_plots_are_drawn_the_scene_is_empty_and_nothing_fails(self) -> None:
        with tempfile.TemporaryDirectory() as profile:
            done = subprocess.run(
                [str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu",
                 f"--user-data-dir={profile}", "--enable-logging=stderr", "--v=0", "--dump-dom",
                 "--virtual-time-budget=2000", self.page.as_uri() + "#pair=can:0&step=4"],
                capture_output=True, text=True, timeout=BROWSER_TIMEOUT_SECONDS, check=True)
        dom = done.stdout
        for side in ("baseline", "candidate"):
            scene = re.search(rf'<svg id="{side}-scene"[^>]*>(.*?)</svg>', dom, re.S)
            self.assertIsNotNone(scene)
            self.assertEqual(scene[1].strip(), "")  # type: ignore[index]
        labels = re.findall(r'role="img"[^>]*aria-label="([^"]*)"', dom)
        self.assertTrue(any(label.startswith("Separation proxy") for label in labels))
        self.assertTrue(any(label.startswith("Native reward") for label in labels))
        self.assertGreaterEqual(len(re.findall(r"<polyline", dom)), 3)
        self.assertNotRegex(done.stderr, r"Uncaught|CONSOLE.*[Ee]rror")


if __name__ == "__main__":
    unittest.main()
