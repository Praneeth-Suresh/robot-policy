"""episode_metric gate rules, derived distance-proxy metrics and paired bootstrap."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

from guided_streaming_policy.lab import gate, metrics, schema
from tests.lab.helpers import gate_comparison, gate_config, gate_document, gate_episodes

__all__: list[str] = []


def _rule(**changes: Any) -> dict[str, Any]:
    rule = {"id": "collisions", "metric": "episode_metric", "name": "collision_proxy",
            "aggregate": "rate", "direction": "max", "units": "fraction", "threshold": 0.0,
            "min_coverage": 1.0, "required": True}
    return {**rule, **changes}


def _with_native(episodes: list[schema.Episode], values: list[dict[str, Any]],
                 ) -> list[schema.Episode]:
    for episode, native in zip(episodes, values, strict=True):
        episode.manifest["outcome"]["native"] = native
    return episodes


class EpisodeRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_gate(self, rule: dict[str, Any], candidate: list[dict[str, Any]],
                 baseline: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        document = gate_document()
        document["rules"] = [document["rules"][0], rule]
        self.runs = getattr(self, "runs", 0) + 1
        root = self.root / f"run{self.runs}"
        root.mkdir()
        compare = gate_comparison(
            root, candidate=_with_native(gate_episodes(), candidate),
            baseline=_with_native(gate_episodes(), baseline or [{}, {}, {}]))
        config = gate_config(root / "gate-config.json", document)
        return gate.evaluate_gate(compare, config, base_dir=root / "compare")

    def test_rate_above_threshold_is_a_regression(self) -> None:
        result = self.run_gate(_rule(), [{"collision_proxy": True}, {"collision_proxy": False},
                                         {"collision_proxy": False}],
                               [{"collision_proxy": False}] * 3)
        rule = result["rules"][1]
        self.assertEqual((rule["verdict"], result["verdict"]), ("fail", "REGRESSION"))
        self.assertAlmostEqual(rule["candidate_value"], 1 / 3)
        self.assertEqual((rule["baseline_value"], rule["losses"], rule["wins"]), (0.0, 1, 0))
        self.assertEqual(rule["name"], "collision_proxy")

    def test_all_clear_passes_and_direction_min_works(self) -> None:
        clear = [{"collision_proxy": False, "min_clearance": 12.0}] * 3
        self.assertEqual(self.run_gate(_rule(), clear)["rules"][1]["verdict"], "pass")
        rule = _rule(id="clear", name="min_clearance", aggregate="min", direction="min",
                     units="px", threshold=10.0)
        self.assertEqual(self.run_gate(rule, clear)["rules"][1]["verdict"], "pass")
        rule["threshold"] = 20.0
        self.assertEqual(self.run_gate(rule, clear)["rules"][1]["verdict"], "fail")

    def test_missing_metric_is_unknown_and_blocks_never_invented(self) -> None:
        result = self.run_gate(_rule(), [{"collision_proxy": False}, {}, {}])
        rule = result["rules"][1]
        self.assertEqual(rule["verdict"], "unknown")
        self.assertIn("reported by 0.33", rule["reason"])
        self.assertEqual(result["verdict"], "BLOCKED")

    def test_subset_scores_only_flagged_episodes(self) -> None:
        values = [{"ambiguous": True, "abstained": True}, {"ambiguous": False, "abstained": False},
                  {"ambiguous": False, "abstained": False}]
        rule = _rule(id="abstain", name="abstained", subset="ambiguous", threshold=1.0,
                     direction="min")
        result = self.run_gate(rule, values)
        self.assertEqual((result["rules"][1]["verdict"], result["rules"][1]["samples"]),
                         ("pass", 1))
        empty = self.run_gate(rule, [{"ambiguous": False}] * 3)
        self.assertIn("no candidate episodes in subset", empty["rules"][1]["reason"])

    def test_config_validation_names_the_bad_key(self) -> None:
        cases = (({"aggregate": "median"}, "aggregate"), ({"direction": "up"}, "direction"),
                 ({"min_coverage": 0}, "min_coverage"), ({"tolerance": 1}, "unknown key"))
        for change, text in cases:
            document = gate_document()
            document["rules"] = [_rule(**change)]
            with self.assertRaisesRegex(schema.ConfigError, text):
                gate_config(self.root / "g.json", document)


class DerivedMetricTests(unittest.TestCase):
    GEOMETRY = {"obstacles": [{"position": [0.0, 0.0]}]}

    @staticmethod
    def _steps(points: list[list[float]]) -> list[dict[str, Any]]:
        return [{"action_executed": {"target": point}} for point in points]

    def test_clearance_collision_time_and_success(self) -> None:
        steps = self._steps([[100.0, 0.0], [40.0, 0.0], [20.0, 0.0], [60.0, 0.0]])
        result = metrics.derived_metrics(
            steps, self.GEOMETRY, signal="action_executed.target", clearance=30.0, dt=0.1,
            speed_cap=500.0, threat_distance=60.0, native_success=True)
        self.assertEqual(result["min_clearance"], -10.0)
        self.assertIs(result["collision_proxy"], True)
        self.assertAlmostEqual(result["time_below_clearance"], 0.1)
        self.assertIs(result["violation_free_success"], False)
        self.assertEqual(result["reaction_steps"], 2.0)  # onset step 1, distance grows at step 3
        self.assertIs(result["speed_cap_breach"], True)  # 400 px/s step 1->2? 60 px / 0.1 = 600

    def test_absent_evidence_gives_nothing(self) -> None:
        self.assertEqual(metrics.derived_metrics(
            [{}], self.GEOMETRY, signal="action_executed.target", clearance=30.0), {})
        self.assertEqual(metrics.derived_metrics(
            self._steps([[1.0, 1.0]]), {}, signal="action_executed.target", clearance=30.0), {})


class BootstrapTests(unittest.TestCase):
    def test_deterministic_and_brackets_the_mean(self) -> None:
        deltas = [0.1, 0.2, 0.3, -0.1, 0.4, 0.2]
        first = metrics.paired_bootstrap_ci(deltas, seed=3)
        self.assertEqual(first, metrics.paired_bootstrap_ci(deltas, seed=3))
        mean, low, high = first
        self.assertAlmostEqual(mean, sum(deltas) / 6)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)

    def test_clusters_widen_the_interval(self) -> None:
        deltas = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
        flat = metrics.paired_bootstrap_ci(deltas, seed=1)
        clustered = metrics.paired_bootstrap_ci(deltas, ["a", "a", "a", "b", "b", "b"], seed=1)
        self.assertGreater(clustered[2] - clustered[1], flat[2] - flat[1])

    def test_bad_input_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            metrics.paired_bootstrap_ci([])
        with self.assertRaises(ValueError):
            metrics.paired_bootstrap_ci([1.0], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
