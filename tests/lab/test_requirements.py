"""Requirement packs: frozen acceptable-outcome specs, contexts, and the slosh proxy (#14)."""

import json
import tempfile
import unittest
from pathlib import Path

from guided_streaming_policy.lab import metrics, requirements, schema

__all__: list[str] = []
_EXAMPLE = Path(__file__).resolve().parents[2] / "docs/lab/examples/fragile_keepout.json"


class RequirementTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "spec.json"
        self.path.write_bytes(_EXAMPLE.read_bytes())

    def test_the_shipped_example_compiles_to_a_valid_gate_config(self) -> None:
        spec = requirements.load_spec(self.path)
        gate_path = self.root / "gate.json"
        gate_path.write_text(json.dumps(requirements.gate_document(spec)))
        config = schema.load_gate_config(gate_path)
        self.assertEqual([rule.id for rule in config.rules],
                         ["fragile_no_violation", "violation_free_success"])
        self.assertEqual(config.rules[0].subset, "fragile")
        self.assertEqual(config.min_completed_pairs, 6)

    def test_freeze_verify_and_tamper_detection(self) -> None:
        with self.assertRaisesRegex(requirements.SpecError, "not frozen"):
            requirements.verify(self.path)
        digest = requirements.freeze(self.path)
        self.assertEqual(requirements.verify(self.path), digest)
        self.assertEqual(requirements.verify(self.path, expected=digest), digest)
        with self.assertRaisesRegex(requirements.SpecError, "differs"):
            requirements.verify(self.path, expected="0" * 64)
        document = json.loads(self.path.read_text())
        document["acceptable"]["rules"][0]["threshold"] = 0.5  # tuned after seeing results
        self.path.write_text(json.dumps(document))
        with self.assertRaisesRegex(requirements.SpecError, "differs from its frozen digest"):
            requirements.verify(self.path)
        with self.assertRaisesRegex(requirements.SpecError, "changed after it was frozen"):
            requirements.freeze(self.path)

    def test_contexts_are_deterministic_and_carry_attributes(self) -> None:
        spec = requirements.load_spec(self.path)
        first, second = requirements.contexts(spec), requirements.contexts(spec)
        self.assertEqual(first, second)
        self.assertEqual([c["seed"] for c in first], spec["contexts"]["seeds"])
        self.assertTrue(all(isinstance(c["fragile"], bool) for c in first))
        self.assertTrue({c["fragile"] for c in first} == {True, False})

    def test_invalid_specs_are_refused_with_the_key_named(self) -> None:
        base = json.loads(self.path.read_text())
        for mutate, text in (
            (lambda d: d.pop("instruction"), "instruction"),
            (lambda d: d["contexts"].update(seeds=[]), "contexts.seeds"),
            (lambda d: d["contexts"]["attributes"]["fragile"].update(probability=2), "probability"),
            (lambda d: d["acceptable"].update(rules=[]), "acceptable.rules"),
            (lambda d: d.update(extra=1), "unknown keys"),
        ):
            document = json.loads(json.dumps(base))
            mutate(document)
            self.path.write_text(json.dumps(document))
            with self.assertRaisesRegex(requirements.SpecError, text):
                requirements.load_spec(self.path)


class SloshTests(unittest.TestCase):
    def test_smooth_motion_stays_below_a_hard_jerk(self) -> None:
        dt = 0.1
        smooth = [[100.0 + 50.0 * t / 40, 0.0] for t in range(41)]
        jerky = [[100.0 + (150.0 if t > 20 else 0.0), 0.0] for t in range(41)]
        gentle = metrics.slosh_metrics(smooth, dt, limit=0.2)
        harsh = metrics.slosh_metrics(jerky, dt, limit=0.2)
        self.assertLess(gentle["slosh_peak_angle"], harsh["slosh_peak_angle"])
        self.assertIs(gentle["slosh_spill"], False)
        self.assertIs(harsh["slosh_spill"], True)

    def test_too_short_or_bad_dt_gives_nothing(self) -> None:
        self.assertEqual(metrics.slosh_metrics([[0.0, 0.0]] * 2, 0.1, limit=0.2), {})
        self.assertEqual(metrics.slosh_metrics([[0.0, 0.0]] * 5, 0.0, limit=0.2), {})


if __name__ == "__main__":
    unittest.main()
