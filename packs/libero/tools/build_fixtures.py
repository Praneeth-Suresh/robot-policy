"""Build artificial contract fixtures; never load LIBERO, a VLA, or real demonstrations."""

import copy
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsp_lab_libero.adapter import LiberoTask  # noqa: E402
from guided_streaming_policy.lab import adapters, exporter, schema  # noqa: E402
from guided_streaming_policy.lab.tasks.base import PolicyStatus, ProbeResult, TrialRecord  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "gsp_lab_libero"
FIXTURES = ROOT / "fixtures"
PROVENANCE = {
    "tool_version": "fixture",
    "git_commit": "fixture",
    "command": "build_fixtures.py",
    "created_at": "2026-01-01T00:00:00Z",
}
GATE = {
    "schema_version": "0.1",
    "name": "synthetic_contract_gate",
    "min_completed_pairs": 2,
    "max_missing_pairs": 0,
    "max_incompatible_pairs": 0,
    "rules": [
        {
            "id": "success",
            "metric": "native_success_rate",
            "compare": "candidate_minus_baseline",
            "units": "fraction",
            "threshold": -0.1,
            "required": True,
        },
        {
            "id": "requirement",
            "metric": "episode_metric",
            "name": "fixture_violation",
            "aggregate": "rate",
            "direction": "max",
            "units": "fraction",
            "threshold": 0.0,
            "min_coverage": 1.0,
            "required": True,
        },
    ],
}


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.canonical_json(document))


class FixtureTask(LiberoTask):
    def policy_statuses(self):
        return tuple(PolicyStatus(spec, "runnable", None) for spec in self.policies())

    def probe(self):
        return ProbeResult("hf-libero", "0.1.6", {}, {})

    def pins_path(self):
        return ROOT / "pins.json"

    def current_pins(self):
        return json.loads(self.pins_path().read_text())["tasks"]["libero"]


def trial(request):
    state = [float(request.seed) / 10] + [0.0] * 7
    steps = tuple(
        {
            "step": n,
            "t": n * 0.05,
            "obs": {"state": state},
            "action_executed": {"command": [0.0] * 7},
            "reward": 1.0,
        }
        for n in range(4)
    )
    fail = request.settings["max_steps"] == 1
    return TrialRecord(
        steps,
        schema.sha256_json(["synthetic", request.seed]),
        not fail,
        not fail,
        fail,
        "max_steps" if fail else "native_success",
        {"fixture_violation": request.policy == "libero/pi05"},
        None,
        ("obs", "action_executed", "reward", "reset_state_fingerprint"),
    )


def demo(name, seed, split):
    task = FixtureTask()
    manifest = {
        "schema_version": "0.1",
        "kind": "demonstration",
        "synthetic": True,
        "episode_id": name,
        "source_episode_id": f"source-{seed}",
        "task": "libero",
        "dataset": {
            "name": "synthetic-contract-fixture",
            "revision": "fixture",
            "checksum": "fixture",
        },
        "split": split,
        "split_source": "fixture" if split else "none",
        "timebase": task.timebase(),
        "observation_schema": task.observation_schema(),
        "action_schema": task.action_schema(),
        "fields_present": ["obs", "action_executed"],
        "provenance": PROVENANCE,
    }
    request = type(
        "Request", (), {"seed": seed, "policy": "libero/pi0", "settings": {"max_steps": 220}}
    )()
    return schema.Episode(manifest, copy.deepcopy(trial(request).steps))


def build():
    if FIXTURES.exists():
        shutil.rmtree(FIXTURES)
    task = LiberoTask()
    pins = task.current_pins()
    for spec in task.policies():
        pins["policies"][spec.name]["checkpoints"] = {p: None for p in spec.checkpoints}
    pins["simulator"]["version"] = "0.1.6"
    write(ROOT / "pins.json", {"schema_version": "0.1", "tasks": {"libero": pins}})
    cases = {}
    for case in ("clean", "no_split", "corrupt", "leakage"):
        episodes = [
            demo("first", 0, None if case == "no_split" else "train"),
            demo("second", 0 if case == "leakage" else 1, None if case == "no_split" else "valid"),
        ]
        checks = []
        if case == "corrupt":
            episodes[0].steps[0]["obs"]["state"] = [float("nan")] * 8
            episodes[0].steps[1]["action_executed"]["command"] = []
            episodes[0].steps[-1]["t"] = episodes[0].steps[-2]["t"] - 0.01
            checks = ["shape.mismatch", "time.non_monotonic", "value.non_finite"]
        elif case == "leakage":
            checks = ["split.leakage"]
        elif case == "no_split":
            checks = ["split.not_checked"]
        for episode in episodes:
            schema.write_episode(episode, FIXTURES / "demos" / case)
        cases[case] = {
            "path": f"demos/{case}",
            "doctor_exit": int(case in ("corrupt", "leakage")),
            "doctor_checks": checks,
        }
    for case in (
        "seeded_regression",
        "two_valid_trajectories",
        "missing_signal",
        "mismatched_reset",
        "truncated",
        "missing_pairs",
    ):
        directory = FIXTURES / "scenarios" / case
        config = {
            "schema_version": "0.1",
            "name": case,
            "task": "libero",
            "simulator_version": "0.1.6",
            "matrix": {"conditions": ["libero_spatial_0"], "seeds": [0, 1, 2, 3]},
            "variants": {
                "baseline": {"policy": "libero/pi0"},
                "candidate": {
                    "policy": "libero/pi05" if case == "seeded_regression" else "libero/pi0",
                    "overrides": {"max_steps": 1 if case == "truncated" else 220},
                },
            },
            "intended_differences": ["policy", "overrides.max_steps"],
        }
        write(directory / "comparison.json", config)
        write(directory / "gate.json", GATE)
        for variant in ("baseline", "candidate"):
            run = directory / variant
            exporter.export_variant(
                FixtureTask(),
                directory / "comparison.json",
                variant,
                run,
                command="synthetic-fixture",
                created_at=PROVENANCE["created_at"],
                runner=trial,
            )
            for path in schema.list_episode_dirs(run):
                episode = schema.read_episode(path)
                episode.manifest.update(synthetic=True, provenance=PROVENANCE)
                if variant == "candidate":
                    if case == "missing_signal":
                        episode.manifest["outcome"]["native"].pop("fixture_violation")
                    if case == "mismatched_reset" and episode.manifest["seed"] in (2, 3):
                        episode.manifest["reset_state_fingerprint"] = "synthetic-changed"
                for file in path.iterdir():
                    file.unlink()
                path.rmdir()
                schema.write_episode(episode, run)
            manifest = schema.read_run_manifest(run)
            manifest.update(synthetic=True, provenance=PROVENANCE)
            if variant == "candidate" and case == "missing_pairs":
                for cell in list(manifest["episodes"])[2:]:
                    shutil.rmtree(run / cell["episode_id"])
                    manifest["episodes"].remove(cell)
            schema.write_run_manifest(manifest, run)
        coverage = {
            "completed": 2 if case in ("mismatched_reset", "missing_pairs") else 4,
            "incompatible": 2 if case == "mismatched_reset" else 0,
            "missing": 2 if case == "missing_pairs" else 0,
        }
        cases[case] = {
            "path": f"scenarios/{case}",
            "compare_exit": 0,
            "gate_exit": 2
            if case in ("missing_signal", "mismatched_reset", "missing_pairs")
            else int(case in ("seeded_regression", "truncated")),
            "coverage": coverage,
            "rules": {
                "success": "fail" if case == "truncated" else "pass",
                "requirement": "fail"
                if case == "seeded_regression"
                else "unknown"
                if case == "missing_signal"
                else "pass",
            },
        }
    write(FIXTURES / "cases.json", {"schema_version": "0.1", "demo_exit": 1, "cases": cases})


if __name__ == "__main__":
    build()
