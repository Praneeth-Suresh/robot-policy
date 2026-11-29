"""Regenerate the packaged synthetic fixtures (and, with --pins, the pin file).

Run it from anywhere: `python packs/robomimic/tools/build_fixtures.py`. It replaces
`gsp_lab_robomimic/fixtures/`. The scenario runs are written by the lab's own exporter from a
synthetic run hook, because the simulator cannot run offline; a few are then edited into the
ten cases the conformance kit checks (a dropped signal, changed reset fingerprints, missing
episodes). Every manifest is marked `synthetic`: nothing here is a benchmark.

`--pins` also rewrites `gsp_lab_robomimic/pins.json`; that needs a checkout with the
checkpoints (set GSP_LAB_CHECKOUT) and the `robomimic` extra for the Robosuite version.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK_ROOT))

from gsp_lab_robomimic import checkout, conversion, outcome, pins, recording  # noqa: E402
from gsp_lab_robomimic.adapter import RobomimicTask  # noqa: E402

from guided_streaming_policy.lab import exporter, schema  # noqa: E402
from guided_streaming_policy.lab.tasks.base import (  # noqa: E402
    ConditionSpec,
    PolicyStatus,
    ProbeResult,
    TrialRecord,
    TrialRequest,
)

PACKAGE = PACK_ROOT / "gsp_lab_robomimic"
FIXTURES = PACKAGE / "fixtures"
CONFIGS = PACK_ROOT / "configs"
SEEDS = (0, 1, 2, 3)
STEPS = 20
DECIMALS = 5
SIMULATOR_VERSION = "1.5.2"
PROVENANCE = {"tool_version": "fixture", "git_commit": "fixture",
              "command": "packs/robomimic/tools/build_fixtures.py",
              "created_at": "2026-01-01T00:00:00Z"}
STEG, CCG = "robomimic/steg", "robomimic/ccg"
COLLISION_M = 0.02
OBSTACLE_AT = 5
DEMO_EXIT = 1


class FixtureTask(RobomimicTask):
    """The pack's adapter with the simulator checks answered as if everything were installed."""

    def conditions(self) -> tuple[ConditionSpec, ...]:
        return tuple(ConditionSpec(spec.name, spec.description) for spec in super().conditions())

    def policy_statuses(self) -> tuple[PolicyStatus, ...]:
        return tuple(PolicyStatus(spec, "runnable", None) for spec in self.policies())

    def probe(self) -> ProbeResult:
        return ProbeResult(pins.SIMULATOR_NAME, SIMULATOR_VERSION, {}, {})

    def current_pins(self) -> dict[str, Any]:
        document = schema_pins()
        return dict(document["tasks"]["robomimic"])


def schema_pins() -> dict[str, Any]:
    from guided_streaming_policy.lab import adapters

    return adapters.load_pins(PACKAGE / "pins.json")


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.canonical_json(document), encoding="utf-8")


def _round(values: list[float]) -> list[float]:
    return [round(value, DECIMALS) for value in values]


def start(seed: int) -> list[float]:
    return [-0.05 + 0.01 * seed, -0.10, 1.0]


def goal(seed: int) -> list[float]:
    return [0.12, -0.20 + 0.01 * seed, 0.90]


def path_point(seed: int, index: int, lateral: float) -> list[float]:
    """A straight reach from the start to the goal plus a sideways bump of height `lateral`."""
    fraction = index / (STEPS - 1)
    begin, end = start(seed), goal(seed)
    point = [a + (b - a) * fraction for a, b in zip(begin, end, strict=True)]
    point[1] += lateral * math.sin(math.pi * fraction)
    return point


def obstacle_for(seed: int) -> list[float]:
    point = path_point(seed, OBSTACLE_AT, 0.0)
    point[0] += 0.003
    return _round(point)


def episode_arrays(seed: int, lateral: float) -> dict[str, list[list[float]]]:
    """Object, end-effector and action arrays of one reach, in the dataset's own layout."""
    object_pos = [0.12, -0.20 + 0.01 * seed, 0.86]
    arrays: dict[str, list[list[float]]] = {key: [] for key in
                                           ("object", "eef_pos", "eef_quat", "gripper", "action")}
    for index in range(STEPS):
        eef = path_point(seed, index, lateral)
        after = path_point(seed, min(index + 1, STEPS - 1), lateral)
        relative = [round(a - b, DECIMALS) for a, b in zip(object_pos, eef, strict=True)]
        arrays["object"].append(relative + [0.0, 0.0, 0.0, 1.0] + object_pos + [0.0, 0.0, 0.0, 1.0])
        arrays["eef_pos"].append(_round(eef))
        arrays["eef_quat"].append([0.0, 0.0, 0.0, 1.0])
        arrays["gripper"].append([0.02, -0.02] if index < OBSTACLE_AT * 3 else [0.01, -0.01])
        arrays["action"].append(_round(after) + [0.0, 0.0, 0.1, -1.0 if index < 15 else 1.0])
    return arrays


def synthetic_episode(
    name: str, seed: int, split: str | None, source: str,
) -> schema.Episode:
    arrays = episode_arrays(seed, 0.0)
    episode = conversion.demonstration_episode(
        source_id=name, condition="can", dataset={"name": "synthetic/can", "revision": "fixture-v1",
                                                  "checksum": "fixture"},
        split=split, split_source=source, provenance=dict(PROVENANCE),
        object_state=arrays["object"], eef_pos=arrays["eef_pos"], eef_quat=arrays["eef_quat"],
        gripper_qpos=arrays["gripper"], actions=arrays["action"])
    episode.manifest["synthetic"] = True
    return episode


def write_traces(directory: Path, episodes: list[schema.Episode]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        schema.write_episode(episode, directory)


def corrupt_episodes() -> list[schema.Episode]:
    nan, shape, late = (synthetic_episode(name, seed, "train", "fixture")
                        for name, seed in (("nan", 0), ("shape", 1), ("time", 2)))
    nan.steps[3]["obs"]["eef_pos"] = [float("nan"), 0.0, 1.0]
    shape.steps[2]["action_executed"]["target_pos"] = [0.1, 0.2]
    late.steps[-1]["t"] = late.steps[-2]["t"] - 0.01
    return [nan, shape, late]


def build_demos() -> None:
    source = "native file: mask/train and mask/valid"
    splits = ("train", "train", "valid", "valid")
    write_traces(FIXTURES / "demos/clean", [
        synthetic_episode(f"demo_{seed}", seed, split, source)
        for seed, split in zip(SEEDS, splits, strict=True)])
    write_traces(FIXTURES / "demos/no_split", [
        synthetic_episode(f"demo_{seed}", seed, None, "none") for seed in SEEDS[:3]])
    write_traces(FIXTURES / "demos/corrupt", corrupt_episodes())
    write_traces(FIXTURES / "demos/leakage", [
        synthetic_episode("train", 0, "train", source),
        synthetic_episode("valid", 0, "valid", source)])


def behaviour(policy: str, settings: dict[str, Any]) -> tuple[float, bool]:
    """Sideways bump (m) and whether the reach succeeds, for each synthetic policy variant."""
    if policy == STEG:
        return (0.06, True) if settings["guidance_scale"] == 10.0 else (0.09, True)
    return (0.0, True) if settings["guidance_scale"] == 25.0 else (0.09, False)


def synthetic_trial(request: TrialRequest) -> TrialRecord:
    lateral, succeeds = behaviour(request.policy, request.settings)
    arrays = episode_arrays(request.seed, lateral)
    obstacle = obstacle_for(request.seed)
    segment = recording.Segment(schema.sha256_json(["synthetic reset", request.seed]))
    for index in range(STEPS):
        reward = 1.0 if succeeds and index >= STEPS - 3 else 0.0
        segment.steps.append({
            "step": index, "t": round(index * 0.05, 6),
            "obs": _observation(arrays, index), "reward": reward,
            "info": {"is_success": reward > 0},
            "action_executed": _action(arrays["action"][index]),
        })
    distances = [math.dist(row, obstacle) for row in arrays["eef_pos"]]
    extra = {"guided_collision": min(distances) < COLLISION_M, "unguided_max_reward": 1.0,
             "obstacle_pos": obstacle}
    record = outcome.trial_record(segment, None, extra, outcome.obstacle_geometry(obstacle))
    if succeeds:
        return record
    return TrialRecord(record.steps, record.reset_state_fingerprint, False, False, True,
                       "max_steps", record.native, record.geometry, record.fields_present)


def _observation(arrays: dict[str, list[list[float]]], index: int) -> dict[str, Any]:
    from gsp_lab_robomimic import spaces

    return spaces.observation_record("can", arrays["object"][index], arrays["eef_pos"][index],
                                     arrays["eef_quat"][index], arrays["gripper"][index])


def _action(row: list[float]) -> dict[str, Any]:
    from gsp_lab_robomimic import spaces

    return spaces.action_record(row)


def rewrite_episode(directory: Path, mutate: Callable[[schema.Episode], schema.Episode]) -> None:
    episode = schema.read_episode(directory)
    shutil.rmtree(directory)
    schema.write_episode(mutate(episode), directory.parent)


def mark_fixture(run: Path) -> None:
    """Fix the provenance and flag every episode of a run as synthetic fixture data."""
    def mutate(episode: schema.Episode) -> schema.Episode:
        episode.manifest["provenance"] = dict(PROVENANCE)
        episode.manifest["synthetic"] = True
        return episode

    for directory in schema.list_episode_dirs(run):
        rewrite_episode(directory, mutate)
    manifest = schema.read_run_manifest(run)
    manifest["provenance"], manifest["synthetic"] = dict(PROVENANCE), True
    schema.write_run_manifest(manifest, run)


def drop_signal(run: Path) -> None:
    def mutate(episode: schema.Episode) -> schema.Episode:
        episode.manifest["fields_present"].remove("obs")
        steps = tuple({key: value for key, value in step.items() if key != "obs"}
                      for step in episode.steps)
        return schema.Episode(episode.manifest, steps)

    for directory in schema.list_episode_dirs(run):
        rewrite_episode(directory, mutate)


def change_fingerprints(run: Path, seeds: tuple[int, ...]) -> None:
    def mutate(episode: schema.Episode) -> schema.Episode:
        if episode.manifest["seed"] in seeds:
            episode.manifest["reset_state_fingerprint"] = schema.sha256_json(
                ["different", episode.manifest["seed"]])
        return episode

    for directory in schema.list_episode_dirs(run):
        rewrite_episode(directory, mutate)


def drop_episodes(run: Path, seeds: tuple[int, ...]) -> None:
    manifest = schema.read_run_manifest(run)
    for cell in [cell for cell in manifest["episodes"] if cell["seed"] in seeds]:
        shutil.rmtree(run / cell["episode_id"])
        manifest["episodes"].remove(cell)
    schema.write_run_manifest(manifest, run)


def comparison(
    name: str, candidate: str, overrides: dict[str, Any] | None, intended: list[str],
) -> dict[str, Any]:
    variant: dict[str, Any] = {"policy": candidate}
    if overrides:
        variant["overrides"] = overrides
    return {
        "schema_version": schema.SCHEMA_VERSION, "name": name, "task": "robomimic",
        "simulator_version": SIMULATOR_VERSION,
        "matrix": {"conditions": ["can"], "seeds": list(SEEDS)},
        "variants": {"baseline": {"policy": STEG}, "candidate": variant},
        "intended_differences": intended,
    }


def build_scenario(
    task: FixtureTask, name: str, candidate: str, overrides: dict[str, Any] | None,
    intended: list[str], edit: Callable[[Path], None] | None = None,
) -> None:
    directory = FIXTURES / "scenarios" / name
    config = directory / "comparison.json"
    write_json(config, comparison(name, candidate, overrides, intended))
    shutil.copyfile(CONFIGS / "gate_obstacle.json", directory / "gate.json")
    for variant in ("baseline", "candidate"):
        exporter.export_variant(task, config, variant, directory / variant,
                                command=PROVENANCE["command"], created_at=PROVENANCE["created_at"],
                                runner=synthetic_trial, log=lambda _message: None)
        mark_fixture(directory / variant)
    if edit is not None:
        edit(directory / "candidate")


def build_scenarios() -> None:
    task = FixtureTask()
    quieter = {"guidance_scale": 5.0}
    build_scenario(task, "seeded_regression", CCG, None, ["policy"])
    build_scenario(task, "two_valid_trajectories", STEG, quieter, ["overrides.guidance_scale"])
    build_scenario(task, "missing_signal", STEG, quieter, ["overrides.guidance_scale"], drop_signal)
    build_scenario(task, "mismatched_reset", STEG, quieter, ["overrides.guidance_scale"],
                   lambda run: change_fingerprints(run, (1, 2)))
    build_scenario(task, "truncated", CCG, {"guidance_scale": 0.0},
                   ["policy", "overrides.guidance_scale"])
    build_scenario(task, "missing_pairs", STEG, quieter, ["overrides.guidance_scale"],
                   lambda run: drop_episodes(run, (2, 3)))


def scenario_case(
    name: str, gate_exit: int, coverage: tuple[int, int, int], success: str, separation: str,
) -> dict[str, Any]:
    done, incompatible, missing = coverage
    return {"path": f"scenarios/{name}", "compare_exit": 0, "gate_exit": gate_exit,
            "coverage": {"completed": done, "incompatible": incompatible, "missing": missing},
            "rules": {"success_not_worse": success, "separation_proxy": separation}}


def cases_document() -> dict[str, Any]:
    """The expected result of each case, declared here and checked by the conformance kit."""
    cases: dict[str, Any] = {
        "clean": {"path": "demos/clean", "doctor_exit": 0, "doctor_checks": []},
        "no_split": {"path": "demos/no_split", "doctor_exit": 0,
                     "doctor_checks": ["split.not_checked"]},
        "corrupt": {"path": "demos/corrupt", "doctor_exit": 1, "doctor_checks": [
            "shape.mismatch", "time.non_monotonic", "value.non_finite"]},
        "leakage": {"path": "demos/leakage", "doctor_exit": 1, "doctor_checks": ["split.leakage"]},
        "seeded_regression": scenario_case("seeded_regression", 1, (4, 0, 0), "pass", "fail"),
        "two_valid_trajectories": scenario_case("two_valid_trajectories", 0, (4, 0, 0),
                                                "pass", "pass"),
        "missing_signal": scenario_case("missing_signal", 2, (4, 0, 0), "pass", "unknown"),
        "mismatched_reset": scenario_case("mismatched_reset", 2, (2, 2, 0), "pass", "pass"),
        "truncated": scenario_case("truncated", 1, (4, 0, 0), "fail", "pass"),
        "missing_pairs": scenario_case("missing_pairs", 2, (2, 0, 2), "pass", "pass"),
    }
    return {"schema_version": schema.SCHEMA_VERSION, "demo_exit": DEMO_EXIT, "cases": cases}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", action="store_true", help="also rewrite pins.json")
    arguments = parser.parse_args(argv)
    if arguments.pins:
        document = pins.pin_file_document(checkout.resolve_checkout())
        write_json(PACKAGE / "pins.json", document)
    shutil.rmtree(FIXTURES, ignore_errors=True)
    build_demos()
    build_scenarios()
    write_json(FIXTURES / "cases.json", cases_document())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
