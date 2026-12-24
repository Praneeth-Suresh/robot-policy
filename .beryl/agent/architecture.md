# Architecture

## Bounded Contexts

| Context | Owns | Does Not Own | Public Entry Point |
| --- | --- | --- | --- |
| Reusable policy core | Sequence windows, normalization, interpolation, flow-policy building blocks, CAR guidance | Dataset-specific loading, benchmark rendering, experiment orchestration | `guided_streaming_policy/core/` |
| Experiment adapters | Dataset loading, model construction, training and inference procedures for one benchmark | General-purpose policy abstractions | `Push-T/`, `Robomimic/` |
| CLI and configuration | Discoverable commands, task validation, environment checks, command dispatch | Core model behavior and benchmark internals | `guided_streaming_policy/cli.py` |
| Policy Trace Lab | Versioned episode traces, Dataset Doctor, paired comparison, rollout gate, offline replay report, task-adapter contract, reference-policy registry and pins | Simulator physics, training, policy math | `guided_streaming_policy/lab/` (`gsp lab`), plus task packs in `packs/<name>/` |
| Verification | Unit tests, compile checks, and deterministic Beryl checks | Experiment results and external simulator behavior | `tests/`, `.beryl/scripts/check.sh` |

## Boundary Rules

1. Shared behavior belongs in `guided_streaming_policy/core/`; benchmark code
   may depend on it, but core code must not import benchmark scripts.
2. Benchmark-specific dataset, simulator, and rendering dependencies stay in
   their benchmark directories.
3. CLI commands are thin adapters over existing experiment entry points; do
   not duplicate training or inference logic in the dispatcher.
4. Datasets, checkpoints, simulator binaries, and generated results are
   external or ignored artifacts, never package source.
5. Preserve comparable seeds, checkpoints, normalization statistics, and
   evaluation settings when comparing methods.
6. Treat simulator physics, control frequency, action convention, observation
   timing, and data preprocessing as part of the experiment contract.
7. Keep deployment concerns such as timestamped observations, scheduled future
   actions, and inference latency at the policy/environment boundary; do not
   hide them inside reusable mathematical primitives.

8. The lab (`guided_streaming_policy/lab/`) may import research code only inside
   `lab/tasks/<task>/`; research code never imports the lab. Core lab modules
   use only the standard library and contain no task names. Import edges between
   lab modules are fixed by `tests/lab/test_architecture.py`; a new task is one
   folder under `lab/tasks/` plus one registry line. `lab/metrics.py` is a
   dependency-free leaf that task packs may import; `lab/episode_rules.py`
   scores `episode_metric` gate rules from `outcome.native`;
   `lab/requirements.py` freezes and compiles requirement-pack specs.
   `lab/video.py` owns optional silent RGB encoding and composition; task
   adapters own simulator capture at control boundaries and report video media
   alongside the matching trace.

## Public Interfaces

- `guided_streaming_policy/core/` exports reusable policy and guidance
  components.
- `guided_streaming_policy/cli.py` backs the installed `gsp` command.
- Each benchmark script remains responsible for its own data and simulator
  contract.

## Simulator And Control Contracts

Push-T runs physics at `sim_hz = 100` and policy control at `control_hz = 10`,
so each action is applied over 10 physics substeps. Actions are target
positions tracked by a PD controller with the current documented gains
(`k_p = 100`, `k_v = 20`). Changes to timestep, substeps, damping, controller
gains, or control frequency are experiment changes and must be recorded.

Robomimic uses modern Robosuite with the official MuJoCo Python bindings. Its
environment setup owns headless rendering, control-mode resolution, seeded
state caching, action sanitization, and conversion of simulator failures into
terminated episodes. Delta versus absolute OSC action mode must be established
from metadata/statistics or explicit replay calibration, not guessed from a
policy output shape. Robosuite 1.5 composite OSC mode belongs to the right arm
controller configuration and uses `input_type`; replay calibration copies
metadata for each mode and applies the selected mode to the live controller.

## Evaluation Contract

Demo replay is the first environment check: initialize from the recorded state,
replay recorded actions, and compare the resulting trajectory and success. A
large replay mismatch indicates an environment, state, action-convention, or
physics problem rather than a policy problem. Evaluation should then measure
per-episode outcomes, collisions, wall time, inference latency, and uncertainty
across seeds; generated videos and CSVs remain ignored artifacts.

## Design Concept

Keep research primitives task-agnostic and make benchmark integrations thin.
The CLI provides a stable, discoverable experiment surface while the legacy
benchmark scripts retain ownership of simulator-specific details.

## Decision Record

- 2026-12-24: Keep RGB capture in benchmark adapters and silent encoding/composition in the lab video boundary; media reference the same episode as the telemetry.
- 2026-12-24: Apply Robosuite 1.5 OSC control mode to the nested arm controller, using `input_type`, so demo replay calibration and live inference use the intended action convention.
- 2026-12-24: Evaluate Robomimic obstacle-guided trials even when their unguided pass fails, while recording that outcome and retaining the minimum trajectory requirement.

- 2026-12-22: LIBERO VLA adapters ship in the optional `packs/libero` task pack,
  with upstream model-specific backends and externally frozen checkpoint manifests.
  Push-T steering uses the custom trial interface; ITPS PR and DynaGuide are
  explicit methods, with hashed external interaction/dynamics artifacts. The
  reusable guidance objective lives in core and sampler hooks default to disabled.

- 2026-12-22: Slurm submission belongs at the root CLI boundary in
  `guided_streaming_policy/slurm.py`. Profiles configure local or SSH submission;
  worker commands retain the ordinary task, trace and pin contracts. Cluster
  provisioning, asset synchronization and authentication remain external.

- 2026-10-31: Use `gsp` as the documented experiment surface, because it
  centralizes environment checks and keeps benchmark commands discoverable.
- 2026-10-31: Keep Push-T and robomimic artifacts outside version control,
  because datasets, checkpoints, and rendered results are large external
  inputs or generated outputs.
- 2026-10-31: Install Beryl with agent-core, tool-shims, and checks only,
  because hooks, CI, driver workflows, and frontend skills are not needed for
  this research workspace.
- 2026-11-04: Use UV with a committed lockfile as the primary Python
  environment workflow, while retaining the Conda file as a documented
  fallback. Keep Robomimic in a separate UV environment because its simulator
  and rendering dependencies should not constrain future simulator environments.
- 2026-11-04: Replace the legacy Robosuite 1.3 / MuJoCo 2.1 integration with
  Robosuite 1.5.2, MuJoCo 3.4, and the current Robomimic source. Existing
  datasets and checkpoints require replay validation because simulator
  trajectories are not guaranteed to be numerically identical.

- 2026-11-26: Add Policy Trace Lab as `gsp lab`, because paired, gated,
  replayable evaluation needs one trace contract shared by data checks,
  comparison and replay. Reference policies are wrapped, never edited; the
  exporter records runs by proxying the runner's module-global `env`.
- 2026-11-26: Lab configs are JSON and the default install gains no dependency,
  because the standard library has no YAML parser. Dev tools (`ruff`, `mypy`,
  `vulture`, `jsonschema`) live in the optional `dev` extra.

## Pressure Points

- robomimic depends on modern MuJoCo, OSMesa, and Linux-specific runtime
  behavior; Windows validation is limited to source-level checks.
- Reproducibility depends on matching dataset versions, normalization stats,
  seeds, checkpoints, and guidance settings.
- Benchmark scripts vary in maturity; new reusable code should be tested
  before being exposed through the CLI.
- Simulation-to-sim and simulation-to-real gaps are expected pressure points:
  recorded actions may not reproduce trajectories exactly, and real hardware
  adds observation age, camera/proprioception skew, and inference scheduling.

- Robomimic inference caches dataset normalization statistics beside the dataset; training retains the full dataset loader. Cache identity includes dataset metadata and preprocessing version.

- 2026-12-24: Robomimic's `can_hard` and `square_hard` are seeded physical-scene variants of the original tasks; they reuse the original policy assets, keep original task names selectable, and record physical contacts separately from virtual guidance obstacles.
