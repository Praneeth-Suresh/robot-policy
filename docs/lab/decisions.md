# Decisions

Assumptions, alternatives considered, the brand rationale and the removal manifest for Policy Trace Lab. Newest decisions of a section are at the bottom.

## Validation run choice (recorded before the run)

Recorded before any candidate result was inspected, together with the committed configs `lab/comparisons/pusht_guidance_v1.json` and `lab/gates/pusht_v1.json`.

| Item | Choice | Reason |
| --- | --- | --- |
| Baseline | `pusht/dp` with its registered defaults (`guidance_scale` 2.0) | The diffusion policy with inference-time guidance is the repository's closest match to a standard diffusion-policy baseline. |
| Candidate | `pusht/dp` with `guidance_scale` set to 0.0 | One declared difference, no code change: guidance off. It tests whether the declared rule notices the loss of guidance. |
| Condition | `static` (obstacle at normalized `[-0.3, -0.5]`) | The only condition in this release. |
| Seeds | 0, 1, 2, 3, 4 | Explicit list. About 275 s per dp trial on this CPU (measured: seed 0, `Push-T/run_trial.py`), so 10 trials are about 46 minutes. |
| Gate | `success_not_worse` with threshold -0.1; `separation_proxy` threshold 30.72 px, tolerance 0, minimum coverage 0.95; 5 completed pairs required, no missing or incompatible pairs allowed | 30.72 px is the runners' own collision distance (`2 * 0.06 * 256`). The success tolerance of one tenth is set once here and not tuned after seeing results. |
| One-seed export of every policy | seed 0, `static`, default settings, one comparison config per policy (see `reproducibility.md`) | Section 7.2 of the build prompt. |

The verdict is whatever the declared rule produces. Nothing is tuned afterwards.

## Design decisions

| Topic | Decision | Alternatives considered |
| --- | --- | --- |
| Config format | JSON, not YAML | PyYAML would add a runtime dependency to the default install. The standard library has no YAML parser. |
| Package layout | `guided_streaming_policy/lab/` (path A) | A sibling package: a second install surface. |
| `schema` module | A package (`schema/{traces,jsonschemas,config,results}`) | One file: it passed the 400-line limit once the config and result schemas were added. |
| Import rules | The build prompt's table, with these amendments: every core module may import `tasks.base` (the contract); `exporter` and `tasks/<task>` may import `adapters`; only `cli` and `tasks.registry` refer to a task package | `exporter` needs the shared config resolution in `adapters`; a second copy would duplicate logic. |
| How runs are recorded | The exporter replaces the module-global `env` of the runner with a recording proxy and calls the unchanged runner. The third episode of each call (the guided one) is kept | Editing the runners would change research code and risk the reference policies. Cost: each call also runs two episodes that are discarded. |
| Step convention | Step `i` holds the observation before action `i`, the executed action target, and the reward returned by that step | Recording the final observation needs a step without an action. |
| `truncated` | True when the runner's 250-step cap ended the trial without environment termination | The environment returns `terminated == truncated`, so copying it would carry no information. |
| Separation proxy | Minimum distance between a recorded position signal named in the gate rule and the obstacle centre, in simulator pixels. The committed gate uses the executed action target; a supplementary gate uses `obs.agent_pos`. The runners' own `guided_min_dist` is measured on the action target for `naive`, `ccg`, `steg` and on the agent position for `dp`, `flow`; the lab reproduces each exactly (see `real-run.md`) | The obstacle is a point in normalized action space and is not in the physics, so there is no contact to measure. It is called a proxy everywhere. The first reading of the runners covered only `inference_naive.py`; the real run exposed the difference for `dp` and `flow`. The pre-declared gate was kept as the primary result, and the supplementary gate was declared after seeing it. |
| Native success | Copied from the runner (`guided_success`) and never recomputed. A crashed trial counts as not successful in rates and is listed as `crashed` | Dropping crashed trials would hide failures. |
| Pair with no reset fingerprint | `incompatible` ("reset state not recorded") | Treating a missing fingerprint as a match would make the check unverifiable. |
| Gate evidence | The separation rule is judged on candidate episodes; baseline values are reported but do not affect the verdict. A rule with both a failing and an unknown episode is `fail`. Exit 2 (blocked) is checked before exit 1 | Judging both sides would blame the candidate for baseline behaviour. |
| Integrity | `compare.json` stores sha256 of every episode's `manifest.json` and `steps.jsonl`; the gate refuses traces that changed after the comparison | A self-contained compare file would duplicate all traces. |
| Optional schema fields | `geometry`, `synthetic`, `outcome.native`, `outcome.detail` | Needed by the separation check, the report and the real-run cross-check. They are additive and optional; `schema_version` stays `0.1` because the schema had not been published. |
| Checkpoint identity | `checkpoint_sha256` in a manifest is the sha256 of the sorted `{path: sha256}` map of the policy's checkpoint files, taken from `guided_streaming_policy/lab/tasks/pusht/pins.json` | A policy can use two checkpoint files (`pusht/ccg`). |
| Report assets | `lab/assets/` holds byte copies of three brand SVGs; a test checks they equal `docs/brand/` | Reading `docs/brand/` at run time would break pip installs. |
| Dev tools | `ruff`, `mypy` (strict, `lab` package only), `vulture`, `jsonschema`, in an optional `dev` extra | The repository had none. They are not installed by default. |
| CI | One new workflow, `.github/workflows/lab.yml`; the repository had no CI | No existing check changed. |
| Tracking | The session task list tracked T1 to T15. Beryl has no task tracker (`hierarchy.md` is only for initial builds); only durable decisions go in `.beryl/agent/` files | Adding a progress file would break the Beryl rule against progress notes in canonical files. |
| `NOTICE` | Left unchanged. The build prompt asks to cite each paper in `NOTICE` and also never to change it; the stricter rule wins. Papers are cited in the README ("Play with the reference policies" and attribution) and in the policy registry | Appending to `NOTICE` would change a legal file. |
| Task order | The brand kit (T12) was built before the report (T9) | The report takes its colours from `tokens.json`. |

## Brand rationale

Design skill: `frontend-design` from <https://github.com/anthropics/skills> (Apache-2.0), fetched from the upstream repository for this work because none was installed. Its process was followed: a plan with palette, type, layout and principles, then a review against the common templated defaults, then the build, then screenshots and critique.

- Idea: traceability. Two lines share a path and split at a red ring: the point where a paired run goes wrong. The same device is the mark, the banner, the pipeline diagram and the cursor in the replay plots.
- Palette: cool trace-paper grey, deep ink navy, blue for baseline, purple for candidate, and green, red and slate for pass, fail and unknown. It avoids the cream-and-terracotta and black-and-acid-green defaults the skill warns about. Every text pair is checked for WCAG AA.
- Type: system stacks only, so reports work offline. A serif display face for headings and a sans body, clearly distinct.
- Wordmark: drawn as strokes, so it does not depend on a font. The dot of the "i" is the marker.
- Limits: the text inside `pipeline*.svg` uses system fonts and can differ between platforms. The 1280 x 640 social preview was rendered with Chrome from the banner and system text.

## Pluggable simulators (follow-up release)

| Topic | Decision | Alternatives considered |
| --- | --- | --- |
| Contract version | `CONTRACT_VERSION = 1` in `tasks/base.py`; a pack declares `contract_version`; the registry refuses a different number and names both | Feature detection: it hides which side is out of date. |
| Conditions | `ConditionSpec(name, description, runnable=True)`. Push-T declares `static` (runnable) and `dynamic` (declared, `runnable=False`: it runs through the research scripts only) | The prompt lists both conditions for Push-T, but the run hook records only the static runners. Declaring `dynamic` as runnable would record a crashed trial per cell; the third field makes `gsp lab run` refuse it with the reason. This is the one addition to the specified `ConditionSpec(name, description)`. |
| Discovery | Entry-point group `gsp_lab.tasks`, read from package metadata (`importlib.metadata.distributions()`, so it works on Python 3.10). Push-T registers the same way in `pyproject.toml`. A doubly claimed name is a per-name error, not a global one | A hard-coded dictionary: it cannot be extended from outside. `entry_points()` alone: its distribution lookup arrives only in 3.11. |
| `tasks list` status | `ready` means the pack loads, its contract matches, and it ships its pin file and `cases.json`. `missing assets: ...` and `broken: ...` otherwise. Simulator packages and checkpoints are per policy (`gsp lab policies`) | Counting checkpoints in the status would show `pusht` as not ready in any plain `pip install`, which the acceptance run requires to be `ready`. |
| Packaged data | Push-T fixtures and `pins.json` moved into `guided_streaming_policy/lab/tasks/pusht/` as package data and are found with `importlib.resources`. The goldens stay in `tests/fixtures/lab/golden/` | Keeping them in `tests/`: the demo then needs a source checkout. |
| Fixture declarations | Each pack ships `fixtures/cases.json`: the expected Doctor, compare and gate result of the ten cases, and the demo exit code. `FixtureSet` gained `root` | Hard-coding expectations in the kit: they differ per pack. |
| Conformance kit | `lab/testing.py`, standard library only. Checks that need a fresh interpreter (`no_heavy_imports`, `offline_demo`) run it in a subprocess, and the demo check registers the pack with `registry.register` in that child | Importing `cli` in the kit: the kit may not depend on `cli`. |
| Scaffold | Text templates in `lab/scaffold/`. `tasks new` writes them with `string.Template`, then runs the pack's own `tools/build_fixtures.py`, which builds the scenario runs with the real simulator and the lab's exporter and edits a few into the ten cases | Committing generated fixtures into the templates: they could drift from the simulator. |
| Rail pack dependency | `guided-streaming-policy>=0.1`, installed from this repository, not an index | Vendoring the lab: it would fork the contract. |
| Report and one dimension | The scaffold records no `arena.size`: the report's top-down panels need two dimensions. The signal plots work for any dimension | Letting the report draw one-dimensional panels: out of scope. |
| `cli_tasks.py` | The `tasks` group lives in its own module; `gate.py` shed 87 lines of comparison-document validation to `pairing.py` (`comparison_errors`) so neither is near the 400-line limit | Adding to `cli.py` (355 lines) and `gate.py` (399): over the limit. |
| Quality boundary | `ruff`, `mypy` and `vulture` stay strict on `lab` and `tests/lab` only (about 2,250 `ruff` findings elsewhere, in legacy code); stated in `architecture.md` | Gating the whole repository: it would block unrelated work. |
| Reproducibility pages | Not merged: one is the research preservation policy, the other the lab's pins and regeneration commands. They link to each other | Merging: they answer different questions. |
| Not done | No simulator other than Push-T and the sample rail pack. Robomimic stays a later pack | |

## Recorded afterwards (v3 follow-up)

Two facts the v3 pull request (merge `52db2dd`) left unrecorded.

| Item | Value | How it was measured |
| --- | --- | --- |
| Built wheel of `guided-streaming-policy` 0.1.0 at `52db2dd` | `guided_streaming_policy-0.1.0-py3-none-any.whl`, 270,704 bytes (264.4 KiB) | `uv build --wheel` in a clean `git worktree` of `52db2dd` |

Files that the v3 pull request removed, from `git show --stat 07755ca` (`chore: remove approved files and scratch page`):

| Path | Removed size |
| --- | --- |
| `curriculum.md` | 493 lines |
| `p.html` | 1 line |
| `Robomimic/si_can_results/streaming_si_ode.gif` | 17,077,734 bytes |
| `Robomimic/si_can_results/streaming_si_sde.gif` | 17,378,841 bytes |

The same commit also edited `.beryl/agent/project-brief.md` (one line) and this file. All four removals stay in Git history at `6a0b8ad`.

## Robomimic pack (first simulator added through the plugin path)

The pack lives in `packs/robomimic/` and no module of the lab core changed for it. The full inspection, gate and limitations are in [Robomimic task pack](robomimic.md). These are the decisions that touch the plugin contract or the repository layout.

| Topic | Decision | Alternatives considered |
| --- | --- | --- |
| Core changes | None. Every point below was solved inside the pack | Editing the core: the goal of this release is to prove that it is not needed |
| Tests | The pack's tests live in `packs/robomimic/tests` and run on their own (`cd packs/robomimic && python -m unittest discover -s tests`). `tests/test_robomimic_pack.py` loads them into `python -m unittest discover -s tests` with the `load_tests` protocol | Putting them under `tests/lab`: they would travel with the lab, not with the pack |
| Quality gates | `ruff` runs on `packs/robomimic`; `mypy` and `vulture` run on `packs/robomimic/gsp_lab_robomimic` (root `pyproject.toml`). `h5py` has no stubs, so it is an `ignore_missing_imports` override. A pack test enforces the 400-line, 50-line, `__all__`, typed-API and no-heavy-import rules | A separate configuration in the pack: two places to keep equal |
| Dependencies | The default install gains none. The pack's `robomimic` extra is `h5py` plus the lab's own `robomimic` extra, so the simulator pins stay in one place | Copying the pins: they would drift |
| Checkout | `GSP_LAB_CHECKOUT`, then the location of the installed lab (the Push-T way, which works for an editable install only). The Push-T adapter has no documented override | A hard-coded path |
| Observation schema | One fixed schema per pack, because `observation_schema()` takes no condition and the exporter writes it into every manifest. `object` differs between Lift (10) and Can and Square (14), so the common parts are recorded and `object_to_eef_quat` is dropped | Per-condition schemas: they need a contract change (`observation_schema(condition)`), which would bump the contract version |
| Availability per condition | Policy status is per policy and the exporter accepts only `runnable`. The pack makes a condition without its checkpoint `runnable=False` (so `gsp lab run` exits 2 with the file named) and keeps the policy `runnable` while at least one condition can run. `ConditionSpec.runnable` was introduced for conditions without a run hook, and this is a second use | A policy per task (`robomimic/si-can`): it breaks the fixed policy names |
| Proposed contract change, not made | `format_policy_rows` prints a reason only for `unavailable` policies, so a `runnable` Robomimic policy's "not runnable for lift: missing ..." is not shown by `gsp lab policies`. The smallest change is to print `  - <reason>` whenever `reason` is not `None`. No Push-T output changes, because its runnable policies have no reason. It changes core behaviour, so it needs its own review | Hiding the information: it is still in `tasks list --verbose` and in the `run` error |
| `tasks list` status | `ready` for an installed pack without the extra: the status describes the pack, and policy availability is per policy | Counting packages in the status: Push-T would then not be `ready` in a plain install |
| Per-trial worker | The research modules read `TASK` once and keep the environment in a singleton, so each trial runs in a new process | One process per condition: more state to manage for a few seconds saved |
| Reset seeding | The hook reseeds `env.rng` from the cell's seed before each reset (Robosuite 1.5.2 ignores the global numpy seed that the runners set). Found while checking that two runs of one seed give one fingerprint; without it the pair matcher marks every pair incompatible | Leaving the resets random: no comparison would ever be valid. Editing `Robomimic/core/robomimic_env.py`: not allowed |
| Outcome | `terminated` only after a simulation error; `truncated` only for a capped rollout without success; native success is `max(step reward) >= 1.0`. The environment never ends an episode, so `truncated = cap reached` would file every success as a truncated failure in `failure_category` | Copying "reached the cap" from Push-T |
| Process check | Separation on `obs.eef_pos` at 0.02 m for CCG and STEG only, where the runners' own collision rule is the evidence; native success alone for SI | A rule for every policy: it would be `unknown` for SI |
| Seeds | The pack records a seed whose unguided pass fails as crashed with the runners' own skip reason. Comparison seeds are chosen from seeds whose unguided pass succeeds | Silently running another seed |
| Fixtures | Synthetic and flagged so. The scenario runs are written by the lab's own exporter from a synthetic run hook, because the pack cannot run the simulator offline | Real runs as fixtures: they need checkpoints and take minutes |

### Robomimic validation run choice (recorded before the run)

Recorded before any comparison was run, with the committed files `packs/robomimic/configs/comparison_si_noise.json` and `packs/robomimic/configs/gate_native.json`.

| Item | Choice | Reason |
| --- | --- | --- |
| What was screened first | Unguided STEG passes of `can` seeds 1 to 12, and `run_trial.py` itself for SI on `can` and `square`, seeds 0 to 2 | The CCG and STEG runners skip a seed whose unguided pass does not succeed. All twelve passes ended with maximum reward 0.0, and the unmodified `run_trial.py` also ended with 0.0 for SI. The runner's own control-mode replay printed `max_r(True)=0.0 | max_r(False)=0.0`, which is the known "replay may fail on modern MuJoCo" risk. No obstacle policy can produce a valid pair here |
| Baseline | `robomimic/si` with its registered default (`sigma_infer` 0.0, the ODE run of `Robomimic/run_trial.py`) | The policy the runner script runs by default |
| Candidate | `robomimic/si` with `sigma_infer` 0.05 | One declared difference, no code change: the sampling noise the CCG and STEG runners use (`inference_ccg.py:169`) |
| Condition and seeds | `can`; seeds 0, 1, 2 | Explicit list. About 35 s per trial on this CPU |
| Gate | `gate_native.json` | SI has no obstacle, so there is no process check (see section 3 of the pack page) |

The verdict is whatever the declared rule produces. This run checks the recording, pairing, gate and report path in the real simulator; it says nothing about the policies, because none of them reaches the task goal in this environment.

## Removal manifest

Every pre-existing file in the starting commit `6a0b8ad` has one action. The removals proposed in the first release were approved by the maintainer in the v3 follow-up prompt (2026-11-27), which serves as the itemised approval that `AGENTS.md` asks for. They were carried out on the branch `feature/lab-simulator-plugins`, in the commit with the subject `chore: remove approved files and scratch page`.

### Moved, rewritten or changed

| Path | Action | Reason |
| --- | --- | --- |
| `README.md` | rewritten | Policy Trace Lab leads. Kept and moved under "Research workspace": try without downloads, CAR smoke test, setup and assets, run trials, add a new flow policy, development checks. Dropped: the "What is here" intro table (replaced by the new introduction) and the "Research ideas to compare" list (prose with no code or test behind it; git history keeps it). |
| `guided_streaming_policy/cli.py` | changed | Wires the additive `lab` group; existing subcommands and output unchanged. |
| `pyproject.toml` | changed | Adds the `dev` extra, ruff, mypy and vulture settings, and package data for report assets. `dependencies` stays empty. |
| `uv.lock` | changed | Resolves the new `dev` extra; no existing package version changed. |
| `.gitignore` | changed | Adds `out/` (lab outputs). |
| `.beryl/agent/architecture.md`, `ubiquitous-language.md`, `testing-policy.md` | changed | Durable decisions, terms and the new lint, type and dead-code commands, as `AGENTS.md` requires. |
| `tests/fixtures/lab/pusht/**` | moved | To `guided_streaming_policy/lab/tasks/pusht/fixtures/` as package data, so `gsp lab demo` works from a pip install. The goldens stay in `tests/fixtures/lab/golden/`. |
| `lab/pins.json` | moved | To `guided_streaming_policy/lab/tasks/pusht/pins.json` as package data, for the same reason. |
| `lab/tasks/registry.py` | rewritten | Reads the `gsp_lab.tasks` entry-point group instead of a dictionary. |
| `tests/lab/test_toy_task_contract.py` | rewritten | Built on the conformance kit and the scaffolded rail pack. |
| `tests/lab/test_hygiene.py` | changed | The scratch-file pattern test became a root-file allow-list. |
| `docs/lab/adding-a-task.md` | rewritten | Retitled "Adding a simulator"; two routes. |
| `.beryl/agent/project-brief.md` | changed | Drops the `curriculum.md` mention in the documentation row. |

### Removed (approved by the maintainer)

| Path | Action | Reason | What is lost | Where it lives |
| --- | --- | --- | --- | --- |
| `curriculum.md` | remove | A personal study plan. No code, test, command or lab document uses it, so it does not contribute to the lab. | The reading list and build tasks for learning the methods. | Git history (`6a0b8ad`). The paper references the lab needs are in the README and the policy registry. |
| `Robomimic/si_can_results/streaming_si_ode.gif`, `Robomimic/si_can_results/streaming_si_sde.gif` | remove | Generated result files committed by mistake; the repository's own rule is that result directories are gitignored (`.gitignore` ignores `Robomimic/si_*_results/`). Nothing references them. | Two sample GIFs. | Git history. |
| `p.html` | remove | A brand-preview page committed by mistake in `0094789`. It was in no manifest and nothing references it. | A scratch page. | Git history. |

### Kept, with the reason

| Paths | Reason |
| --- | --- |
| `LICENSE`, `NOTICE` | Legal; unchanged. |
| `Push-T/**` (research code, README, `.gitignore`), `guided_streaming_policy/core/**`, `guided_streaming_policy/pusht/**` | The reference policies and the runners the lab wraps. Unchanged. |
| `Robomimic/**` (except the two GIFs), `guided_streaming_policy/robomimic_legacy.py` | Retained research workflow and the next lab task. Unchanged. |
| `guided_streaming_policy/{__init__,__main__,doctor,paths,pusht_legacy}.py`, `environment.yml` | Used by `gsp check-env`, `gsp run` and the documented Conda fallback. |
| `docs/reproducibility.md` | The research reproducibility notes, checked by `tests/test_release_structure.py` and linked from `Push-T/README.md`. The lab's own page is `docs/lab/reproducibility.md`. |
| `tests/test_*.py` (8 files) | Existing tests for code that remains. None deleted or edited. |
| `AGENTS.md`, `CLAUDE.md`, `.codex/`, `.cursor/`, `.github/copilot-instructions.md`, `.beryl/**` (other than the three files above) | Beryl-generated agent control plane; not edited by hand. |
