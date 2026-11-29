# Robomimic as the first plugin pack (branch `feature/robomimic-pack`)

**Status of the simulator work: verified in simulation, with a caveat.** The pipeline (run, doctor, compare, gate, report, replay) ran against the real simulator for `robomimic/si` on `can`. No policy reaches the task goal on this machine (0 of 3 for both variants), because the runner's own control-mode replay fails on modern MuJoCo. CCG and STEG recordings with an obstacle could not be run for real: the unguided pass of every screened seed (`can`, 1 to 12) fails, and the runners skip such seeds. They are covered by synthetic fixtures and unit tests. `lift` has no published checkpoint.

## What I could not do or did differently
- **"Not-ready status" in `gsp lab tasks list`.** The core's status describes the pack (loads, matches the contract, ships pins and fixtures), so the pack is `ready` without the extra. Simulator availability is per policy: `gsp lab policies --task robomimic` shows all three `unavailable` with reasons. Not changed (it would be a core change).
- **Partial availability is hidden by `gsp lab policies`.** It prints a reason only for `unavailable` policies. The one-line contract change is proposed in `docs/lab/decisions.md` and not made. A condition without its checkpoint is refused by `gsp lab run` with exit 2 and the file named, and shows in `tasks list --verbose`.
- **Lab core:** `git diff 52db2dd -- guided_streaming_policy/lab Robomimic Push-T` is empty. No contract change.
- **Found on the way:** Robosuite 1.5.2 ignores the global seed the runners set, so the same seed gave different start states. The hook reseeds the simulator's own generator (documented in `docs/lab/robomimic.md` section 2 and decisions). The environment never ends an episode on success, so `truncated` means "cap reached without success".
- **Observation schema** is one fixed schema per pack, so `object_to_eef_quat` (Can and Square only) is not recorded.
- The report prints metre-scale distances with two decimals (`candidate=0.00 ... threshold=0.02 m`). Core formatting, not changed.
- Test changes: `tests/lab` now hides installed packs and uses the pack name `probe_rail` (A1); `test_docs.py` lists `robomimic.md`; `test_cli_tasks.py` expects version 0.2.0. No assertion was weakened.
- Push-T goldens and README command tests pass unchanged (the README's `tasks list` rows show 0.2.0).

## Files changed outside `packs/` and `docs/`
`.beryl/agent/architecture.md`, `.beryl/agent/testing-policy.md`, `.github/workflows/lab.yml` (new job `robomimic-pack`, ruff scope), `README.md`, `pyproject.toml` (numcodecs pin, version 0.2.0, mypy and vulture scope), `uv.lock` (numcodecs 0.16.6 fork removed, own version), `tests/lab/{__init__,isolation,packs,test_cli_tasks,test_docs,test_readme,test_report,test_toy_task_contract}.py`, `tests/lab/isolation_site/sitecustomize.py`, `tests/test_robomimic_pack.py`.

## Wheel sizes
- `guided_streaming_policy-0.2.0-py3-none-any.whl`: 272,466 bytes (0.1.0 at `52db2dd`: 270,704)
- `gsp_lab_robomimic-0.2.0-py3-none-any.whl`: 185,940 bytes

## Acceptance output
- `ruff check guided_streaming_policy/lab tests/lab packs/robomimic`: all checks passed. `mypy`: no issues in 39 files. `vulture`: clean. `python -m unittest discover -s tests`: 390 tests OK (17 skipped: Lift, h5py-free CI, optional assets).
- With a scaffolded `rail` pack installed (`gsp-lab-rail 0.1.0` in `gsp lab tasks list`), the same run passes.
- Clean venv, `pip install .` and `pip install ./packs/robomimic`: `tasks list` shows `robomimic ... ready 3 can, square, lift`; `tasks check robomimic`: 16 passed, 0 failed, 1 skipped (`reset_fingerprint: no runnable policy`, reason named); `demo --task robomimic` exits 1 as declared. In `.venv-robomimic`, `tasks check` gives 17 passed, including `reset_fingerprint` on the real simulator.
- `numcodecs<0.16` resolved; only the numcodecs entries of `uv.lock` changed.

## Release notes (draft)
**0.2.0**
- Task packs: Robomimic (`packs/robomimic`, distribution `gsp-lab-robomimic`) with conditions `can`, `square`, `lift` and policies `robomimic/si`, `robomimic/ccg`, `robomimic/steg`. Install: `pip install ./packs/robomimic`; simulator: the `robomimic` extra and `GSP_LAB_CHECKOUT`.
- Verified in simulation: demonstration reader on all three published files (180 train and 20 valid, from the file's own masks), run hook and reset fingerprints, compare, gate and report for `robomimic/si` on `can`. Task success is 0 on this machine.
- Fixture only: CCG and STEG obstacle recording and the separation rule, all ten fixture cases, `lift`.
- Contract version 1 is unchanged and stays unchanged within 0.2.x.
- Fixes: tests no longer depend on installed packs; `numcodecs<0.16` pinned for Push-T.
- Not published: no tag, no release.
