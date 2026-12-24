# Robomimic task pack

The `robomimic` task pack (`packs/robomimic`, distribution `gsp-lab-robomimic`) brings the Robomimic research scripts into the lab as the first pack added through the plugin path. This page records what the scripts really do, with a source reference for every fact the pack relies on, then the pack's decisions, gate configuration and limitations.

Paths are relative to the repository root. `robomimic/...` and `robosuite/...` paths are inside the installed packages of `.venv-robomimic` (Robomimic commit `d309eae`, Robosuite 1.5.2), because the scripts call into them.

## 1. Inspection

The following inspection describes the original tasks before the pack and hard scene variants were added.

### How a trial runs

| Fact | Source |
| --- | --- |
| `Robomimic/run_trial.py` reads `METHOD`, `TASK`, `COUNT`, `SEED`, `RENDER_GIFS` from the environment, changes directory to `Robomimic/`, exports `TASK` and defaults `MUJOCO_GL` to `osmesa`. | `Robomimic/run_trial.py:6-18` |
| `ccg` and `steg` run their module as `__main__` with `TOTAL_NEEDED=COUNT`. `si` imports `run_si_inference` and, for each seed, seeds `random`, `numpy`, `torch` and `wrapper.seed(seed)` before one call with `sigma_infer=0.0`. | `Robomimic/run_trial.py:19-36` |
| The task is read once, at import: `TASK = os.environ["TASK"]`. Paths, hyper-parameters and the checkpoint name derive from it. One Python process therefore serves one task. | `Robomimic/core/config.py:49-88` |
| The environment is a module-level singleton, built on first use (it replays demonstration 0 twice to choose `control_delta`). | `Robomimic/core/robomimic_env.py:205-243`, `:331-356` |
| Each inference module builds that environment and loads the SI checkpoint at import, and keeps the wrapper in a module global named `wrapper`. | `Robomimic/inference/inference_si.py:11-55`; `inference_ccg.py:14-31`; `inference_steg.py:16-31` |
| `ccg` and `steg` import `ema_si_velocity_net` from `inference_si`, so they also need the SI checkpoint. | `inference_ccg.py:31`; `inference_steg.py:31` |

### Observation space

| Fact | Source |
| --- | --- |
| The policy observation is the concatenation, in this order, of `object`, `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`. | `Robomimic/core/robomimic_env.py:36-41`, `:100-105`; `Robomimic/core/config.py:91-96` |
| Dimensions in the demonstration files: `object` 14 for Can and Square, 10 for Lift; `robot0_eef_pos` 3; `robot0_eef_quat` 4; `robot0_gripper_qpos` 2. So the flat observation has 23 values (Can, Square) or 19 (Lift). | Read from `Robomimic/datasets/*/ph/low_dim_abs.hdf5` (`data/demo_0/obs/*`) |
| Layout of `object` for Lift: `cube_pos` (3), `cube_quat` (4), `gripper_to_cube_pos` (3). | `robosuite/environments/manipulation/lift.py:372-386`; checked against the data (`object[7:10]` equals `cube_pos - eef_pos`) |
| Layout of `object` for Can and Square: `{obj}_to_robot0_eef_pos` (3), `{obj}_to_robot0_eef_quat` (4), `{obj}_pos` (3), `{obj}_quat` (4). | `robosuite/environments/manipulation/pick_place.py:676-685`, `nut_assembly.py:570-580`; the order was read from a live environment's `object-state` |
| Units and frame: metres and unit quaternions in the Robosuite world frame; gripper joint positions in metres. | Robosuite conventions; `control_freq` and positions in `data.attrs["env_args"]` |
| Time base: `control_freq` is 20 Hz, so one control step is 0.05 s. | `data.attrs["env_args"]["env_kwargs"]["control_freq"]` in all three files; `env.env.control_freq == 20` in a live environment |

### Action space

| Fact | Source |
| --- | --- |
| The policy works in a 10-D latent (3 position, 6-D rotation, 1 gripper); the environment receives a 7-D action: absolute end-effector position (3), rotation as an axis-angle vector (3), gripper (1). | `Robomimic/core/config.py:100`; `Robomimic/core/dataset.py:162-190` |
| The demonstration files hold the same 7-D absolute actions (positions near the workspace, z about 0.8 to 1.2 m). | `data/demo_*/actions` shape `(N, 7)`; ranges read from the three files |
| The runners need absolute-action data. `resolve_control_delta` treats first-demonstration `mean(abs(xyz)) < 0.10` as delta data and then replays demonstration 0 to decide. | `Robomimic/core/robomimic_env.py:205-243` |
| The wrapper sanitises every action (`nan_to_num`) and clips to `[-1, 1]` only when `control_delta` is on. | `Robomimic/core/robomimic_env.py:135-153` |

### Native success and rewards

| Fact | Source |
| --- | --- |
| The datasets use sparse rewards (`reward_shaping: false`), so a step reward is 0 or 1 and 1 means the task condition holds. | `data.attrs["env_args"]["env_kwargs"]["reward_shaping"]`; `env.env.reward_shaping` in a live environment |
| `EnvRobosuite.step` returns `(obs, reward, is_done(), info)` and puts the simulator's success dictionary in `info["is_success"]`. | `robomimic/envs/env_robosuite.py:126-142` |
| `is_success()` is the task's own `_check_success()`: Lift is "cube above the table top by 0.04 m", Can is "an object is in the right bin". | `robomimic/envs/env_robosuite.py:401-408`; `robosuite/environments/manipulation/lift.py:433-444`; `pick_place.py:737-759` |
| The runners' own success rule for `ccg` and `steg` is `max(reward) >= 1.0`. `si` prints the maximum reward and counts steps with `reward > 0`. | `inference_ccg.py:321`, `:424`; `inference_steg.py:522`; `inference_si.py:213-222`, `:258` |

The pack copies this rule: native success is `max(step reward) >= 1.0` over the recorded rollout, which is the runners' number. The lab records the simulator's `info["is_success"]["task"]` for every step as a cross-check and never uses it to override the runner's value.

### Termination and truncation

| Fact | Source |
| --- | --- |
| `EnvRobosuite.is_done()` always returns `False`: "Robosuite envs always rollout to fixed horizon". The datasets set `ignore_done: true`. | `robomimic/envs/env_robosuite.py:393-399`; `env_kwargs.ignore_done` |
| The only environment termination is a MuJoCo `SimulationError`: the wrapper then resets, returns reward 0 and `done=True`. | `Robomimic/core/robomimic_env.py:143-149` |
| Every runner loops `while not done and step_idx < max_steps` with `max_steps = 400`. A successful rollout therefore keeps stepping to 400. | `inference_si.py:185-194`; `inference_ccg.py:165-175`; `inference_steg.py:190-208` |

Consequence for the trace: `terminated` is true only after a simulation error. The environment never ends an episode on success, so `truncated` cannot mean "the cap ended the episode" (that holds for every trial and would label every success as a truncated failure in `failure_category`). The pack sets `truncated` to true when the 400-step cap was reached **without** native success, and records the first success step in `outcome.native`. This is recorded in [decisions](decisions.md).

### Telemetry the runners produce

| Fact | Source |
| --- | --- |
| `run_si_inference(sigma_infer, title, render, save_path)` returns `(rewards, imgs)`. It records no obstacle and no distance. | `inference_si.py:93`, `:259` |
| `run_ccg_phys_vis_inference(...)` and `run_ssip_teg_inference(...)` return `(imgs, max_reward, trajectory_log, has_collided)`. `trajectory_log` is filled only for the base pass. | `inference_ccg.py:79-88`, `:322`; `inference_steg.py:98-110`, `:434` |
| `has_collided` is true when the end-effector position from the observation (`robot0_eef_pos`, before each action) comes within 0.02 m of the obstacle point. The threshold is `collision_threshold_phys`; STEG hard-codes the same 0.02. | `inference_ccg.py:190-201`; `Robomimic/core/my_utils.py:105-117`; `inference_steg.py:161`, `:226-234` |
| The obstacle is virtual: a point chosen per seed from the unguided pass (a base run with guidance off, no obstacle). Index `randint(2%..4% of the trajectory)`, plus a uniform x-y offset of at most 0.02 m (`obstacle_offset_xy` for CCG, a fixed 0.02 for STEG). A seed whose base run does not reach `max_reward >= 1.0` is skipped. | `inference_ccg.py:366-401`; `inference_steg.py:468-497`; `my_utils.py:103-111` |
| No runner writes per-step data. Only GIFs are saved. | `inference_ccg.py:437`; `inference_steg.py:532` |
| Seeds: each run function seeds `random`, `numpy`, `torch` and calls `wrapper.seed(seed)`, and the wrapper caches the reset state per seed. | `inference_ccg.py:92-97`; `inference_steg.py:112-117`; `Robomimic/core/robomimic_env.py:107-133` |

The runners record no per-step telemetry. The lab recording proxy adds it from the same calls (reset, step) the runner already makes. The obstacle point and the 0.02 m collision distance are the runners' own, so a separation rule on `obs.eef_pos` reproduces `has_collided` from recorded data. That is the evidence for the process check in [section 3](#3-gate-configuration). For original scenes, `robomimic/si` has no virtual obstacle and gets no virtual-obstacle process check. Hard scenes additionally record physical contact telemetry.

### Required assets

| Asset | Used by | Source |
| --- | --- | --- |
| `Robomimic/datasets/<task>/ph/low_dim_abs.hdf5` (absolute-action PH data) | all policies (normalisation statistics and the environment definition); demonstration reading | `Robomimic/core/config.py:79` |
| `Robomimic/checkpoint/<task>_state_1200_ep_si_abs.ckpt` (about 2.0 GB each) | all policies | `Robomimic/core/config.py:80` |
| `Robomimic/checkpoint/Robust_critic_<task>_latest_checkpoint.pth` | `robomimic/ccg` only | `Robomimic/core/my_utils.py:121-123` |
| `Robomimic/datasets/<task>/ph/.gsp-cache/*.npz`: normalisation statistics, written next to the dataset on first use | all policies | `Robomimic/core/inference_stats.py:151-205` |
| Python packages `robomimic`, `robosuite`, `mujoco`, `torch`, `h5py`, `gym`, `diffusers`, `scipy`, `cv2`, `imageio` | all policies | `pyproject.toml`, extra `robomimic` |
| `MUJOCO_GL=osmesa` and the OSMesa libraries, for rendering | environment creation with `render_offscreen=True` | `Robomimic/run_trial.py:18`; `Robomimic/core/robomimic_env.py:267-272` |

Published checkpoints cover Can and Square only. No Lift policy or critic checkpoint exists, so every `lift` policy is unavailable, with the missing file named.

### Known blockers, and how the pack plans around them

| Blocker (from [adding a simulator](adding-a-task.md)) | Plan |
| --- | --- |
| Lift checkpoints are not published | `lift` is declared; it is not runnable until its checkpoint exists, and the message names the file. |
| The Can demonstration replay may fail on modern MuJoCo | The pack does not replay demonstrations. The runners' own `control_delta` replay still runs and is reported by the runner. |
| Runners need absolute-action data | The demonstration reader refuses a file whose first episode looks like delta data (`mean(abs(xyz)) < 0.10`, the runners' own test), with that reason. |
| `huggingface-hub` conflict | Environment-only workaround from the README; not changed here. |
| Own environment and OSMesa | The pack installs without the `robomimic` extra and everything offline works; the run hook needs `.venv-robomimic`. |
| The report's top-down panel draws only 2-D position fields | No recorded field is 2-D, so the panel has no track to draw. See [section 4](#4-limitations). |

## 2. What the pack does

| Topic | Decision |
| --- | --- |
| Where it lives | `packs/robomimic/`, distribution `gsp-lab-robomimic`, package `gsp_lab_robomimic`, entry point `robomimic = gsp_lab_robomimic.adapter:RobomimicTask`. No file in `guided_streaming_policy/lab/` changed. |
| Conditions | `can_hard`, `square_hard`, `can`, `square`, `lift`. The hard variants reuse their base task assets. A condition is runnable when its dataset and `<task>_state_1200_ep_si_abs.ckpt` exist. Otherwise `gsp lab run` refuses it with exit 2 and the description names the missing file. |
| Policies | `robomimic/si`, `robomimic/ccg`, `robomimic/steg`, each pinned by the sha256 of its checkpoints and the hash of its resolved default configuration (`gsp_lab_robomimic/pins.json`). Lift checkpoints are pinned as `null`. |
| Policy status | `unavailable` when a package or the checkout is missing, or a runnable condition lacks one of the policy's files (CCG needs `Robust_critic_<task>_latest_checkpoint.pth`). Otherwise `runnable`, and the reason still names the conditions that cannot run, for example `not runnable for lift: missing Robomimic/checkpoint/lift_state_1200_ep_si_abs.ckpt`. |
| Tunable defaults | One default per policy. `robomimic/ccg` `guidance_scale` is 25.0, the Can value in `Robomimic/core/config.py:59`; Square uses 70.0 (`:65`) and Lift 100.0 (`:71`), so set it with `overrides` in a comparison for those tasks. |
| Checkout | The research scripts, datasets and checkpoints are not in a wheel. The pack reads the repository root from the environment variable `GSP_LAB_CHECKOUT`, and otherwise from the location of the installed lab, which works for `pip install -e .`. |
| Observation record | `object_pos` (3), `object_quat` (4), `object_to_eef_pos` (3), `eef_pos` (3), `eef_quat` (4), `gripper_qpos_left`, `gripper_qpos_right`. The lab declares one schema per pack, but `object` has 14 values for Can and Square and 10 for Lift, so only the parts every task has are recorded, in the same shape. `object_to_eef_quat` (Can and Square only) is not recorded. The gripper is two scalars so that no field has shape `[2]`, which the report would draw as a top-down track. |
| Action record | `target_pos` (3, m), `target_rot` (3, axis-angle, rad), `gripper` (command): the 7-value absolute action given to the environment. |
| Recording | A worker process per trial imports the unmodified research module and swaps its module-global `wrapper` for a proxy that records each reset and step, then restores it. Hard scenes are installed in the research environment before simulator construction; a test shows that the recording proxy does not alter calls to the wrapper. A worker per trial is needed because the task is read once at import and the environment is a singleton. |
| Reset seeding | Robosuite 1.5.2 draws placement from `env.rng`, a numpy `Generator` created at construction (`robosuite/environments/base.py:142`). The runners seed only the global numpy state, so the same seed gave a different start state on every run (checked: two runs of `robomimic/si`, `can`, seed 0 gave different object positions). The proxy resets that generator in place from the cell's seed before every reset, so the same cell starts from the same state. Without this every baseline and candidate pair would be `incompatible`. |
| Reset fingerprint | sha256 of the reset observation and full MuJoCo state, rounded to six decimals. Hard scenes additionally hash the actual cylinder positions and sizes. |
| Seeds the runners skip | For `ccg` and `steg` the obstacle comes from an unguided pass of the same seed, and a seed whose unguided pass does not succeed is skipped by the runners. The lab evaluates the guided pass even when the unguided pass fails, recording `unguided_success` and `unguided_max_reward`. A trajectory too short to place an obstacle is still skipped. |
| Obstacle | A point in the Robosuite world frame, in metres, placed exactly as `run_experiment_100_trials` places it, with the same random calls in the same order. The geometry records `radius: 0` because the runners define a collision only by distance. |
| Outcome | `native_success` is `max(step reward) >= 1.0`. `terminated` is true only after a simulation error. `truncated` is true when the 400-step cap ended a rollout that had not reached success. The recorded maximum reward must equal the runner's own, otherwise the trial is recorded as crashed. |
| Demonstrations | `gsp lab doctor <low_dim_abs.hdf5> --task robomimic` reads the file lazily and read-only. Splits come from the file's `mask/train` and `mask/valid`, which the reader checks against the demonstration keys (a mask naming a missing demonstration, or two masks sharing one, is refused). All three published files have 180 train and 20 valid demonstrations, disjoint and covering the 200; Doctor reports no finding on any of them. A file with delta actions is refused. |
| `tasks list` status | `ready` means the pack loads, matches the contract and ships its pins and fixtures. Whether the simulator can run is per policy (`gsp lab policies --task robomimic`), so a pack installed without the extra is `ready` and every policy is `unavailable`. |

## 3. Gate configuration

Both files are in `packs/robomimic/configs/` and were committed before any real comparison was run.

| File | Rules | Use it for |
| --- | --- | --- |
| `gate_obstacle.json` | `success_not_worse` (candidate minus baseline native success rate, at least -0.1) and `separation_proxy` (minimum distance of `obs.eef_pos` to the obstacle, at least 0.02 m, coverage at least 0.95), both required; 3 completed pairs, no missing or incompatible pairs | `ccg` and `steg` candidates |
| `gate_native.json` | `success_not_worse` only | `robomimic/si` candidates and anything without an obstacle |

Why there is a process check. The CCG and STEG runners define a collision as the end-effector position from the observation coming within 0.02 m of the obstacle point (`inference_ccg.py:190-201`, `inference_steg.py:226-234`, `my_utils.py:105`), and they return that flag as `has_collided`. The recorded `obs.eef_pos` is that position before each action, and the geometry holds the obstacle point, so the rule reproduces the runner's flag from recorded data. The rule is still a proxy for contact: the obstacle is virtual and never part of the physics.

Why `robomimic/si` has no virtual-obstacle check. Its runner has no virtual obstacle and returns only the reward list (`inference_si.py:93-259`), so nothing evidences a constraint. For an original-scene SI candidate, a separation rule would be `unknown` and block with exit 2, so use `gate_native.json` there. For hard scenes, inspect physical contact telemetry separately; a distance proxy is not physical contact.

Native success is copied from the run and never recomputed. A success does not end a Robomimic episode, so a successful trial still has 400 steps.

## 4. Limitations

- **No Lift.** No Lift policy or critic checkpoint is published. `lift` is declared and refused with the file it needs. It cannot be verified in simulation here.
- **Cost.** A worker per trial loads the checkpoint and builds the environment every time, and `ccg` and `steg` run two passes (the unguided pass and the guided one). On the development CPU a `robomimic/si` trial takes about 30 s; see the real run below for `robomimic/steg`.
- **Success does not stop a rollout.** Every trial has 400 steps, so the step count says nothing about speed. Use `native.first_success_step`.
- **Skipped seeds.** A seed whose unguided pass fails is recorded as crashed with the runner's own reason. The unguided success rate of the policies is low on this machine, which the README already warns about for the Can replay on modern MuJoCo.
- **Policy defaults are per policy.** CCG's research default scale differs per task (see section 2).
- **Partial availability is shown only on the run and listing paths.** `gsp lab policies` prints a reason only for `unavailable` policies, so a `runnable` policy's list of conditions that cannot run is visible in `gsp lab tasks list --verbose` and in the `gsp lab run` error, not in `gsp lab policies`. The one-line change that would show it is proposed in [decisions](decisions.md) and was not made.
- **Report panel.** No recorded field is 2-D, so the report's top-down panel has no track to draw. The signal plots (separation, action magnitude) work. A manipulation scene needs its own view, which is outside this release. A test renders the fixture report and checks both facts.
- **Stale research warnings.** The datasets were recorded with Robosuite 1.5.1 and the environment is 1.5.2, which Robomimic reports as a version mismatch. The pack changes nothing about that.
- **Fixtures are synthetic** and say so in every manifest and in the report header. They are not a benchmark.

## 5. Real run

Verified in simulation, at commit `f708058`, on a CPU with `.venv-robomimic` (Robosuite 1.5.2, MuJoCo 3.4.0, OSMesa). The commands, with the pack installed by `uv pip install --python .venv-robomimic/bin/python --no-deps -e ./packs/robomimic` and `GSP_LAB_CHECKOUT=$PWD`:

```text
$ gsp lab policies --task robomimic
NAME             STATUS        PIN                                  PAPER
robomimic/ccg    runnable      ckpt d8c0561646cc cfg 46e87b41d112   Streaming Flow Policy (Jiang, Ancha et al., CoRL 2025, arXiv:2505.21851); Stochastic interpolants (Albergo, Boffi, Vanden-Eijnden, arXiv:2303.08797); CCG: repo-specific method
robomimic/si     runnable      ckpt d8c0561646cc cfg 03eebe255703   Streaming Flow Policy (Jiang, Ancha et al., CoRL 2025, arXiv:2505.21851); Stochastic interpolants (Albergo, Boffi, Vanden-Eijnden, arXiv:2303.08797)
robomimic/steg   runnable      ckpt d8c0561646cc cfg 91a347950720   Streaming Flow Policy (Jiang, Ancha et al., CoRL 2025, arXiv:2505.21851); Stochastic interpolants (Albergo, Boffi, Vanden-Eijnden, arXiv:2303.08797); STEG: repo-specific method

$ gsp lab run --comparison packs/robomimic/configs/comparison_si_noise.json --variant baseline --out out/robomimic-real/runs/baseline
can seed=0 native_success=False steps=400 seconds=28.009 reason=max_steps
can seed=1 native_success=False steps=400 seconds=31.908 reason=max_steps
can seed=2 native_success=False steps=400 seconds=33.192 reason=max_steps
run: out/robomimic-real/runs/baseline (3 trials)

$ gsp lab run --comparison packs/robomimic/configs/comparison_si_noise.json --variant candidate --out out/robomimic-real/runs/candidate
can seed=0 native_success=False steps=400 seconds=29.784 reason=max_steps
can seed=1 native_success=False steps=400 seconds=33.773 reason=max_steps
can seed=2 native_success=False steps=400 seconds=31.814 reason=max_steps
run: out/robomimic-real/runs/candidate (3 trials)

$ gsp lab compare out/robomimic-real/runs/baseline out/robomimic-real/runs/candidate --comparison packs/robomimic/configs/comparison_si_noise.json --out out/robomimic-real/compare
Policy Trace Lab comparison: robomimic_si_noise_v1 (79f507f7fc32)
coverage: expected=3, completed=3, incompatible=0, missing=0, extra_episodes=0
native success: baseline=0.0 candidate=0.0 delta=0.0 (n=3)
valid: true
compare.json: out/robomimic-real/compare/compare.json

$ gsp lab gate out/robomimic-real/compare/compare.json --gate packs/robomimic/configs/gate_native.json --out out/robomimic-real/gate
Policy Trace Lab gate: PASS (exit 0)
PASS success_not_worse: candidate=0.00 baseline=0.00 delta=0.00 threshold=-0.10 fraction of completed pairs
gate config: robomimic_native_v1 3a0257b3e2ad
gate.json: out/robomimic-real/gate/gate.json
exit code: 0
```

Doctor reported 0 findings on the native `can` file and on both run directories. Screenshots are in the [README](../../README.md#a-real-robomimic-run).

Findings of the run:

- **Task success is 0 everywhere.** The runner's replay of demonstration 0 prints `max_r(True)=0.0 | max_r(False)=0.0 -> choose False`, so its control-mode choice is a default, not a measurement. SI on `can` and `square` seeds 0 to 2 through the unmodified `Robomimic/run_trial.py` gives maximum reward 0.0 as well, matching the lab's recording. The unguided pass of `robomimic/steg` for `can` seeds 1 to 12 gave maximum reward 0.0, so the runners would skip every seed and no CCG or STEG trial could be paired.
- **Reset seeding mattered.** Before the hook reseeded the simulator, two runs of `can` seed 0 gave different start states. After it, all three pairs have equal fingerprints (`incompatible=0`), and `gsp lab tasks check robomimic` passes `reset_fingerprint`.
- **Cost.** 28 to 34 s per `robomimic/si` trial including process start-up and checkpoint load.
- **Not verified in simulation:** `lift` (no checkpoint), CCG and STEG recordings with an obstacle (no valid seed), and the separation rule on real data. These are covered by the synthetic fixtures and unit tests only.
