# Robomimic task pack

The `robomimic` task pack (`packs/robomimic`, distribution `gsp-lab-robomimic`) brings the Robomimic research scripts into the lab as the first pack added through the plugin path. This page records what the scripts really do, with a source reference for every fact the pack relies on, then the pack's decisions, gate configuration and limitations.

Paths are relative to the repository root. `robomimic/...` and `robosuite/...` paths are inside the installed packages of `.venv-robomimic` (Robomimic commit `d309eae`, Robosuite 1.5.2), because the scripts call into them.

## 1. Inspection

The inspection was written before the pack. Nothing under `Robomimic/` was edited.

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

The runners record no per-step telemetry. The lab recording proxy adds it from the same calls (reset, step) the runner already makes. The obstacle point and the 0.02 m collision distance are the runners' own, so a separation rule on `obs.eef_pos` reproduces `has_collided` from recorded data. That is the evidence for the process check in [section 3](#3-gate-configuration). `robomimic/si` has no obstacle and gets no process check.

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
