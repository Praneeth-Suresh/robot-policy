# Push-T notes: physics, install and guidance

Facts that are easy to get wrong when using Push-T for robustness studies. Source references are to `Push-T/`.

## Physics semantics (`core/pusht_env.py`)

- **`damping=None` is quasi-static.** The env leaves `space.damping = 0`. In pymunk, damping is the fraction of velocity kept per second, so the block stops the instant it is released. `damping=0.9` gives an icy floor: pinned `pusht/dp` max coverage falls from about 0.9 to about 0.3 (0/6 successes, seeds 100000-100005, DDIM-16). At damping 0.6 per-seed coverage was 0.45, 0.58 and 0.01.
- **The default centre of gravity is already `(0, 45)`.** It is the mean of the two rectangles' centres, so `block_cog=(0, 45)` changes nothing. Use `(0, 15)` or `(25, 45)` for a real shift.
- **The pusher is kinematic.** It tracks a PD target with unlimited force, so block mass barely affects outcomes (mass x5 changes almost nothing). "Pinned DP success" therefore does not transfer to settings with inertia or force limits. See the `agent_*` options in the env for an optional dynamic pusher.
- **Contact friction is 0.0 by default.** Friction is a `Shape` attribute in pymunk. Older code set `body.friction`, which pymunk ignores. The pinned checkpoints were produced with frictionless contact, so that stays the default. Pass `PushTEnv(contact_friction=0.5)` to set `Shape.friction` on the agent and the block. With `contact_friction=None` rollouts are bit-identical to before.

## CPU-only install

`pip install -e ".[pusht]"` pins `torch==2.9.1`, which resolves to the CUDA wheel on PyPI and pulls about 5 GB of `nvidia-*` and `triton` wheels. On a CPU-only machine install torch first from the CPU index, then the extra:

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[pusht]"
```

The pip resolver sees `torch==2.9.1` as satisfied by `2.9.1+cpu` and does not replace it.

Hosts needed:

| Purpose | Hosts |
| --- | --- |
| PyPI packages | `pypi.org`, `files.pythonhosted.org` |
| CPU torch wheels | `download.pytorch.org`, and `download-r2.pytorch.org` where the wheel is actually served |
| Checkpoints (`gdown`) | `drive.google.com`, `drive.usercontent.google.com` and per-file `doc-*-docs.googleusercontent.com` hosts |

## Checkpoint download hosts

`gdown --folder` lists the folder, then fetches each file from a different `doc-XX-1g-docs.googleusercontent.com` host (seen: `doc-10-`, `doc-14-`, `doc-0k-`). On networks with a host allowlist the listing succeeds and every download fails with a proxy 403. Allow `*.googleusercontent.com`, or download the files elsewhere and copy them into `Push-T/checkpoints/`. The sha256 values in `guided_streaming_policy/lab/tasks/pusht/pins.json` are the authority: a copied file is accepted if its hash matches. A stable mirror (Hugging Face Hub or GitHub Releases) needs maintainers to upload the files; it is not part of this repository.

## Guidance (`inference/*/inference_dp_gconva*.py`)

- **The guidance gradient does not pass through the denoiser.** `x_0_pred` is computed from `noise_pred.detach()`, so the gradient of the guidance cost with respect to `x_t` flows only through the linear term `x_t / sqrt(alpha_prod_t)`. It is a distance-weighted push on the sample, not reconstruction guidance. This is cheaper, and it is the behaviour the pinned results were produced with. Do not describe it as full reconstruction guidance.
- **The guidance uses the obstacle's current position only,** never its velocity.
- **The default `guidance_scale=2.0` is tuned for DDPM-100.** It is the only validated setting.

## Sampler choice changes the success rate

Measured on the pinned `pusht/dp` weights (CPU, seeds 100000+). This is the only evidence collected; treat other cells as unmeasured.

| Sampler | Steps | Result | Time per replan (1 thread) |
| --- | --- | --- | --- |
| DDPM | 100 | 3/3 strict successes (coverage >= 0.95) | about 0.25 s |
| DDIM | 16 | about 0.9 max coverage, 1/6 strict successes | about 0.05 s |
| DDIM | 8 | strict success 0.31 (n=16, no obstacle) | below DDIM-16 |

Guidance scale re-targeted to DDIM-16 with an obstacle:

| Scale | Effect |
| --- | --- |
| 2.0 (default) | tuned for DDPM-100 only |
| 3 | fixed 3 of 4 violations and kept coverage in 2 of 4 seeds |
| 5 | removed the violation but coverage fell from about 0.9 to about 0.35 |

Recommendation: use DDPM-100 for any reported success rate. If you sweep with DDIM, state the sampler next to every number, use coverage >= 0.85 or 0.90 as the success criterion, and start from guidance scale 3 for DDIM-16. Never compare runs that used different samplers. Once the sampler is a recorded setting (see `num_inference_steps` in the policy API section), `gsp lab compare` marks a pair invalid with `unintended configuration difference: settings.num_inference_steps` unless the config declares it in `intended_differences`.

## Simulator state, contacts and optional physics (`core/pusht_env.py`, `core/physics.py`)

- `info` now also has `block_vel`, `block_angvel` and `contacts` (a list of `{"pair", "normal", "point"}` for the last control step; `pair` names are `agent`, `block`, `obstacle` or `wall`). `n_contacts` is unchanged: a per-step count of contact points from a collision callback.
- `env.get_state()` / `env.set_state(state)` include velocities and restore exactly. `env.clone()` returns an independent simulator.
- **Do not use `copy.deepcopy(env)`.** pymunk restores a body's position before its centre of gravity, so a deep-copied block is displaced by the CoG offset (45 env units by default) on its first step. A rollout from the copy then differs from the original even though every printed value matches. `clone()` rebuilds the space from the same configuration and restores `get_state()`; a test pins this.
- Optional constructor arguments, all `None` by default (rollouts are unchanged): `block_mass`, `restitution`, `agent_mass`, `agent_force_limit`, `agent_max_speed`, `obstacle=(x, y, radius)`. Any of the three `agent_*` arguments turns the pusher into a dynamic body with a force-capped PD controller and no space damping, so heavy blocks resist it.
- `obstacle` adds a physical disc. `info["obstacle_contact"]` counts agent and block contacts in the last step. The agent is counted geometrically (pymunk never collides two kinematic bodies). The old proxy, distance from the commanded target, stays a separate metric.
- `core/physics.py` names conditions `ice`, `cog_shift`, `sticky` and `heavy`, each with disjoint `train` and `heldout` ranges (`sample_physics(name, split, seed)`). `gsp lab` declares them as conditions of the `pusht` pack, so `conditions: [static, ice]` in a comparison config applies the held-out midpoint and records the condition name in each episode's metadata. A free-form `physics:` block with distributions is not part of the comparison-config schema; use `sample_physics` in your own runner and pass the values as env keyword arguments.

## Dynamic scenarios (`core/obstacles.py`, `core/scenario.py`, `core/latency.py`, `core/faults.py`)

- **Obstacle parameters and phase triggers (#20).** `DynamicObstacleManager` takes `sine_amp`, `sine_freq`, `chase_speed`, `chase_turn_rate`, `travel_duration`, `anchor_idx`, `intercept_idx` and `trigger`; the defaults are the values the pinned experiments used. A trigger holds the obstacle at its spawn point until the task reaches a phase: `{"step": n}`, `{"contact": True}`, `{"block_displacement": d}` or `{"coverage": c}`. The five dynamic scripts forward `obstacle_params=`, `scenario=` and `trigger=` from `run_guided_inference_visualized`, and feed a `PhaseTracker` from each step's info and reward. Speeds are env units per control step; the agent itself moves 5-15 units per step.
- **Policy-independent scenarios (#18).** `build_scenario(seed, mode, agent_xy, block_xy)` builds the sine and intercept anchors from the straight route agent, block, goal, so they no longer depend on a clean rollout of the policy under test. `save_scenario` returns the sha256 to freeze in a config and `load_scenario(path, sha256)` refuses a different file. The old clean-rollout behaviour stays the default when no scenario is passed.
- **Latency (#19).** `DelayedObservations(n)` lags what the policy sees by `n` control steps. `splice_chunk(chunk, elapsed)` drops the part of a new action chunk that already elapsed, and `inference_delay_steps(seconds)` converts seconds to steps (0.25 s is 3 steps, 5 s is 50). These helpers are tested on their own. The inference scripts have **not** been wired to `--obs-delay-steps` / `--inference-delay-steps` flags, because no checkpoint was available here to verify a changed rollout loop; wire them where the loop reads `obs_deque` and executes the chunk.
- **Faults with ground-truth causes (#27).** `split_fault({...})` separates physical keys (`damping`, `contact_friction`, `block_cog`, `block_mass`, `goal_pose`, `obstacle`, `agent_*`, `restitution`) that become `PushTEnv` keyword arguments from observation keys (`obs_bias`, `obs_noise`) applied by `FaultyObservation(env, ...)`, which keeps `true_obs`. `cause_labels(fault)` gives booleans `cause_<fault>` to store in `outcome.native`; an `episode_metric` rule with `subset: "cause_obs_bias"` then scores the episodes of one cause. `brier_score` and `expected_calibration_error` score a diagnoser. `PushTEnv(goal_pose=...)` moves the goal. A `fault:` block in the comparison-config schema is not part of this change, and the observation faults are not exposed as `gsp lab` conditions: the lab trace records the true observation.

## Policy API, fast inference and monitors (`core/policy_api.py`, `core/batched.py`, `core/monitor.py`)

- **`load_policy("pusht/dp")`** (#12) returns a `Policy` without running an experiment: importing the module loads nothing, and loading checks the checkpoint's sha256 against `pins.json` (a changed file raises `pin changed: ...`). `Policy.sample(obs_history, n, seed, cond=None, guide=None, sampler="ddpm", num_inference_steps=None)` returns action chunks in env units.
  - `obs_history` may have any length (padded by repeating the first row, or cut to the last two); a leading batch axis gives a batched call.
  - `guide(x0_hat, t) -> grad` is called at every denoising step with the clean-sample estimate in normalised units; the sample moves by `-grad`. It runs under `torch.no_grad`, so enable gradients yourself if you differentiate.
  - `cond` is refused with a clear error for the pinned weights: the network has one conditioning input (agent and block pose over two steps) and no slot for a latent, language or variable-length extension. The hook exists so a retrained network with `cond_dim > 0` can use it. Language and latent conditioning therefore still need a retrained checkpoint.
  - `pusht/flow` is not loadable through this API yet; only `pusht/dp` is.
- **Sampler and steps are recorded and pin-checked** (#11). `pusht/dp` now has the tunables `sampler` (`ddpm`, `ddim`) and `num_inference_steps` (default 100), so a run that differs in either is marked invalid by `gsp lab compare` unless the difference is declared. `Policy.describe(...)` returns the facts for a manifest. The defaults reproduce the old code path. This changes the resolved-config pin of `pusht/dp` (now `3c404bf196e4...`); see the pin note in `docs/lab/real-run.md`.
- **`run_lockstep(policy, seeds, ...)`** (#11) rolls out one env per seed with one batched denoising call per replan. Noise comes from one shared generator, so episodes are not bit-identical to the sequential runners: compare lock-step runs with each other.
- **Monitors** (#28). `run_gconv_a_dp_inference(..., monitor=DispersionMonitor(n_samples=8, alarm=...))` calls `monitor.on_replan(obs_hist, chunks)` with extra unguided chunks sampled for the monitor and `monitor.on_step(info)` after every step, during the guided episode only. Sampling the extra chunks uses extra random numbers, so a monitored run is not bit-identical to an unmonitored one. The signal trace comes back as `metrics["monitor"]`; `monitor.scalars()` (for example `monitor_dispersion_max`) are merged into the metrics, and `lead_time(alarm_step, failure_step)` measures detection lead time. Only the static `pusht/dp` script has the hook; the other policies still need it added in the same place.
