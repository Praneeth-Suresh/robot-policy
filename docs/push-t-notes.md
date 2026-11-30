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
