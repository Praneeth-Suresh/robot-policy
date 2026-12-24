# Push-T steering integrations and dynamics selection

The custom lab trial callable
`guided_streaming_policy.lab.tasks.pusht.steering:run_trial` supports `base`,
`itps-pr`, and `dynaguide`. It uses the pinned Push-T DP checkpoint and its
existing observation normalization, DDIM sampler, two-observation history and
16-action prediction window. It executes actions 1–8, replanning every eight
control steps. Defaults are 20 denoising steps and a 300-control-step cap. Use
the same sampler, step count and sample count in both variants.

This callable uses the lab's documented unregistered-policy route; its manifests
therefore say `unregistered`. The loaded base policy independently checks its
checkpoint pin. Steering artifact paths and their required SHA-256 digests appear
in the resolved overrides, and changed bytes are rejected. Do not present these
custom-callable runs as registered reference-policy pins.

## ITPS input and supported variant

ITPS is a framework with multiple sampling strategies. This adapter implements
**post-hoc ranking (PR)**: draw `n_samples` trajectories, score their time-aligned
distance to a saved sketch, and execute an unchanged base-policy sample. It does
not implement ITPS guided stochastic sampling (SS), live mouse capture, or claim
to reproduce the paper's best-performing strategy. See the
[ITPS paper/project](https://yanweiw.github.io/itps/) and
[released Maze2D code](https://github.com/yanweiw/itps).

Save a human-provided, time-aligned sketch as a NumPy `[16,2]` array in absolute
Push-T pixels. It is replayed at every replan; the input is a frozen interaction,
not a simulated live human. Set overrides `method: "itps-pr"`, `n_samples: 16`,
`sketch: "/absolute/path/sketch.npy"`, and `sketch_sha256` to its file digest.
The matching baseline uses `method: "base"` and the same `n_samples: 16`.
Holding the sample budget fixed isolates the effect of ranking. Failed episodes
remain in the comparison. A sketch should be supplied before inspecting candidate
results and kept separate from held-out evaluation trajectories.

## Dynamics research and DynaGuide contract

The candidates considered were:

| Candidate | Evidence | Decision for this integration |
| --- | --- | --- |
| [DynaGuide's released dynamics predictor](https://github.com/MaxDu17/DynaGuide) | The actual guidance implementation uses a differentiable state/action embedding, positive and negative examples, and a DINOv2-based visual predictor. Published examples target CALVIN and a toy environment. | Preferred method for fidelity; requires task-compatible training/export and validation for Push-T. |
| [DINO-WM](https://github.com/gaoyuezhou/dino_wm) | Offline action-conditioned prediction in frozen DINOv2 patch space, evaluated on push manipulation. It is also cited as inspiration by DynaGuide. | Relevant training architecture, but its action scaling, rollout horizon and encoder must be matched; an arbitrary checkpoint cannot be substituted. |
| [V-JEPA 2-AC](https://github.com/facebookresearch/vjepa2) | Action-conditioned robot planning after post-training on DROID trajectories. | Its robot action convention and visual representation are not evidence of Push-T compatibility. Do not use its robot-arm checkpoint directly. |

No validated, matching Push-T dynamics checkpoint was identified. Accordingly the
integration requires an explicit exported model and does not download an unrelated
world model or label a geometric proxy as learned dynamics. Before using a model,
validate held-out latent prediction error, action sensitivity and multi-step
behavior on the same Push-T simulator, preprocessing and action scale. Record its
training data split, encoder revision and validation results alongside the artifact.
Training that task-specific model is still required if no suitable artifact exists.

Export a differentiable TorchScript wrapper with signature
`forward(observation: Dict[str, Tensor], actions: Tensor) -> Tensor`. Its inputs are:

- `history`: raw Push-T observations `[1,2,5]`, pixels and block angle radians;
- `proprio`: the latest raw observation `[1,5]`;
- `image`: the simulator RGB render `[1,3,H,W]`, float values 0–255;
- `actions`: noisy normalized policy actions `[B,16,2]` from the denoising process.

The wrapper owns encoder preprocessing, model-specific field names and the
conversion from normalized actions to the dynamics training convention. It returns
predicted future embeddings `[B,D]`; gradients must propagate to `actions`.
Use the same encoder/representation for desired and undesired examples, saved as
arrays `positive` and/or `negative`, each `[K,D]`, in a NumPy `.npz` file.

Set overrides `method: "dynaguide"`, `dynamics`, `dynamics_sha256`, `examples`,
`examples_sha256`, `guidance_scale` and `temperature`. Paths must be absolute.
The optional temperature defaults to 20. The code computes the upstream positive
minus negative log-sum-exp objective over Euclidean embedding distances and applies
its gradient in the noise prediction as `eps - sqrt(1-alpha) * scaled_gradient`.
This uses one guided update per denoising timestep; it does not reproduce the
upstream repeated-update ablation. The base network is unchanged and no residual
network or critic is silently trained.

## Run with the lab and Slurm

Create a comparison config for task `pusht`, simulator `7.2.0`, condition `static`,
and explicit seeds, for example `[0,1,2]`. Both variants use the custom callable.
Supply the scalar overrides above and declare every changed override under
`intended_differences`, including method and guidance artifact fields. Use the
Push-T `pusht_cchi_v7_replay.zarr.zip` dataset and pinned
`pusht_state_100ep_dp.ckpt`; retain artifacts and outputs outside Git.

Use `gsp lab run --comparison YOUR_CONFIG --variant baseline --out out/steering/baseline`
and the corresponding candidate command. Append `--slurm-profile PATH` for GPU
submission; the profile must select the existing Push-T environment and checkout.
Use `device: "cuda"` in the comparison overrides for GPU inference. Slurm's existing
dry-run preview remains available before a host is configured.

This runner records native task success, actions and rewards. It currently does
not collect the existing obstacle-separation proxies; use a native-success gate,
and treat obstacle-based gates as unavailable. A one-step real-simulator baseline
smoke test passed on CPU, seed 0, two DDIM steps; that diagnostic is not a policy
performance result. Guided task performance and GPU execution remain unverified.
