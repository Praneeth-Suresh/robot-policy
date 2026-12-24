# LIBERO VLA integrations

This optional task pack adds `libero/openvla`, `libero/pi0`, `libero/pi05`, and
`libero/pi05_lerobot` to Policy Trace Lab. It uses the upstream model inference
implementations. No checkpoints are included. Discovery, trace export, schemas,
pins, synthetic fixtures, and the offline demo are tested without model weights.
Full VLA rollouts have not been verified on a GPU in this checkout.

## Install and discover

Install the root project and this pack into each model's own environment:

```bash
uv --no-config pip install --python /path/to/model-env/bin/python --no-deps -e . -e packs/libero
/path/to/model-env/bin/gsp lab policies --task libero
```

Use `--no-config` for isolated environments: the root project's Hub and diffusion
overrides target the existing research environments and conflict with LeRobot.
The local `.venv-vla` currently contains LeRobot 0.4.4, hf-libero 0.1.6,
Transformers 4.57.6, and PyTorch 2.10.0; the PI05 inference class imports there.
It does not include OpenVLA or native openpi. Install the upstream requirements
for those backends in separate environments; their Transformers, JAX and Python
requirements differ. Every environment must also install the same LIBERO
simulator stack and task assets for a paired comparison to be valid.

- [OpenVLA setup](https://github.com/openvla/openvla): install the checkout
  editable and expose its root on `PYTHONPATH`, including `experiments.robot`.
  The adapter delegates resizing, center cropping, processor loading, action
  unnormalization, and model inference to its LIBERO helpers. It converts the
  gripper back to LIBERO's sign convention.
- [Native openpi setup and LIBERO checkpoints](https://github.com/Physical-Intelligence/openpi):
  install its requirements and obtain `pi0_libero` or `pi05_libero` weights
  using the corresponding upstream release instructions. The adapter uses
  `create_trained_policy` with those same config names. These are the LIBERO
  task variants, rather than generic robot checkpoints given an invented mapping.
- [LeRobot checkpoint](https://huggingface.co/lerobot/pi05_libero_finetuned_v044):
  use LeRobot 0.4.4 and its saved pre/postprocessors. The adapter supplies two
  RGB cameras and eight proprioceptive values, and uses the saved normalization.
  It delegates missing-camera handling to PI05. The repository publishes one
  model artifact; no new validation ranking or claim of a different "best"
  training step is inferred from evaluation data here.

## Prepare assets and freeze pins

Set `GSP_VLA_ASSETS` to a shared, absolute artifact directory on the GPU cluster.
It defaults to `data/vla` relative to the execution directory. Asset descriptors
hold an absolute checkpoint path and the digest of every file in that directory.
The worker verifies those bytes before loading; do not modify a prepared model
directory. HF downloads use immutable releases:

| Policy | Model | Revision |
| --- | --- | --- |
| OpenVLA | `openvla/openvla-7b-finetuned-libero-spatial` | `962318cec55ac10993ff0f5f43eda9a270b4c873` |
| LeRobot PI05 | `lerobot/pi05_libero_finetuned_v044` | `7152f13e34c6c115d808aea0e5d08aca74eac14b` |

```bash
export GSP_VLA_ASSETS=/shared/USER/vla-assets
python -m gsp_lab_libero.assets --policy libero/openvla --download
python -m gsp_lab_libero.assets --policy libero/pi05_lerobot --download
python -m gsp_lab_libero.assets --policy libero/pi0 --checkpoint-dir /shared/USER/pi0_libero
python -m gsp_lab_libero.assets --policy libero/pi05 --checkpoint-dir /shared/USER/pi05_libero
python -m gsp_lab_libero.assets --write-pins
```

These commands use `python` from the activated model environment. You can prepare
only the models needed for a comparison. Preparing does not fine-tune a model.
Descriptors and the resulting `pins.json` live outside Git. Freeze them before
evaluation; changing existing descriptors or pins is refused. For a deliberate
new model release use a new asset directory and retain the old one for provenance.
Copy the same descriptors, byte-identical weights and pin document to the shared
location when switching model environments.

## Evaluate

Conditions are `<suite>_<task index>`, with indices 0 through 9 and suites
`libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. OpenVLA's supplied
checkpoint supports Spatial; other suites need a corresponding checkpoint and
adapter configuration. Each seed is also the explicit published initial-state
index; out-of-range indices are rejected. Every trial seeds the simulator,
restores that state, settles for ten fixed no-op steps, and fingerprints the
actual simulator state. The two cameras are rotated by 180 degrees as in upstream
evaluation. The action convention is normalized relative OSC pose plus gripper,
at 20 Hz. Image pixels are consumed but not stored in the JSON trace.

`max_steps` defaults to 220. For full-length Object, Goal and Long evaluations,
set it explicitly to the upstream limits 280, 300 and 520 respectively for both
variants. Native success and truncation are recorded separately. Model failures
retain available partial telemetry. No constraint or collision metric is invented.

The checked-in `configs/spatial.json` compares PI05 native with the specified
LeRobot fine-tune for Spatial task 0, seeds 0–2. `configs/gate.json` scores native
success only. It is a starting experiment specification, not published results.
The dataset is the published LIBERO Spatial task/initial-state collection;
checkpoints are those prepared above, and the baseline is native `pi05_libero`.

```bash
gsp lab run --comparison packs/libero/configs/spatial.json --variant baseline --out out/libero/baseline
gsp lab run --comparison packs/libero/configs/spatial.json --variant candidate --out out/libero/candidate
gsp lab compare out/libero/baseline out/libero/candidate --comparison packs/libero/configs/spatial.json --out out/libero/compare
gsp lab gate out/libero/compare/compare.json --gate packs/libero/configs/gate.json --out out/libero/gate
```

Add `--slurm-profile PATH` to a run to queue it; preview with `--slurm-dry-run`.
Set the Slurm profile's interpreter to the selected model environment and include
`GSP_VLA_ASSETS`, `LIBERO_CONFIG_PATH`, `HF_HOME`, `MUJOCO_GL`, and any backend
`PYTHONPATH` in its environment. Assets, credentials and repository files must
already exist on the cluster. No cluster or GPU benchmark has been run here.

## Offline checks and limitations

```bash
gsp lab tasks check libero
gsp lab demo --task libero --out out/libero-offline-demo
```

The demo exits 1 for its deliberately seeded synthetic regression. Ten artificial
fixture cases exercise trace and gate contracts; their data is explicitly marked
synthetic and says nothing about VLA performance. Regenerate them with
`python packs/libero/tools/build_fixtures.py`; this replaces only this pack's
generated fixture directory. Pins shipped in Git represent absent external
weights, while runtime pins are frozen separately as described above.

The demonstration reader accepts exported lab traces. Native LIBERO HDF5-to-trace
conversion is not provided. Rendering assets and actual VLA outputs still need
verification on the destination cluster. The adapters load a fresh model for each
trial, so latency and memory provisioning must account for model startup.
