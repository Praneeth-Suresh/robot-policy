# Video rollout comparisons

These configurations compare STEG with guidance disabled against the registered
STEG defaults, for seeds 0 and 1. Push-T uses the static condition and pymunk
7.2.0; Robomimic uses Can and robosuite 1.5.2. Push-T defaults are guidance
scale 1.5 and ensemble size 64. Can defaults are guidance scale 10, activation
distance 0.3 m, ensemble size 32, update interval 1, and horizon 4. The
comparison JSON files declare the sole variant difference, guidance scale.
The separate Can CPU proof config uses ensemble size 4, horizon 1, and update
interval 4 for both variants. Its results demonstrate the video workflow and
are not measurements of the default configuration.

Both comparisons need their benchmark dependencies, ffmpeg and Pillow. Push-T
requires `Push-T/data/pusht_cchi_v7_replay.zarr.zip` and
`Push-T/checkpoints/pusht_state_1000ep_si.ckpt`. Can requires
`Robomimic/datasets/can/ph/low_dim_abs.hdf5` and
`Robomimic/checkpoint/can_state_1200_ep_si_abs.ckpt`. The policy pins record
checkpoint hashes. Install the video extra in each existing benchmark environment before running:

```sh
uv pip install --python .venv/bin/python -e ".[video]"
uv pip install --python .venv-robomimic/bin/python -e ".[video]"
uv pip install --python .venv-robomimic/bin/python --no-deps -e packs/robomimic
```

Use the respective benchmark environment for each command. Previous partial
outputs are retained; runs refuse to overwrite them, so choose a fresh output
directory if a command has already started.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robot-policy-mpl MUJOCO_GL=osmesa
.venv/bin/gsp lab run --comparison lab/comparisons/pusht_steg_video.json --variant baseline --out out/video-rollouts/verified/pusht/baseline
.venv/bin/gsp lab run --comparison lab/comparisons/pusht_steg_video.json --variant candidate --out out/video-rollouts/verified/pusht/candidate
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-robomimic/bin/gsp lab run --comparison packs/robomimic/configs/can_steg_video_cpu.json --variant baseline --out out/video-rollouts/verified/robomimic-can/cpu-baseline
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-robomimic/bin/gsp lab run --comparison packs/robomimic/configs/can_steg_video_cpu.json --variant candidate --out out/video-rollouts/verified/robomimic-can/cpu-candidate
```

The full Can STEG default uses two models and an ensemble of 32 with horizon 4;
CPU trials can take tens of minutes. Use `can_steg_video.json` to run those
defaults, with fresh output paths. The example uses two threads for a shared machine; four
may help when the machine is dedicated to the run. These settings do not
change the policy defaults.

Video is enabled by default; use `--no-video` to omit it or `--video-panels`
to choose 1, 2, 4, or 8 panels. Videos show the runner's reported success.
For Push-T STEG, success requires reward above 0.85 and no collision; for Can,
success requires maximum reward at least 1. The obstacles used for guidance
are virtual, so collision indicators are distance proxies rather than physical
contact. Robomimic obstacle placement
uses an unguided trajectory from the same seed. Unlike the original experiment
script, the lab also evaluates seeds whose unguided pass fails, and records
`unguided_success` and `unguided_max_reward`; a trajectory too short to place
an obstacle still cannot be evaluated. A failed trial is a valid observed
outcome, not evidence of task success.

## Observed video runs

For Push-T seeds 0 and 1, both baseline and candidate reported success in 0 of
2 trials. Candidate maximum rewards were 0.9723453897 and 1.0, but both had a
virtual collision, so the runner reported failure. The image below is the
actual final frame of `out/video-rollouts/verified/pusht/candidate/videos/final-grid.mp4`.

![Push-T candidate rollout final frame](../img/rollout-evidence/pusht-final.png)

For the reduced Can CPU proof, both baseline and candidate reported native
success in 0 of 2 trials; all trials ran 400 steps. This demonstrates failure
recording and video output, not learned-task success. The full default Can run
was stopped because of CPU cost and did not complete. Registered policy
defaults remain unchanged. The image below is the actual final frame of
`out/video-rollouts/verified/robomimic-can/cpu-candidate/videos/grid.mp4`.

![Can CPU candidate rollout final frame](../img/rollout-evidence/robomimic-final.png)

## Can demonstration replay validation

The same `demo_0` replay before the nested controller fix reached maximum
reward 0 and mean end-effector position error 0.53995 m. After the fix it
reached maximum reward 1, with mean error 0.0004511 m and maximum error
0.0038019 m. These are demonstration replay measurements, not learned-policy
outcomes. The before and after measurements used the same recorded initial
state, actions and observations; only the controller configuration changed.

From the repository root, reproduce the check in the Robomimic environment:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/robot-policy-mpl \
TASK=can MUJOCO_GL=osmesa .venv-robomimic/bin/python - <<'PY'
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path('Robomimic').resolve()))
from core.robomimic_env import get_env

context = get_env()
w = context.wrapper
with h5py.File(context.dataset_path, 'r') as dataset:
    demo = dataset['data/demo_0']
    actions = demo['actions'][:]
    state = demo['states'][0]
    targets = demo['obs/robot0_eef_pos'][:]
w.env.reset()
w.env.reset_to({'states': state})
errors, rewards = [], []
for i, action in enumerate(actions):
    position = w.env.get_observation()['robot0_eef_pos']
    errors.append(float(np.linalg.norm(position - targets[i])))
    _, reward, done, _ = w.step(action)
    rewards.append(float(reward))
    if done:
        break
success = w.env.is_success()
print(json.dumps({
    'demo': 'demo_0', 'steps': len(rewards),
    'control_delta': bool(w.clip_action), 'max_reward': max(rewards),
    'eef_error_mean_m': float(np.mean(errors)), 'eef_error_max_m': max(errors),
    'final_success': {key: bool(value) for key, value in success.items()},
}, indent=2))
PY
```
