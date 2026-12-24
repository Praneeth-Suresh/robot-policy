# Run on a Slurm GPU cluster

`gsp lab run` and the legacy `gsp run` can submit their command to Slurm.
Supply a profile to select the host and allocation. Without a profile, runs
retain their existing local behavior. No cluster connection is needed to
configure or preview a submission.

## Configure a host

Copy `lab/slurm/example.json` and replace its placeholders with your cluster's
paths and allocation details. `host` is an SSH hostname, `user@hostname`, or
an alias from your SSH configuration; configure identity files, ports and
jump hosts in that SSH configuration. SSH uses batch mode, so authenticate
before submitting. Set `host` to `null` to use the local `sbatch` client on a
cluster login node. Remote submission needs only SSH on the submitting machine.

The cluster must already have Slurm, a controller and GPU compute nodes.
The selected cluster's `sbatch` must be in its noninteractive SSH PATH, or
set the optional `sbatch` profile field to its absolute path. This integration
does not install or administer a cluster.

`workdir` and `python` are absolute paths on the execution host. Put the same
source revision, installed package, dependencies, checkpoints, datasets and
comparison files in that shared directory before submitting. Relative command
paths resolve there. Files and credentials are not uploaded automatically.
If you use an absolute command path, it must also exist on the cluster.

The profile accepts `partition`, `account`, `qos`, `gres`, `time`, `memory`,
`cpus_per_task`, `output`, `error`, `environment`, and `require_gpu`, as well as
`host`, `workdir`, `python`, and `sbatch`. Omit optional scheduler fields to use
cluster defaults. Output directories must exist on the execution host; prefer
`%j` in log filenames to avoid collisions. Do not put secrets in the profile.
Unknown keys are rejected. A GPU is requested by default with `gpu:1` unless
`gres` is specified. Set `require_gpu` to `false` for explicit CPU jobs.
Environment entries can configure model caches, rendering, library paths and
the checkout location; the selected interpreter avoids needing shell activation.

## Preview and submit

Preview the exact submission arguments and batch script without SSH, Slurm,
local checkpoints or a GPU:

```bash
gsp lab run --comparison lab/comparisons/pusht_guidance_v1.json \
  --variant candidate --out out/slurm/candidate \
  --slurm-profile lab/slurm/example.json --slurm-dry-run
```

Remove `--slurm-dry-run` to queue that command. Successful submission prints
the job ID and exits zero; it does not wait for job completion or claim a
successful evaluation. Each invocation queues a new job: check the scheduler
before retrying after a timeout or uncertain response. Use a fresh lab output
directory for each run. The worker uses the normal lab trace and pin checks.

Monitor or cancel using your cluster's normal tools:

```bash
ssh gpu-cluster squeue -j JOB_ID
ssh gpu-cluster sacct -j JOB_ID --format=JobID,State,ExitCode
ssh gpu-cluster scancel JOB_ID
```

The remote worker runs the original command without submission flags, checks
CUDA visibility when requested, and preserves its exit status. The host must
provide Bash and the declared Python environment. SSH authentication errors,
allocation rejection and malformed job IDs produce a nonzero submission exit.
Worker failures are recorded in Slurm accounting and logs. For legacy runs,
`--dry-run` still means preview the legacy experiment inside the allocation;
use `--slurm-dry-run` to preview submission itself.

## Verification status

Offline tests cover argument quoting, profile validation, shell syntax, CLI
dispatch, job ID handling and submission failure. Actual SSH authentication,
GPU allocation, cluster-specific plugins and model evaluation require a real
cluster and have not been verified here. This change adds submission support;
it does not add the pending VLA policies, LIBERO task pack or steering methods.
