"""Importable policy API for the pinned Push-T diffusion policy (issues #11, #12).

Importing this module loads nothing. ``load_policy("pusht/dp")`` builds the network,
verifies the checkpoint against the repository pins, and returns a ``Policy``.

All arrays in and out are in env units (0-512). ``Policy.sample`` takes the observation
history, draws ``n`` action chunks, and supports:

* ``seed``: a torch Generator seeded per call; same seed, same chunks.
* ``sampler`` / ``num_inference_steps``: "ddpm" (default, 100 steps) or "ddim".
* ``guide(x0_hat, t) -> grad``: called each denoising step with the detached
  clean-sample estimate (normalised units, shape (B, Tp, 2)) and the timestep; the sample
  moves by ``-grad``, so return the gradient of a cost, already scaled.
* ``cond``: extra conditioning vector. The pinned network has no input for it, so a
  non-None value is refused with a message; a retrained network with ``cond_dim > 0``
  takes it as extra global conditioning. History of any length is accepted: it is padded
  by repeating the first observation, or cut to the last ``obs_horizon`` rows.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["Policy", "load_policy", "make_scheduler", "sample_actions", "SAMPLERS"]

SAMPLERS = ("ddpm", "ddim")
_TRAIN_STEPS = 100
_REPO = Path(__file__).resolve().parents[2]
_DP = {"checkpoint": "Push-T/checkpoints/pusht_state_100ep_dp.ckpt",
       "dataset": "Push-T/data/pusht_cchi_v7_replay.zarr.zip"}


def make_scheduler(sampler="ddpm"):
    """The pinned noise schedule with the requested sampler."""
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown sampler {sampler!r}; valid: {', '.join(SAMPLERS)}")
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    cls = DDPMScheduler if sampler == "ddpm" else DDIMScheduler
    return cls(num_train_timesteps=_TRAIN_STEPS, beta_schedule="squaredcos_cap_v2",
               clip_sample=True, prediction_type="epsilon")


def sample_actions(net, scheduler, global_cond, *, steps, pred_horizon=16, action_dim=2,
                   generator=None, guide=None, noise_guide=None):
    """Denoise ``global_cond.shape[0]`` chunks; returns normalised actions (B, Tp, A)."""
    import torch

    device = global_cond.device
    x_t = torch.randn((global_cond.shape[0], pred_horizon, action_dim), device=device,
                      generator=generator)
    scheduler.set_timesteps(steps)
    with torch.no_grad():
        for k in scheduler.timesteps:
            eps = net(sample=x_t, timestep=k, global_cond=global_cond)
            if noise_guide is not None:
                alpha = scheduler.alphas_cumprod[k].to(device)
                eps = eps - (1 - alpha).sqrt() * noise_guide(x_t, k)
            kwargs = {} if generator is None else {"generator": generator}
            x_next = scheduler.step(model_output=eps, timestep=k, sample=x_t, **kwargs).prev_sample
            if guide is not None:
                alpha = scheduler.alphas_cumprod[k].to(device)
                x0_hat = (x_t - (1 - alpha) ** 0.5 * eps) / alpha ** 0.5
                x_next = x_next - guide(x0_hat, k)
            x_t = x_next
    return x_t


class Policy:
    """A loaded policy; build it with ``load_policy``."""

    obs_horizon = 2
    cond_dim = 0

    def __init__(self, name, net, stats, device, checkpoint_sha256):
        self.name, self._net, self._stats = name, net, stats
        self._device, self.checkpoint_sha256 = device, checkpoint_sha256

    def describe(self, sampler="ddpm", num_inference_steps=None):
        """The facts a manifest must record to make a run comparable."""
        steps = _TRAIN_STEPS if num_inference_steps is None else int(num_inference_steps)
        return {"policy": self.name, "checkpoint_sha256": self.checkpoint_sha256,
                "sampler": sampler, "num_inference_steps": steps}

    def _conditioning(self, history, cond):
        import torch

        from core.dataset import normalize_data
        if cond is not None and np.asarray(cond).size != self.cond_dim:
            raise ValueError(
                f"{self.name} was trained with cond_dim={self.cond_dim}; it cannot take a "
                f"conditioning vector of size {np.asarray(cond).size}. Retrain with a "
                "conditioning input or pass cond=None.")
        obs = np.asarray(history, dtype=np.float64)
        if obs.ndim == 2:
            obs = obs[None]
        if obs.shape[1] < self.obs_horizon:
            pad = np.repeat(obs[:, :1], self.obs_horizon - obs.shape[1], axis=1)
            obs = np.concatenate([pad, obs], axis=1)
        obs = obs[:, -self.obs_horizon:]
        nobs = normalize_data(obs, stats=self._stats["obs"])
        tensor = torch.from_numpy(nobs).to(self._device, dtype=torch.float32)
        return tensor.flatten(start_dim=1)

    def sample(self, obs_history, n=1, seed=None, cond=None, guide=None, sampler="ddpm",
               num_inference_steps=None, noise_guide=None):
        """Draw ``n`` action chunks per history. (To, 5) in gives (n, Tp, 2); (B, To, 5)
        in gives (B, n, Tp, 2). Output is in env units."""
        import torch

        from core.dataset import unnormalize_data
        batched = np.asarray(obs_history).ndim == 3
        cond_vec = self._conditioning(obs_history, cond)
        cond_vec = cond_vec.repeat_interleave(n, dim=0)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self._device).manual_seed(int(seed))
        steps = _TRAIN_STEPS if num_inference_steps is None else int(num_inference_steps)
        chunks = sample_actions(self._net, make_scheduler(sampler), cond_vec, steps=steps,
                                generator=generator, guide=guide, noise_guide=noise_guide)
        actions = unnormalize_data(chunks.cpu().numpy(), stats=self._stats["action"])
        shaped = actions.reshape(-1, n, *actions.shape[1:])
        return shaped if batched else shaped[0]


def _pinned_hash(name, relative):
    pins = json.loads((_REPO / "guided_streaming_policy/lab/tasks/pusht/pins.json").read_text())
    return pins["tasks"]["pusht"]["policies"][name]["checkpoints"][relative]


def load_policy(name="pusht/dp", root=None, device=None, verify=True):
    """Load a pinned policy. ``verify`` refuses a checkpoint whose sha256 differs from the pin."""
    import torch

    if name != "pusht/dp":
        raise ValueError(f"load_policy supports 'pusht/dp' only (got {name!r})")
    root = _REPO if root is None else Path(root)
    checkpoint = root / _DP["checkpoint"]
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if verify and digest != _pinned_hash(name, _DP["checkpoint"]):
        raise ValueError(f"pin changed: {name}: {checkpoint} sha256 {digest[:12]} differs")
    from core.dataset import PushTDataset
    from core.models import ConditionalUnet1D

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stats = PushTDataset(dataset_path=str(root / _DP["dataset"]), pred_horizon=16,
                         obs_horizon=2, action_horizon=8).stats
    net = ConditionalUnet1D(input_dim=2, global_cond_dim=5 * 2, updownsample_type="Conv",
                            sin_embedding_scale=1).to(device)
    net.load_state_dict(torch.load(checkpoint, map_location=device))
    net.eval()
    return Policy(name, net, stats, device, digest)
