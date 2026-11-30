"""Fine-tune the pinned Push-T diffusion policy (issues #25, #29).

``train_steps`` is the entry point for "a few gradient steps between episodes": it takes
a network, raw (obs, action) windows (env units), the pinned normalisation statistics, and
runs DDPM noise-prediction training with EMA, exactly the loss of ``train/train_dp.py``.
``finetune_from_checkpoint`` wraps it for a demo subset, optionally rotated by a quarter-turn
symmetry (``core/symmetry.py``) and optionally training only LoRA adapters. The base
checkpoint on disk is never overwritten; callers choose the output path.
"""

import copy

import numpy as np
import torch
from torch import nn

from core import adapters
from core.symmetry import rotate_actions, rotate_states
from core.dataset import normalize_data

__all__ = ["train_steps", "finetune_from_checkpoint", "demo_windows"]


def _scheduler():
    from core.policy_api import make_scheduler
    return make_scheduler("ddpm")


def train_steps(net, windows, stats, steps, lr=1e-4, batch_size=64, seed=0, lora_rank=None,
                ema_power=0.75, device=None):
    """Run ``steps`` gradient steps in place; returns ``(losses, ema_net)``.

    With ``lora_rank`` the base weights are frozen and only adapters train (the adapters
    stay in ``net`` so they can be merged with ``adapters.merge_lora``). ``ema_net`` is a copy
    holding the exponential moving average of the trained weights.
    """
    device = torch.device(device or next(net.parameters()).device)
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    if lora_rank:
        adapters.add_lora(net, rank=lora_rank)
        params = adapters.lora_parameters(net)
    else:
        params = [p for p in net.parameters() if p.requires_grad]
    obs = torch.from_numpy(normalize_data(windows["obs"], stats["obs"])).float()
    act = torch.from_numpy(normalize_data(windows["action"], stats["action"])).float()
    scheduler = _scheduler()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-6)
    ema = copy.deepcopy(net).eval()
    losses = []
    net.train()
    for step in range(steps):
        index = torch.randint(0, len(obs), (min(batch_size, len(obs)),), generator=generator)
        nobs, naction = obs[index].to(device), act[index].to(device)
        noise = torch.randn(naction.shape, device=device)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (len(index),),
                          device=device).long()
        noisy = scheduler.add_noise(naction, noise, t)
        loss = nn.functional.mse_loss(net(noisy, t, global_cond=nobs.flatten(start_dim=1)), noise)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        decay = min(1 - (1 + step / 1.0) ** -ema_power, 0.9999)
        with torch.no_grad():
            for e, p in zip(ema.parameters(), net.parameters(), strict=True):
                e.mul_(decay).add_(p.detach(), alpha=1 - decay)
        losses.append(loss.item())
    net.eval()
    return losses, ema


def demo_windows(dataset_path, episodes, quarter_turns=0, obs_horizon=2, pred_horizon=16,
                 action_horizon=8):
    """Raw windows from chosen demonstration episodes, rotated for a rotated goal.

    ``episodes`` are indices into the 206 recorded episodes (see
    ``docs/datasets/pusht_cchi_v7_replay.episodes.csv``).
    """
    import zarr

    from core.replay import RolloutBuffer
    root = zarr.open(str(dataset_path), "r")
    states, actions = root["data"]["state"][:], root["data"]["action"][:]
    ends = root["meta"]["episode_ends"][:]
    buffer, start = RolloutBuffer(), 0
    for index, end in enumerate(ends):
        if index in set(episodes):
            s, a = states[start:end], actions[start:end]
            s, a = rotate_states(s, quarter_turns), rotate_actions(a, quarter_turns)
            buffer.record_episode(s, a, s, np.zeros(len(s)), {"source_episode": index})
        start = end
    return buffer.windows(obs_horizon, pred_horizon, action_horizon)


def finetune_from_checkpoint(checkpoint, dataset_path, episodes, steps, out_path,
                             quarter_turns=0, lr=1e-4, lora_rank=None, seed=0, device="cpu"):
    """Fine-tune from ``checkpoint`` on demo ``episodes``; writes the EMA weights to
    ``out_path`` (never over ``checkpoint``) and returns the loss list."""
    from pathlib import Path

    from core.dataset import PushTDataset
    from core.models import ConditionalUnet1D
    if Path(out_path).resolve() == Path(checkpoint).resolve():
        raise ValueError("out_path must differ from the pinned checkpoint")
    stats = PushTDataset(dataset_path=str(dataset_path), pred_horizon=16, obs_horizon=2,
                         action_horizon=8).stats
    net = ConditionalUnet1D(input_dim=2, global_cond_dim=10, updownsample_type="Conv",
                            sin_embedding_scale=1).to(device)
    net.load_state_dict(torch.load(checkpoint, map_location=device))
    windows = demo_windows(dataset_path, episodes, quarter_turns)
    losses, ema = train_steps(net, windows, stats, steps, lr=lr, seed=seed, lora_rank=lora_rank,
                              device=device)
    if lora_rank:
        adapters.merge_lora(ema)
    torch.save(ema.state_dict(), out_path)
    return losses
