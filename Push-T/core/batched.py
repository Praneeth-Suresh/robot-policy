"""Lock-step vectorised rollout for sweeps (issue #11).

One batched denoising call serves every unfinished env at each replan, so N episodes
cost far less than N sequential ones (batch 16 is about 3x one sample on CPU).
Each env keeps its own seed, observation history and chunk; the result per seed is a
plain dict. Episodes are NOT bit-identical to the sequential runners: noise comes from one
shared generator. Compare runs of this runner with each other, not with sequential ones.
"""

import collections

import numpy as np

from core.pusht_env import PushTEnv

__all__ = ["run_lockstep"]

_OBS_HORIZON = 2
_ACTION_HORIZON = 8


def run_lockstep(policy, seeds, max_steps=300, sampler="ddpm", num_inference_steps=None,
                 seed=0, env_kwargs=None):
    """Roll out ``policy`` on one env per seed. Returns a list of result dicts in seed order:
    ``{"seed", "success", "max_coverage", "steps", "sampler", "num_inference_steps"}``."""
    envs, histories = [], []
    for s in seeds:
        env = PushTEnv(**(env_kwargs or {}))
        env.seed(int(s))
        obs, _ = env.reset()
        envs.append(env)
        histories.append(collections.deque([obs] * _OBS_HORIZON, maxlen=_OBS_HORIZON))
    results = [{"seed": int(s), "success": False, "max_coverage": 0.0, "steps": 0,
                "sampler": sampler,
                "num_inference_steps": policy.describe(sampler, num_inference_steps)[
                    "num_inference_steps"]} for s in seeds]
    active = list(range(len(envs)))
    replan = 0
    while active and max(results[i]["steps"] for i in active) < max_steps:
        batch = np.stack([np.stack(histories[i]) for i in active])
        chunks = policy.sample(batch, n=1, seed=seed + replan, sampler=sampler,
                               num_inference_steps=num_inference_steps)[:, 0]
        replan += 1
        for slot, i in enumerate(list(active)):
            for action in chunks[slot, _OBS_HORIZON - 1:_OBS_HORIZON - 1 + _ACTION_HORIZON]:
                obs, reward, done, _, _ = envs[i].step(action)
                histories[i].append(obs)
                results[i]["steps"] += 1
                # reward = clip(coverage / 0.95, 0, 1); coverage is recovered from it
                results[i]["max_coverage"] = max(results[i]["max_coverage"], float(reward) * 0.95)
                if done:
                    results[i]["success"] = True
                    active.remove(i)
                    break
                if results[i]["steps"] >= max_steps:
                    active.remove(i)
                    break
    return results
