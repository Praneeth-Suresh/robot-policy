"""Declarative fault injection with ground-truth cause labels (issue #27).

A fault spec is a dict such as ``{"obs_bias": [5, 0, 0, 0, 0], "damping": 0.9}``. Physical
keys become ``PushTEnv`` keyword arguments; observation keys wrap the observation. The
cause is written to each episode as booleans named ``cause_<fault>`` so the gate can score
by cause (``subset``) and a diagnoser's calibration can be checked.
"""

import numpy as np

__all__ = ["FAULT_KEYS", "split_fault", "cause_labels", "FaultyObservation",
           "brier_score", "expected_calibration_error"]

OBS_KEYS = ("obs_bias", "obs_noise")
ENV_KEYS = ("damping", "contact_friction", "block_cog", "block_mass", "goal_pose",
            "obstacle", "agent_force_limit", "agent_max_speed", "agent_mass", "restitution")
FAULT_KEYS = frozenset(OBS_KEYS + ENV_KEYS)


def split_fault(fault):
    """Return ``(env_kwargs, obs_fault)`` for a fault spec, refusing unknown keys."""
    unknown = sorted(set(fault) - FAULT_KEYS)
    if unknown:
        raise ValueError(f"Unknown fault key(s) {unknown}; valid keys: {sorted(FAULT_KEYS)}")
    return ({k: v for k, v in fault.items() if k in ENV_KEYS},
            {k: v for k, v in fault.items() if k in OBS_KEYS})


def cause_labels(fault):
    """Boolean ``cause_<key>`` labels for every injected fault; ``cause_none`` if clean."""
    labels = {f"cause_{key}": True for key in sorted(fault)}
    return labels or {"cause_none": True}


class FaultyObservation:
    """Wrap an env: ``reset``/``step`` return observations with bias and Gaussian noise.

    The true observation is kept as ``true_obs``; the noise stream is seeded, so a rerun
    sees the same corrupted observations. Everything else is delegated to the env.
    """

    def __init__(self, env, obs_bias=None, obs_noise=0.0, seed=0):
        self._env = env
        self._bias = None if obs_bias is None else np.asarray(obs_bias, dtype=float)
        self._noise = float(obs_noise)
        self._rng = np.random.default_rng(seed)
        self.true_obs = None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _corrupt(self, obs):
        self.true_obs = np.asarray(obs, dtype=float)
        seen = self.true_obs.copy()
        if self._bias is not None:
            seen = seen + self._bias
        if self._noise:
            seen = seen + self._rng.normal(0.0, self._noise, size=seen.shape)
        return seen

    def reset(self, *args, **kwargs):
        obs, info = self._env.reset(*args, **kwargs)
        return self._corrupt(obs), info

    def step(self, action):
        obs, *rest = self._env.step(action)
        return (self._corrupt(obs), *rest)


def brier_score(probabilities, outcomes):
    """Mean squared error of predicted probabilities against 0/1 outcomes."""
    p, y = np.asarray(probabilities, float), np.asarray(outcomes, float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probabilities, outcomes, bins=10):
    """Weighted gap between confidence and accuracy over equal-width bins."""
    p, y = np.asarray(probabilities, float), np.asarray(outcomes, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)
