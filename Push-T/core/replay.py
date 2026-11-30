"""Rollout replay buffer (issue #25): log (obs, action, next_obs, coverage) transitions.

``record_episode`` stores one rollout; ``save``/``load`` keep it as one ``.npz`` (no
pickles). ``windows`` cuts the stored episodes into the (observation history, action chunk)
pairs the diffusion policy trains on, with the same padding as the demonstration dataset.
"""

import numpy as np

from guided_streaming_policy.core.sequence import create_sequence_pointers, extract_sequence

__all__ = ["RolloutBuffer"]


class RolloutBuffer:
    def __init__(self):
        self._obs, self._act, self._next, self._cov = [], [], [], []
        self.episode_ends = []
        self.episode_meta = []

    def record_episode(self, obs, actions, next_obs, coverage, meta=None):
        """Append one episode; all arrays have one row per control step."""
        obs, actions = np.asarray(obs, float), np.asarray(actions, float)
        next_obs, coverage = np.asarray(next_obs, float), np.asarray(coverage, float)
        if not len(obs) == len(actions) == len(next_obs) == len(coverage) > 0:
            raise ValueError("obs, actions, next_obs and coverage need the same non-zero length")
        self._obs.append(obs), self._act.append(actions)
        self._next.append(next_obs), self._cov.append(coverage)
        self.episode_ends.append((self.episode_ends[-1] if self.episode_ends else 0) + len(obs))
        self.episode_meta.append(dict(meta or {}))

    def __len__(self):
        return self.episode_ends[-1] if self.episode_ends else 0

    def arrays(self):
        return {"obs": np.concatenate(self._obs), "action": np.concatenate(self._act),
                "next_obs": np.concatenate(self._next), "coverage": np.concatenate(self._cov),
                "episode_ends": np.asarray(self.episode_ends)}

    def final_coverage(self):
        return [float(c[-1]) for c in self._cov]

    def windows(self, obs_horizon=2, pred_horizon=16, action_horizon=8, episodes=None):
        """Raw (not normalised) ``{"obs": (N, To, 5), "action": (N, Tp, 2)}`` training pairs."""
        data = self.arrays()
        ends = data["episode_ends"]
        keep = set(range(len(ends)) if episodes is None else episodes)
        pointers = create_sequence_pointers(
            episode_ends=ends, sequence_length=pred_horizon, pad_before=obs_horizon - 1,
            pad_after=action_horizon - 1)
        episode_of = np.searchsorted(ends, np.array([p.buffer_start_idx for p in pointers]),
                                     side="right")
        obs, act = [], []
        for pointer, episode in zip(pointers, episode_of, strict=True):
            if episode not in keep:
                continue
            sample = extract_sequence({"obs": data["obs"], "action": data["action"]},
                                      pred_horizon, pointer)
            obs.append(sample["obs"][:obs_horizon]), act.append(sample["action"])
        if not obs:
            raise ValueError("no training windows: no such episodes in the buffer")
        return {"obs": np.stack(obs), "action": np.stack(act)}

    def save(self, path):
        np.savez_compressed(path, **self.arrays())

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        buffer = cls()
        start = 0
        for end in data["episode_ends"]:
            buffer.record_episode(data["obs"][start:end], data["action"][start:end],
                                  data["next_obs"][start:end], data["coverage"][start:end])
            start = end
        return buffer
