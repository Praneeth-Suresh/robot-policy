"""Workspace rotations as a symmetry of Push-T (issue #29).

The pinned policies condition on agent and block pose only, and the goal pose is fixed
at (256, 256, pi/4), so a different goal is out of support. The arena is a square
(walls from 5 to 506, centre 255.5) and the physics is rotation invariant, so rotating the
whole scene by a multiple of 90 degrees about the arena centre maps a valid episode to a
valid episode with a rotated goal. That gives two exact tools, both tested by simulating:

* ``CanonicalPolicy``: serve a rotated goal with the unchanged weights, by rotating what
  the policy sees into the canonical frame and rotating its actions back.
* ``rotate_states`` / ``rotate_actions``: turn the demonstrations into demonstrations for
  the rotated goal, as fine-tuning data (see ``core/finetune.py``).

Only multiples of 90 degrees are exact: other angles do not map the walls onto themselves.
A goal that is not a rotation of the canonical goal (a different position, say) is not
reachable by this symmetry; it needs a goal-conditioned retrain.
"""

import numpy as np

__all__ = ["CENTER", "rotate_points", "rotate_states", "rotate_actions", "rotated_goal_pose",
           "CanonicalPolicy"]

CENTER = np.array([255.5, 255.5])
CANONICAL_GOAL = np.array([256.0, 256.0, np.pi / 4])


def rotate_points(points, quarter_turns):
    """Rotate (..., 2) points about the arena centre by ``quarter_turns`` * 90 degrees."""
    angle = (quarter_turns % 4) * np.pi / 2
    c, s = round(np.cos(angle)), round(np.sin(angle))  # exact for quarter turns
    matrix = np.array([[c, -s], [s, c]], dtype=float)
    points = np.asarray(points, dtype=float)
    return (points - CENTER) @ matrix.T + CENTER


def rotate_states(states, quarter_turns):
    """Rotate (..., 5) states: agent xy, block xy, block angle (kept in [0, 2 pi))."""
    states = np.asarray(states, dtype=float)
    out = states.copy()
    out[..., 0:2] = rotate_points(states[..., 0:2], quarter_turns)
    out[..., 2:4] = rotate_points(states[..., 2:4], quarter_turns)
    out[..., 4] = np.mod(states[..., 4] + (quarter_turns % 4) * np.pi / 2, 2 * np.pi)
    return out


def rotate_actions(actions, quarter_turns):
    """Actions are target positions, so they rotate like points."""
    return rotate_points(actions, quarter_turns)


def rotated_goal_pose(quarter_turns):
    """The goal pose the rotated scene has; pass it as ``PushTEnv(goal_pose=...)``."""
    pose = CANONICAL_GOAL.copy()
    pose[0:2] = rotate_points(pose[0:2], quarter_turns)
    pose[2] = np.mod(pose[2] + (quarter_turns % 4) * np.pi / 2, 2 * np.pi)
    return pose


class CanonicalPolicy:
    """Wrap a Policy (``core.policy_api``) so it can act in a scene rotated by ``quarter_turns``.

    Observations are rotated back into the canonical frame before sampling, and the sampled
    chunks are rotated forward. With ``quarter_turns=0`` it is the identity.
    """

    def __init__(self, policy, quarter_turns):
        self._policy = policy
        self.quarter_turns = int(quarter_turns)

    def sample(self, obs_history, *args, **kwargs):
        canonical = rotate_states(obs_history, -self.quarter_turns)
        chunks = self._policy.sample(canonical, *args, **kwargs)
        return rotate_actions(chunks, self.quarter_turns)

    def __getattr__(self, name):
        return getattr(self._policy, name)
