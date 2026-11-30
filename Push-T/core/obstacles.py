"""Dynamic obstacle motion and the shared collision constants for Push-T.

Importing this module has no side effects: it needs only numpy and math, builds
no environment, loads no dataset and no checkpoint.

Units: every position and radius here is in env window units (0-512), the
coordinates of ``PushTEnv`` actions. Normalised action space is [-1, 1] over
roughly the same 512 range, so a normalised length ``r`` is ``r * 256`` env units.
"""

import math

import numpy as np

__all__ = [
    "TRAIN_NORM_R", "PHYSICAL_RADIUS", "COLLISION_THRESHOLD",
    "DynamicObstacleManager", "PhaseTracker", "phase_reached", "unnormalize_data",
]

TRAIN_NORM_R = 0.06  # obstacle radius in normalised action units
PHYSICAL_RADIUS = TRAIN_NORM_R * 256.0  # env units (~15.36); half-range 256 = 512 / 2
# env units (~30.72). The sum of the agent and obstacle radii, which are equal by
# construction here. It is a proxy distance, not the pymunk agent radius (15).
COLLISION_THRESHOLD = PHYSICAL_RADIUS * 2.0


class PhaseTracker:
    """Task-phase state for obstacle triggers, fed from ``env.step`` results.

    ``state`` is a dict with ``contact`` (the pusher touched the block this step),
    ``block_displacement`` (env units moved from the reset pose) and ``coverage``
    (about reward * 0.95, the success threshold).
    """

    SUCCESS_THRESHOLD = 0.95

    def __init__(self, info):
        self._start = self._block_xy(info)
        self.state = {"contact": False, "block_displacement": 0.0, "coverage": 0.0}

    @staticmethod
    def _block_xy(info):
        pose = info.get("block_pose") if isinstance(info, dict) else None
        return None if pose is None else np.asarray(pose[:2], dtype=float)

    def observe(self, info, reward=None):
        block = self._block_xy(info)
        if block is not None and self._start is not None:
            self.state["block_displacement"] = float(np.linalg.norm(block - self._start))
        if isinstance(info, dict):
            self.state["contact"] = info.get("n_contacts", 0) > 0
        if reward is not None:
            self.state["coverage"] = float(reward) * self.SUCCESS_THRESHOLD
        return self.state


def phase_reached(trigger, step_idx, phase):
    """True when ``trigger`` fires. Forms: ``{"step": n}``, ``{"contact": True}``,
    ``{"block_displacement": d}`` (at least d env units), ``{"coverage": c}`` (at least c)."""
    if trigger is None:
        return True
    if "step" in trigger:
        return step_idx >= trigger["step"]
    phase = phase or {}
    if "contact" in trigger:
        return bool(trigger["contact"]) and bool(phase.get("contact", False))
    for key in ("block_displacement", "coverage"):
        if key in trigger:
            return phase.get(key, 0.0) >= trigger[key]
    raise ValueError(f"Unknown obstacle trigger {trigger!r}")


def unnormalize_data(ndata, stats):
    """Map [-1, 1] data back to env units; same formula as the policy dataset."""
    ndata = (ndata + 1) / 2
    return ndata * (stats["max"] - stats["min"]) + stats["min"]


class DynamicObstacleManager:
    def __init__(self, mode, start_pos_norm=None, baseline_traj=None, dt=0.05, vis_scale=1.0, seed=None,
                 action_stats=None, *, sine_amp=40.0, sine_freq=0.03, chase_speed=1.0,
                 chase_turn_rate=0.4, travel_duration=50, anchor_idx=60, intercept_idx=90,
                 trigger=None):
        # Motion parameters are in env units per control step (speed) or steps. The defaults
        # are the values the pinned experiments used. ``trigger`` (see PhaseTracker) holds the
        # obstacle at its spawn point until the task reaches that phase.
        self.mode = mode
        self.dt = dt
        self.vis_scale = vis_scale
        
        
        self.sine_amp = float(sine_amp)
        self.sine_freq = float(sine_freq)

        self.goal_center = np.array([256.0, 256.0]) 
        self.safe_radius = 300.0  
        
        # Mode 3: Chase 
        self.chase_speed = float(chase_speed)
        self.chase_turn_rate = float(chase_turn_rate)
        self.trigger = trigger
        self.fired_step = 0 if trigger is None else None
        
        if seed is None:
            seed = 42
        self.rng = np.random.RandomState(seed)
        
        if start_pos_norm is not None:
            if action_stats is None:
                raise ValueError('start_pos_norm needs action_stats to convert to env units')
            self.pos = unnormalize_data(np.array(start_pos_norm), action_stats)
        else:
            self.pos = np.zeros(2)

        if self.mode == 3:
            self.pos = self.rng.uniform(50.0, 460.0, size=2)

        self.velocity = np.zeros(2)
        self.baseline_traj = baseline_traj
        
        
        self.target_intercept_pt = None
        self.steps_to_impact = 0

        if self.mode == 2 and self.baseline_traj is not None:
            intercept_idx = min(len(self.baseline_traj) - 1, int(intercept_idx))
            self.target_intercept_pt = self.baseline_traj[intercept_idx]
            
            offset = np.array([60.0, 60.0]) 
            self.pos = self.target_intercept_pt + offset 
            self.steps_to_impact = intercept_idx + 1
            
            self.travel_duration = int(travel_duration)
            
            self.velocity = (self.target_intercept_pt - self.pos) / self.travel_duration
            # self.velocity = (self.target_intercept_pt - self.pos) / self.steps_to_impact

        if self.mode == 1 and self.baseline_traj is not None:
            mid_idx = min(len(self.baseline_traj) - 1, int(anchor_idx))
            self.anchor_pos = self.baseline_traj[mid_idx]
            p1 = self.baseline_traj[max(0, mid_idx-5)]
            p2 = self.baseline_traj[min(len(self.baseline_traj)-1, mid_idx+5)]
            tangent = p2 - p1
            tangent /= (np.linalg.norm(tangent) + 1e-6)
            self.perp_vec = np.array([-tangent[1], tangent[0]]) 

        self._enforce_spawn_safety()

        self.start_pos = self.pos.copy()

    def _enforce_spawn_safety(self):
        dist = np.linalg.norm(self.pos - self.goal_center)
        if dist < self.safe_radius:
            # print(f"[ObstacleManager] Relocating from Goal area...")
            if dist < 1e-6:
                direction = np.array([1.0, 0.0])
            else:
                direction = (self.pos - self.goal_center) / dist
            
            new_dist = self.safe_radius + 20.0
            self.pos = self.goal_center + direction * new_dist
            self.pos = np.clip(self.pos, 10, 502)

    def update(self, step_idx, agent_pos_real=None, phase=None):
        if self.fired_step is None:
            if phase_reached(self.trigger, step_idx, phase):
                self.fired_step = step_idx
            else:
                return self.pos
        step_idx = step_idx - self.fired_step  # the scripted motion starts at the trigger
        if self.mode == 0: # Static
            return self.pos

        elif self.mode == 1:
            val = math.sin(step_idx * self.sine_freq)
            self.pos = self.anchor_pos + self.sine_amp * val * self.perp_vec

        elif self.mode == 2:
            dist_to_target = np.linalg.norm(self.target_intercept_pt - self.pos)
            
            if dist_to_target < 2.0 or step_idx > self.steps_to_impact:
                self.velocity = np.zeros(2)
            
            self.pos += self.velocity
            
        elif self.mode == 3:
            if agent_pos_real is not None:
                vec_to_agent = agent_pos_real - self.pos
                dist = np.linalg.norm(vec_to_agent)
                
                if dist > 1e-1:
                    desired_velocity = (vec_to_agent / dist) * self.chase_speed
                    self.velocity = (1 - self.chase_turn_rate) * self.velocity + \
                                    self.chase_turn_rate * desired_velocity
                    self.pos += self.velocity
                else:
                    self.velocity *= 0.8

        return self.pos
