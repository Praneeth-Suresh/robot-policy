"""Record every reset and step of a Robomimic runner by proxying its `wrapper` global.

The runners are scripts: each inference module keeps the environment wrapper in a module
global named `wrapper` and calls `wrapper.reset()` and `wrapper.step(action)`. The worker
swaps that global for a `RecordingWrapper` around the call and restores it afterwards, so no
file under `Robomimic/` changes and an unrecorded run takes exactly the code path it always
did. This module has no heavy imports: values are converted with `float()` and `tolist()`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from gsp_lab_robomimic import spaces
from guided_streaming_policy.lab import schema

__all__ = ["RecordingWrapper", "Segment", "reset_fingerprint", "physical_contacts"]

_PROPRIOCEPTION_VALUES = 9  # eef_pos 3, eef_quat 4, gripper_qpos 2
_FINGERPRINT_DECIMALS = 6
_TIME_DECIMALS = 6


@dataclass
class Segment:
    """One reset and the steps after it."""

    fingerprint: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    terminated: bool = False


def _plain(values: Any) -> list[float]:
    return [float(value) for value in (values.tolist() if hasattr(values, "tolist") else values)]


def reset_fingerprint(
    observation: Sequence[float], state: Sequence[float], geometry: Sequence[float] = (),
) -> str:
    """Hash reset observation, simulator state, and any physical scene geometry."""
    rounded = [[round(float(value), _FINGERPRINT_DECIMALS) for value in part]
               for part in (observation, state)]
    if geometry:
        rounded.append([round(float(value), _FINGERPRINT_DECIMALS) for value in geometry])
    return schema.sha256_json(rounded)


def _reseed_environment(wrapper: Any, seed: int) -> None:
    """Make the simulator's own generator follow the cell's seed.

    Robosuite 1.5 draws object and robot placement from `env.rng`, a numpy `Generator` built
    at construction (`robosuite/environments/base.py:142`). The runners seed only the global
    numpy state (`Robomimic/core/robomimic_env.py:107-125`, written for older Robosuite), so
    without this a seed does not determine the start state. The generator is reset in place,
    because the placement samplers hold a reference to the same object.
    """
    generator = getattr(getattr(wrapper.env, "env", None), "rng", None)
    if generator is not None:
        bit_generator = generator.bit_generator
        bit_generator.state = type(bit_generator)(seed).state


def _success(info: Any) -> bool:
    flag = info.get("is_success") if isinstance(info, dict) else None
    return bool(flag.get("task")) if isinstance(flag, dict) else False


def physical_contacts(sim: Any) -> list[dict[str, str]]:
    """Return MuJoCo contacts involving a physical clutter geometry."""
    contacts = []
    for index in range(sim.data.ncon):
        contact = sim.data.contact[index]
        names = [sim.model.geom_id2name(int(item)) or "" for item in (contact.geom1, contact.geom2)]
        for index in (0, 1):
            if names[index].startswith("gsp_clutter_"):
                contacts.append({"obstacle": names[index], "other": names[1 - index]})
    return contacts


class RecordingWrapper:
    """Delegate to the real wrapper and keep one `Segment` per reset."""

    def __init__(self, wrapper: Any, condition: str) -> None:
        self._wrapper = wrapper
        self._condition = condition
        self._observation: list[float] = []
        self._seed: int | None = None
        self.capture: Any = None
        self.segments: list[Segment] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapper, name)

    def seed(self, seed: int) -> Any:
        """Remember the cell's seed and pass it on to the runner's own wrapper."""
        self._seed = seed
        return self._wrapper.seed(seed)

    def reset(self) -> Any:
        """Reset the environment and start a segment fingerprinted by the actual start state."""
        if self._seed is not None:
            _reseed_environment(self._wrapper, self._seed)
        observation = self._wrapper.reset()
        self._observation = _plain(observation)
        state = _plain(self._wrapper.env.get_state()["states"])
        geometry = []
        if self._condition.endswith("_hard"):
            model = self._wrapper.sim.model
            for index in (0, 1):
                geom = model.geom_name2id(f"gsp_clutter_{index}")
                geometry.extend(_plain(model.geom_pos[geom]))
                geometry.extend(_plain(model.geom_size[geom]))
        self.segments.append(Segment(reset_fingerprint(self._observation, state, geometry)))
        if self.capture is not None:
            self.capture(self._wrapper.render())
        return observation

    def step(self, action: Any) -> Any:
        """Delegate one control step; record the observation before it, the action and reward."""
        if not self.segments:
            raise RuntimeError("Cannot record a step before a successful reset")
        segment = self.segments[-1]
        before, command = self._observation, _plain(action)
        result = self._wrapper.step(action)
        observation, reward, done, info = result
        width = len(before) - _PROPRIOCEPTION_VALUES
        index = len(segment.steps)
        step_info: dict[str, Any] = {"is_success": _success(info)}
        if self._condition.endswith("_hard"):
            step_info["physical_contacts"] = physical_contacts(self._wrapper.sim)
        segment.steps.append({
            "step": index, "t": round(index * spaces.CONTROL_DT_SECONDS, _TIME_DECIMALS),
            "obs": spaces.observation_record(
                self._condition, before[:width], before[width:width + 3],
                before[width + 3:width + 7], before[width + 7:width + 9]),
            "action_executed": spaces.action_record(command),
            "reward": float(reward), "info": step_info,
        })
        segment.terminated = bool(done)
        self._observation = _plain(observation)
        if self.capture is not None:
            self.capture(self._wrapper.render())
        return result
