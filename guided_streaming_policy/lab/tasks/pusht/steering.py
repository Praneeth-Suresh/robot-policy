"""Custom trial callable for DP baselines, ITPS PR, and DynaGuide adapters.

The base checkpoint stays pinned. Steering artifacts require explicit content
hashes in comparison overrides. This is an unregistered-policy lab callable.
"""

import importlib
from pathlib import Path
from typing import Any

from guided_streaming_policy.lab import schema
from guided_streaming_policy.lab.tasks.base import TrialCrashed, TrialRecord
from guided_streaming_policy.lab.tasks.pusht.runner import RecordingEnv, working_directory

__all__ = ["run_trial"]


def _execute(recorder: Any, selector: Any, settings: Any, seed: int, max_steps: int) -> bool:
    obs, _ = recorder.reset()
    history = [obs, obs]
    pending: list[Any] = []
    for step in range(max_steps):
        if not pending:
            image = recorder.render(mode="rgb_array") if settings["method"] == "dynaguide" else None
            chunk = selector(history, seed * 10000 + step, image)
            pending.extend(chunk[1:9])
        obs, _, terminated, _, _ = recorder.step(pending.pop(0))
        history = [history[-1], obs]
        if terminated:
            return True
    return False


def _record(recorder: Any, success: Any, settings: Any) -> TrialRecord:
    segment = recorder.segments[0]
    return TrialRecord(
        tuple(segment.steps),
        schema.sha256_json([round(float(v), 6) for v in segment.reset_obs]),
        success,
        bool(success),
        success is False,
        "crashed" if success is None else "coverage_reached" if success else "max_steps",
        {
            "method": settings["method"],
            "steering_inputs": dict(settings),
            "obstacle_metrics": "not collected by this adapter",
        },
        None,
        ("obs", "action_executed", "reward", "reset_state_fingerprint"),
    )


def run_trial(request: Any) -> TrialRecord:
    """Execute one static Push-T trial with frozen interaction/dynamics artifacts."""
    if request.condition != "static":
        raise ValueError("Steering adapter currently supports only static Push-T")
    settings = request.settings
    max_steps = int(settings.get("max_steps", 300))
    if (
        max_steps < 1
        or int(settings.get("n_samples", 1)) < 1
        or not 1 <= int(settings.get("denoising_steps", 20)) <= 100
    ):
        raise ValueError("max_steps, n_samples and denoising_steps must be valid positive counts")
    recorder, env = None, None
    try:
        with working_directory(Path(__file__).resolve().parents[4]):
            policy_api = importlib.import_module("core.policy_api")
            environment = importlib.import_module("core.pusht_env")
            steering = importlib.import_module("core.steering")
            selector = steering.make_selector(
                policy_api.load_policy(device=settings.get("device", "cpu")), settings
            )
            env = environment.PushTEnv()
            recorder = RecordingEnv(env, 0.1)
            env.seed(request.seed)
            success = _execute(recorder, selector, settings, request.seed, max_steps)
            return _record(recorder, success, settings)
    except Exception as error:
        partial = _record(recorder, None, settings) if recorder and recorder.segments else None
        raise TrialCrashed(str(error), partial) from error
    finally:
        if env is not None:
            env.close()
