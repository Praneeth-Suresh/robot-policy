"""LIBERO trials, with actual reset fingerprints and partial telemetry on failure."""

import random
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from gsp_lab_libero import spaces
from guided_streaming_policy.lab import schema
from guided_streaming_policy.lab.tasks.base import TrialCrashed, TrialRecord

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def parse_condition(condition: Any) -> Any:
    match = re.fullmatch("(libero_spatial|libero_object|libero_goal|libero_10)_([0-9]+)", condition)
    if match is None or int(match[2]) >= 10:
        raise ValueError(f"Unknown LIBERO condition: {condition}")
    return (match[1], int(match[2]))


def rollout(env: Any, policy: Any, raw: Any, request: Any, language: Any) -> Any:  # noqa: C901
    import numpy as np

    steps: list[Any] = []
    latencies: list[float] = []
    reset = schema.sha256_json(np.asarray(env.get_sim_state()).tolist())
    success = False
    video = None
    media: tuple[dict[str, Any], ...] = ()

    def record(reason: Any, truncated: Any = False) -> Any:
        return TrialRecord(
            tuple(steps),
            reset,
            success,
            success,
            truncated,
            reason,
            {
                "inference_seconds": sum(latencies),
                "instruction": language,
                "policy_observation": "two rotated RGB cameras and 8D proprioception",
                "images_recorded": False,
            },
            None,
            ("obs", "action_executed", "reward", "reset_state_fingerprint"),
            media,
        )

    try:
        if request.video_path:
            from guided_streaming_policy.lab.video import FrameRecorder

            video = FrameRecorder(Path(request.video_path), 20.0)
            video.append(spaces.policy_observation(raw)["observation/image"])
        for index in range(int(request.settings["max_steps"])):
            obs = spaces.policy_observation(raw)
            obs["prompt"] = language
            started = perf_counter()
            action = np.asarray(policy(obs), dtype=np.float32)
            latencies.append(perf_counter() - started)
            if (
                action.shape != (7,)
                or not np.isfinite(action).all()
                or (np.abs(action) > 1.00001).any()
            ):
                raise ValueError("Policy must return seven finite LIBERO commands in [-1,1]")
            before = obs["observation/state"].tolist()
            (raw, reward, done, _info) = env.step(action.tolist())
            steps.append(
                {
                    "step": index,
                    "t": index * 0.05,
                    "obs": {"state": before},
                    "action_executed": {"command": action.tolist()},
                    "reward": float(reward),
                }
            )
            success = bool(done)
            if video is not None:
                video.append(spaces.policy_observation(raw)["observation/image"])
            if success:
                break
        if video is not None:
            path = video.close(success, "LIBERO")
            if path is not None:
                media = ({"kind": "video", "uri": str(path)},)
        return record("native_success" if success else "max_steps", not success)
    except Exception as error:
        if video is not None:
            try:
                path = video.close(None, "LIBERO")
                if path is not None:
                    media = ({"kind": "video", "uri": str(path)},)
            except Exception:
                pass
        raise TrialCrashed(str(error), record("crashed")) from error


def run_trial(request: Any) -> Any:
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from gsp_lab_libero.models import load_policy

    (suite_name, task_id) = parse_condition(request.condition)
    if request.seed < 0:
        raise ValueError("LIBERO seed must be nonnegative")
    random.seed(request.seed)
    np.random.seed(request.seed)
    torch.manual_seed(request.seed)
    suite = benchmark.get_benchmark_dict()[suite_name]()
    initial_states = suite.get_task_init_states(task_id)
    if request.seed >= len(initial_states):
        raise ValueError(
            "Seed is the explicit initial-state index; it exceeds the published states"
        )
    task = suite.get_task(task_id)
    policy = load_policy(request.policy, request.settings, suite_name)
    env = OffScreenRenderEnv(
        bddl_file_name=str(
            Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        ),
        camera_heights=256,
        camera_widths=256,
    )
    try:
        env.seed(request.seed)
        env.reset()
        raw = env.set_init_state(initial_states[request.seed])
        for _ in range(10):
            (raw, _, _, _) = env.step([0.0] * 6 + [-1.0])
        return rollout(env, policy, raw, request, task.language)
    finally:
        env.close()
