"""Worker process: run one trial with the unmodified research scripts and save the record.

Started by `trial.py` as `python -m gsp_lab_robomimic.worker REQUEST.json RESULT.json` with
`TASK` set and the current directory at `Robomimic/`. One worker serves one trial, because the
research modules read `TASK` once at import and keep the environment in module globals.

SI follows `Robomimic/run_trial.py:28-36`. CCG and STEG follow the loop body of
`run_experiment_100_trials` (`inference_ccg.py:366-413`, `inference_steg.py:468-512`): an
unguided pass of the seed, an obstacle point taken from it, then the guided pass, which is the
recorded episode. The loop is repeated here because it is a script body, not a function.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from gsp_lab_robomimic.outcome import obstacle_geometry, trial_record
from gsp_lab_robomimic.recording import RecordingWrapper
from guided_streaming_policy.lab.tasks.base import TrialCrashed, TrialRecord

__all__ = ["SeedSkipped", "main", "place_obstacle"]

_MODULES = {"robomimic/si": "inference.inference_si", "robomimic/ccg": "inference.inference_ccg",
            "robomimic/steg": "inference.inference_steg"}
_MIN_TRAJECTORY = 10
_OBSTACLE_WINDOW = (0.02, 0.04)  # inference_ccg.py:382-383
_STEG_OFFSET_XY = 0.02  # inference_steg.py:494


def scene_geometry(
    condition: str, seed: int, virtual: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Attach physical scene geometry to any existing virtual guidance obstacle."""
    if condition not in ("can_hard", "square_hard"):
        return virtual
    items = [] if virtual is None else list(virtual["obstacles"])
    scenarios = importlib.import_module("core.scenarios")
    for item in scenarios.obstacles(condition, seed):
        items.append({"id": item["id"], "kind": "physical_cylinder",
                      "position": item["position"], "radius": item["radius"],
                      "frame": "robosuite_world", "units": "m",
                      "source": f"seeded physical cylinder; height={item['height']} m"})
    return {"obstacles": items}


class SeedSkipped(Exception):
    """The runner would skip this seed: its unguided rollout gives no obstacle placement."""


def _seed(seed: int, wrapper: Any) -> None:
    import random

    import numpy
    import torch

    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    wrapper.seed(seed)


def place_obstacle(trajectory: Any, offset_xy: float, offset_z: float, dtype: Any) -> Any:
    """Choose the obstacle point exactly as the runners' loop does (same random calls)."""
    import numpy

    length = len(trajectory)
    if length < _MIN_TRAJECTORY:
        raise SeedSkipped(f"the unguided rollout has only {length} recorded positions")
    start, end = int(length * _OBSTACLE_WINDOW[0]), int(length * _OBSTACLE_WINDOW[1])
    if start >= end:
        end = start + 1
    base = trajectory[numpy.random.randint(start, end)]
    jitter = numpy.random.uniform(-offset_xy, offset_xy, size=2)
    return base + numpy.array([jitter[0], jitter[1], offset_z], dtype=dtype)


def _run_si(module: ModuleType, recorder: RecordingWrapper, request: dict[str, Any]) -> TrialRecord:
    _seed(request["seed"], recorder)
    recorder.capture = request.get("_capture")
    rewards, _images = module.run_si_inference(
        float(request["settings"]["sigma_infer"]), f"SI seed {request['seed']}",
        render=False, save_path=None)
    return trial_record(recorder.segments[-1], max(rewards) if rewards else 0.0, {},
                        scene_geometry(request["condition"], request["seed"], None))


def _unguided_pass(module: ModuleType, policy: str, seed: int, critic: str) -> tuple[float, Any]:
    if policy == "robomimic/ccg":
        _, maximum, trajectory, _ = module.run_ccg_phys_vis_inference(
            obstacle_pos_phys=None, critic_model_path=critic, guidance_scale=0.0, seed=seed,
            collect_trajectory=True)
    else:
        _, maximum, trajectory, _ = module.run_ssip_teg_inference(
            obstacle_pos_phys=None, guidance_scale=0.0, seed=seed, collect_trajectory=True,
            render=False)
    return float(maximum), trajectory


def _guided_pass(
    module: ModuleType, policy: str, request: dict[str, Any], obstacle: Any, critic: str,
) -> tuple[float, bool]:
    settings, seed = request["settings"], request["seed"]
    if policy == "robomimic/ccg":
        _, maximum, _, collided = module.run_ccg_phys_vis_inference(
            obstacle_pos_phys=obstacle, critic_model_path=critic,
            guidance_scale=float(settings["guidance_scale"]), power_k=float(settings["power_k"]),
            activation_dist=float(settings["activation_dist"]), seed=seed,
            collect_trajectory=False, render=False)
    else:
        _, maximum, _, collided = module.run_ssip_teg_inference(
            obstacle_pos_phys=obstacle, guidance_scale=float(settings["guidance_scale"]),
            activation_dist=float(settings["activation_dist"]),
            N_ensemble=int(settings["N_ensemble"]),
            update_interval=int(settings["update_interval"]),
            K_horizon=int(settings["K_horizon"]), seed=seed, collect_trajectory=False,
            render=False)
    return float(maximum), bool(collided)


def _placement(module: ModuleType, policy: str) -> tuple[str, float, float, Any]:
    """Return the critic path, the x-y and z offsets and the array dtype each runner uses."""
    import numpy

    if policy != "robomimic/ccg":
        return "", _STEG_OFFSET_XY, 0.0, numpy.float64
    config = module._task_cfg(module._infer_task_name_from_dataset_path(module.dataset_path))
    return (str(config["critic_checkpoint_path"]), float(config["obstacle_offset_xy"]),
            float(config["obstacle_offset_z"]), numpy.float32)


def _run_obstacle(
    module: ModuleType, recorder: RecordingWrapper, request: dict[str, Any],
) -> TrialRecord:
    import numpy

    policy, seed = request["policy"], request["seed"]
    critic, xy, z, dtype = _placement(module, policy)
    base_maximum, trajectory = _unguided_pass(module, policy, seed, critic)
    obstacle = [float(value) for value in place_obstacle(trajectory, xy, z, dtype)]
    recorder.capture = request.get("_capture")
    request["_guided_segment_start"] = len(recorder.segments)
    maximum, collided = _guided_pass(module, policy, request, numpy.array(obstacle), critic)
    extra = {"guided_collision": collided, "unguided_max_reward": base_maximum,
             "unguided_success": base_maximum >= 1.0,
             "obstacle_pos": obstacle}
    return trial_record(recorder.segments[-1], maximum, extra,
                        scene_geometry(request["condition"], seed, obstacle_geometry(obstacle)))


def _run(request: dict[str, Any]) -> TrialRecord:
    request = dict(request)
    module = importlib.import_module(_MODULES[request["policy"]])
    recorder = RecordingWrapper(module.wrapper, request["condition"])
    original = module.wrapper
    vars(module)["wrapper"] = recorder
    video = None
    try:
        if request.get("video_path"):
            from guided_streaming_policy.lab.video import FrameRecorder

            video = FrameRecorder(Path(request["video_path"]), 20.0)
            request["_capture"] = video.append
        if request["policy"] == "robomimic/si":
            record = _run_si(module, recorder, request)
        else:
            record = _run_obstacle(module, recorder, request)
        if video is not None:
            path = video.close(record.native_success, "Robomimic")
            if path is not None:
                record = dataclasses.replace(record, media=({"kind": "video", "uri": str(path)},))
        return record
    except Exception as error:
        path = None
        if video is not None:
            try:
                path = video.close(None, "Robomimic")
            except Exception:
                pass
        if recorder.segments and (request["policy"] == "robomimic/si"
                                  or len(recorder.segments) > request.get(
                                      "_guided_segment_start", len(recorder.segments))):
            partial = trial_record(recorder.segments[-1], None, {}, None)
            media = ({"kind": "video", "uri": str(path)},) if path is not None else ()
            partial = dataclasses.replace(
                partial, native_success=None, reason="crashed", media=media)
            raise TrialCrashed(str(error), partial) from error
        raise
    finally:
        vars(module)["wrapper"] = original


def main(argv: list[str]) -> int:
    """Run the request in `argv[1]` and write `{"record": ...}` or `{"error": ...}` to `argv[2]`."""
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(request["root"]) / "Robomimic"))
    try:
        document: dict[str, Any] = {"record": dataclasses.asdict(_run(request))}
    except TrialCrashed as error:
        document = {"error": f"{type(error).__name__}: {error}",
                    "record": dataclasses.asdict(error.record) if error.record else None}
    except Exception as error:  # every failure becomes a recorded crashed trial
        document = {"error": f"{type(error).__name__}: {error}"}
    Path(argv[2]).write_text(json.dumps(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
