"""Lazy adapters around upstream VLA inference implementations.

Model directories are supplied through GSP_VLA_ASSETS. Every local artifact is
validated against its content digest; pretrained weights are never fabricated.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from guided_streaming_policy.lab import adapters

ASSETS = {
    "libero/openvla": ("openvla", "OpenVLA (arXiv:2406.09246)"),
    "libero/pi0": ("pi0", "pi0 (arXiv:2410.24164)"),
    "libero/pi05": ("pi05", "pi0.5 (arXiv:2504.16054)"),
    "libero/pi05_lerobot": ("pi05_lerobot", "LeRobot pi05_libero_finetuned_v044"),
}
REVISIONS = {
    "openvla": (
        "openvla/openvla-7b-finetuned-libero-spatial",
        "962318cec55ac10993ff0f5f43eda9a270b4c873",
    ),
    "pi05_lerobot": (
        "lerobot/pi05_libero_finetuned_v044",
        "7152f13e34c6c115d808aea0e5d08aca74eac14b",
    ),
}


def asset_root() -> Any:
    return Path(os.environ.get("GSP_VLA_ASSETS", "data/vla")).resolve()


def manifest_path(name: Any) -> Any:
    return asset_root() / (ASSETS[name][0] + ".json")


def verified_checkpoint(name: Any) -> Any:
    manifest = json.loads(manifest_path(name).read_text())
    path = Path(manifest["path"])
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("Checkpoint manifest path must name an existing absolute directory")
    if adapters.path_checksum(path) != manifest["sha256"]:
        raise ValueError(f"Checkpoint bytes changed: {name}")
    key = ASSETS[name][0]
    if key in REVISIONS:
        (repo, revision) = REVISIONS[key]
        if (manifest.get("repo_id"), manifest.get("revision")) != (repo, revision):
            raise ValueError("Checkpoint manifest must identify the pinned upstream release")
    return path


def _openpi(path: Any, config_name: Any, settings: Any) -> Any:
    import numpy as np
    from openpi.policies import policy_config
    from openpi.training import config

    policy = policy_config.create_trained_policy(config.get_config(config_name), path)
    pending: list[Any] = []

    def act(obs: Any) -> Any:
        if not pending:
            prediction = np.asarray(policy.infer(obs)["actions"])
            count = int(settings["replan_steps"])
            if prediction.ndim != 2 or prediction.shape[1] != 7 or len(prediction) < count:
                raise ValueError("openpi returned an incompatible action chunk")
            pending.extend(prediction[:count])
        return pending.pop(0)

    return act


def _lerobot(path: Any, settings: Any) -> Any:
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(str(path)).to(settings["device"]).eval()
    policy.config.n_action_steps = int(settings["replan_steps"])
    policy.reset()
    (pre, post) = make_pre_post_processors(
        policy.config,
        pretrained_path=str(path),
        preprocessor_overrides={"device_processor": {"device": settings["device"]}},
    )

    def act(obs: Any) -> Any:
        batch = {
            "observation.state": torch.as_tensor(obs["observation/state"]),
            "task": obs["prompt"],
        }
        for key, source in (("image", "observation/image"), ("image2", "observation/wrist_image")):
            batch[f"observation.images.{key}"] = (
                torch.from_numpy(obs[source]).permute(2, 0, 1).float() / 255
            )
        with torch.inference_mode():
            return post(policy.select_action(pre(batch))).squeeze(0).cpu().numpy()

    return act


def _openvla(path: Any, suite: Any) -> Any:
    from experiments.robot.libero.libero_utils import get_libero_image
    from experiments.robot.openvla_utils import get_processor, get_vla, get_vla_action

    cfg = SimpleNamespace(pretrained_checkpoint=str(path), load_in_8bit=False, load_in_4bit=False)
    (model, processor) = (get_vla(cfg), get_processor(cfg))
    key = suite if suite in model.norm_stats else suite + "_no_noops"
    if key not in model.norm_stats:
        raise ValueError(f"Checkpoint does not support LIBERO suite {suite}")

    def act(obs: Any) -> Any:
        image = get_libero_image({"agentview_image": obs["observation/image"][::-1, ::-1]}, 224)
        action = get_vla_action(
            model, processor, str(path), {"full_image": image}, obs["prompt"], key, center_crop=True
        ).copy()
        action[-1] = -1.0 if action[-1] > 0.5 else 1.0
        return action

    return act


def load_policy(name: Any, settings: Any, suite: Any) -> Any:
    path = verified_checkpoint(name)
    if int(settings["replan_steps"]) < 1 or int(settings["max_steps"]) < 1:
        raise ValueError("replan_steps and max_steps must be positive")
    if name == "libero/openvla":
        return _openvla(path, suite)
    if name == "libero/pi05_lerobot":
        return _lerobot(path, settings)
    return _openpi(path, "pi0_libero" if name == "libero/pi0" else "pi05_libero", settings)
