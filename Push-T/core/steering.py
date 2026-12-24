"""Task-specific asset loading and action selection for Push-T steering."""

import hashlib
from pathlib import Path
from typing import Any


def _asset(settings: Any, name: Any) -> Any:
    path = Path(settings[name]).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings[name + "_sha256"]:
        raise ValueError(f"Steering artifact changed: {name}")
    return path


def _dynaguide_assets(policy: Any, settings: Any) -> Any:
    import numpy as np
    import torch

    device = policy._device
    dynamics = torch.jit.load(str(_asset(settings, "dynamics")), map_location=device).eval()
    for parameter in dynamics.parameters():
        parameter.requires_grad_(False)
    with np.load(_asset(settings, "examples"), allow_pickle=False) as examples:
        positive = (
            torch.as_tensor(examples["positive"], device=device) if "positive" in examples else None
        )
        negative = (
            torch.as_tensor(examples["negative"], device=device) if "negative" in examples else None
        )
    if positive is None and negative is None:
        raise ValueError("DynaGuide example archive needs positive or negative embeddings")
    return dynamics, positive, negative


def make_selector(policy: Any, settings: Any) -> Any:
    import numpy as np
    import torch

    from guided_streaming_policy.core.steering import dynaguide_gradient, rank_by_sketch

    method = settings["method"]
    (sketch, dynamics, positive, negative) = (None, None, None, None)
    if method == "itps-pr":
        sketch = torch.as_tensor(
            np.load(_asset(settings, "sketch"), allow_pickle=False), dtype=torch.float32
        )
        if sketch.shape != (16, 2):
            raise ValueError("ITPS PR requires a time-aligned [16,2] sketch in pixels")
    elif method == "dynaguide":
        dynamics, positive, negative = _dynaguide_assets(policy, settings)
    elif method != "base":
        raise ValueError("method must be base, itps-pr or dynaguide")

    def sample(history: Any, seed: Any, image: Any = None) -> Any:
        guide: Any = None
        if dynamics is not None:
            obs = {
                "history": torch.as_tensor(
                    np.asarray(history), device=policy._device, dtype=torch.float32
                )[None],
                "proprio": torch.as_tensor(history[-1], device=policy._device, dtype=torch.float32)[
                    None
                ],
                "image": torch.as_tensor(image.copy(), device=policy._device)
                .permute(2, 0, 1)
                .float()[None],
            }

            def guide(actions: Any, _t: Any) -> Any:
                return float(settings.get("guidance_scale", 1.0)) * dynaguide_gradient(
                    dynamics,
                    obs,
                    actions,
                    positive,
                    negative,
                    temperature=float(settings.get("temperature", 20.0)),
                )

        candidates = policy.sample(
            history,
            n=int(settings.get("n_samples", 1)),
            seed=seed,
            sampler="ddim",
            num_inference_steps=int(settings.get("denoising_steps", 20)),
            noise_guide=guide,
        )
        if sketch is not None:
            (index, _costs) = rank_by_sketch(torch.as_tensor(candidates), sketch.to(torch.float64))
            return candidates[index]
        return candidates[0]

    return sample
