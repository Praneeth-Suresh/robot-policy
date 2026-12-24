"""DynaGuide latent likelihood gradient and ITPS post-hoc ranking primitives.

DynaGuide follows MaxDu17/DynaGuide core/dynaguide.py's positive minus
negative logsumexp of negative Euclidean distances. The caller owns the
differentiable, task-trained dynamics model and the sampler update.
ITPS PR is the paper's policy-agnostic ranking variant, not stochastic sampling.
"""

import math

import torch


def rank_by_sketch(samples, sketch):
    """Select an unchanged base sample by time-aligned squared trajectory distance."""
    if samples.ndim != 3 or sketch.shape != samples.shape[1:]:
        raise ValueError("Expected samples [N,H,A] and a time-aligned sketch [H,A]")
    if not torch.isfinite(samples).all() or not torch.isfinite(sketch).all():
        raise ValueError("Samples and sketch must be finite")
    costs = (samples - sketch).square().mean(dim=(1, 2))
    return int(costs.argmin().item()), costs


def dynaguide_gradient(predictor, observation, actions, positive, negative, *, temperature=20.0):
    """Return ascent gradient of the upstream DynaGuide latent objective."""
    if (
        not math.isfinite(temperature)
        or temperature <= 0
        or (positive is None and negative is None)
    ):
        raise ValueError("DynaGuide needs examples and a finite positive temperature")
    with torch.enable_grad():
        candidate = actions.detach().requires_grad_(True)
        prediction = predictor(observation, candidate).flatten(start_dim=1)
        objective = prediction.sum() * 0
        for examples, sign in ((positive, 1), (negative, -1)):
            if examples is not None:
                if (
                    examples.ndim != 2
                    or examples.shape[0] == 0
                    or not torch.isfinite(examples).all()
                ):
                    raise ValueError("Example embeddings must be nonempty finite [K,D] tensors")
                distance = torch.cdist(examples.to(prediction), prediction)
                objective = objective + sign * torch.logsumexp(-distance / temperature, dim=0).sum()
        gradient = torch.autograd.grad(objective, candidate)[0]
    if not torch.isfinite(gradient).all():
        raise ValueError("Dynamics model produced a nonfinite guidance gradient")
    return gradient.detach()
