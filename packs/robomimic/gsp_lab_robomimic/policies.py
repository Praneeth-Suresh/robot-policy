"""Conditions and reference policies of the Robomimic pack, declared without importing any runner.

Entry points, checkpoint paths and defaults come from `Robomimic/core/config.py` and
`Robomimic/run_trial.py`; see docs/lab/robomimic.md for the line references.
"""

from __future__ import annotations

from guided_streaming_policy.lab.tasks.base import PolicySpec, TunableSpec

__all__ = [
    "CONDITION_DESCRIPTIONS", "CONDITION_NAMES", "POLICIES", "critic_checkpoint",
    "dataset_path", "si_checkpoint", "base_condition",
]

CONDITION_NAMES = ("can_hard", "square_hard", "can", "square", "lift")
CONDITION_DESCRIPTIONS = {
    "can_hard": "PickPlaceCan with physical clutter and shifted object placements.",
    "square_hard": "NutAssemblySquare with physical clutter and shifted object placements.",
    "can": "PickPlaceCan: pick the can out of the first bin and place it in the second.",
    "square": "NutAssemblySquare: pick the square nut and fit it onto its peg.",
    "lift": "Lift: raise the cube 4 cm above the table; no Lift checkpoint is published.",
}
_CHECKPOINT_DIRECTORY = "Robomimic/checkpoint"
_PAPERS = (
    "Streaming Flow Policy (Jiang, Ancha et al., CoRL 2025, arXiv:2505.21851); "
    "Stochastic interpolants (Albergo, Boffi, Vanden-Eijnden, arXiv:2303.08797)"
)


def base_condition(condition: str) -> str:
    """Map a supported condition to its original dataset and policy task."""
    if condition not in CONDITION_NAMES:
        raise ValueError(f"Unknown condition {condition!r}")
    return condition.removesuffix("_hard")


def si_checkpoint(condition: str) -> str:
    """Return the repository-relative path of the SI checkpoint for one condition."""
    return f"{_CHECKPOINT_DIRECTORY}/{base_condition(condition)}_state_1200_ep_si_abs.ckpt"


def critic_checkpoint(condition: str) -> str:
    """Return the repository-relative path of the collision critic for one condition."""
    return (f"{_CHECKPOINT_DIRECTORY}/Robust_critic_"
            f"{base_condition(condition)}_latest_checkpoint.pth")


def dataset_path(condition: str) -> str:
    """Return the repository-relative path of the absolute-action PH dataset."""
    return f"Robomimic/datasets/{base_condition(condition)}/ph/low_dim_abs.hdf5"


_SI = tuple(si_checkpoint(name) for name in ("can", "square", "lift"))
_CRITICS = tuple(critic_checkpoint(name) for name in ("can", "square", "lift"))

POLICIES: tuple[PolicySpec, ...] = (
    PolicySpec(
        name="robomimic/si",
        summary="streaming stochastic-interpolant policy with no guidance.",
        paper=_PAPERS,
        entry_point="inference.inference_si:run_si_inference",
        checkpoints=_SI,
        tunables=(
            TunableSpec("sigma_infer", 0.0,
                        "Sampling noise; Robomimic/run_trial.py runs the ODE with 0.0."),
        ),
    ),
    PolicySpec(
        name="robomimic/ccg",
        summary="the SI policy steered by a learned collision critic (CCG).",
        paper=_PAPERS + "; CCG: repo-specific method",
        entry_point="inference.inference_ccg:run_ccg_phys_vis_inference",
        checkpoints=_SI + _CRITICS,
        tunables=(
            TunableSpec("guidance_scale", 25.0,
                        "Critic scale; the Can value of Robomimic/core/config.py "
                        "(Square uses 70.0, Lift 100.0: set it in the comparison)."),
            TunableSpec("power_k", 2.0, "Risk exponent; Robomimic/core/config.py, all tasks."),
            TunableSpec("activation_dist", 0.2,
                        "Distance in metres inside which guidance acts; config.py, all tasks."),
        ),
    ),
    PolicySpec(
        name="robomimic/steg",
        summary="streaming stochastic-interpolant SDE with ensemble guidance (STEG).",
        paper=_PAPERS + "; STEG: repo-specific method",
        entry_point="inference.inference_steg:run_ssip_teg_inference",
        checkpoints=_SI,
        tunables=(
            TunableSpec("guidance_scale", 10.0, "Ensemble guidance scale; config.py, all tasks."),
            TunableSpec("activation_dist", 0.3,
                        "Distance in metres inside which guidance acts; config.py, all tasks."),
            TunableSpec("N_ensemble", 32, "Ensemble size; config.py, all tasks."),
            TunableSpec("update_interval", 1, "Steps between gradient updates; config.py."),
            TunableSpec("K_horizon", 4, "Forward-simulation steps; config.py, all tasks."),
        ),
    ),
)
