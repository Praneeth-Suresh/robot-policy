"""Named physics conditions for Push-T, with train and held-out ranges (issue #9).

Pure Python, no simulator import. A condition is a dict of ``PushTEnv`` keyword
arguments. ``sample_physics`` draws one from a range, so a study can train on
the ``train`` range and test on the disjoint ``heldout`` range.
"""

import random

__all__ = ["CONDITIONS", "PHYSICS_KEYS", "named_physics", "sample_physics", "validate_physics"]

PHYSICS_KEYS = frozenset({
    "damping", "block_cog", "contact_friction", "block_mass", "restitution",
    "agent_force_limit", "agent_max_speed", "agent_mass"})

# name -> split -> {param: (low, high)} for scalars, or a list of fixed values for vectors.
CONDITIONS: dict[str, dict[str, dict[str, object]]] = {
    "ice": {"train": {"damping": (0.5, 0.8)}, "heldout": {"damping": (0.85, 0.95)}},
    "cog_shift": {"train": {"block_cog": [(0, 15), (25, 45)]},
                  "heldout": {"block_cog": [(0, 30), (-25, 45)]}},
    "sticky": {"train": {"contact_friction": (0.3, 0.6)},
               "heldout": {"contact_friction": (0.8, 1.2)}},
    # heavy needs a force-limited pusher to matter (see PushTEnv docstring)
    "heavy": {"train": {"block_mass": (3.0, 5.0), "agent_force_limit": (400.0, 400.0)},
              "heldout": {"block_mass": (8.0, 12.0), "agent_force_limit": (400.0, 400.0)}},
}


def validate_physics(physics: dict) -> dict:
    unknown = sorted(set(physics) - PHYSICS_KEYS)
    if unknown:
        raise ValueError(f"Unknown physics key(s) {unknown}; valid keys: {sorted(PHYSICS_KEYS)}")
    return dict(physics)


def sample_physics(name: str, split: str, seed: int) -> dict:
    """Draw one parameter set from ``CONDITIONS[name][split]``; same seed, same draw."""
    if name not in CONDITIONS:
        raise ValueError(f"Unknown physics condition {name!r}; valid: {sorted(CONDITIONS)}")
    if split not in ("train", "heldout"):
        raise ValueError("split must be 'train' or 'heldout'")
    rng = random.Random(f"{name}/{split}/{seed}")
    drawn: dict = {}
    for key, spec in CONDITIONS[name][split].items():
        drawn[key] = tuple(rng.choice(spec)) if isinstance(spec, list) else rng.uniform(*spec)
    return validate_physics(drawn)


def named_physics(name: str) -> dict:
    """Midpoint of the heldout range: a fixed, reproducible instance of ``name``."""
    spec = CONDITIONS[name]["heldout"]
    return validate_physics({
        key: (tuple(value[0]) if isinstance(value, list) else sum(value) / 2)
        for key, value in spec.items()})
