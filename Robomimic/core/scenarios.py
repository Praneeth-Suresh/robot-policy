"""Deterministic physical scene variants for the Robosuite research environments."""

from __future__ import annotations

import random
from xml.etree import ElementTree


def obstacles(condition, seed):
    """Return physical cylinder specifications in the Robosuite world frame."""
    if condition not in ("can_hard", "square_hard"):
        return ()
    rng = random.Random(seed)
    positions = ((0.02, 0.01), (0.19, 0.01)) if condition == "can_hard" else (
        (0.02, 0.03), (0.02, 0.28))
    z = 0.86 if condition == "can_hard" else 0.88
    return tuple({"id": f"gsp_clutter_{index}", "kind": "cylinder",
                  "position": [round(x + rng.uniform(-0.01, 0.01), 6),
                               round(y + rng.uniform(-0.01, 0.01), 6), z],
                  "radius": 0.025, "height": 0.12}
                 for index, (x, y) in enumerate(positions))


def apply_scene(environment, condition, seed):
    """Modify the newly constructed model and placement sampler before compilation."""
    for obstacle in obstacles(condition, seed):
        ElementTree.SubElement(
            environment.model.worldbody, "geom", name=obstacle["id"], type="cylinder",
            pos=" ".join(str(value) for value in obstacle["position"]),
            size=f"{obstacle['radius']} {obstacle['height'] / 2}",
            rgba="0.85 0.35 0.1 1", contype="1", conaffinity="1", friction="1 0.005 0.0001")
    samplers = environment.placement_initializer.samplers
    if condition == "can_hard":
        # Shift the sampler while retaining enough width for every object radius.
        sampler = samplers["CollisionObjectSampler"]
        sampler.reference_pos = sampler.reference_pos.copy()
        sampler.reference_pos[0] += 0.02
    elif condition == "square_hard":
        samplers["SquareNutSampler"].x_range = [-0.075, -0.055]


def install_scene(condition, seed):
    """Apply the selected scene to each hard-reset rebuild in this process."""
    if condition not in ("can_hard", "square_hard"):
        return
    from robosuite.environments.manipulation.nut_assembly import NutAssembly
    from robosuite.environments.manipulation.pick_place import PickPlace

    cls = PickPlace if condition == "can_hard" else NutAssembly
    original = cls._load_model

    def load_model(environment):
        original(environment)
        apply_scene(environment, condition, seed)

    cls._load_model = load_model
