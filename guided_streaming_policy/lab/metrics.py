"""Per-episode metrics derived from recorded steps, and paired bootstrap helpers.

Pure functions over the trace format. Task packs may store the result of
``derived_metrics`` in ``outcome.native`` so that ``episode_metric`` gate rules
can score it. Nothing here measures physical contact: ``collision_proxy`` is a
distance test on the recorded signal, exactly like the separation rule.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence
from typing import Any

__all__ = ["derived_metrics", "paired_bootstrap_ci", "slosh_metrics"]

_DEFAULT_BOOTSTRAPS = 2000
_DEFAULT_ALPHA = 0.05


def _distance(
    step: dict[str, Any], group: str, field: str, obstacles: list[dict[str, Any]],
) -> float | None:
    recorded = step.get(group)
    value = recorded.get(field) if isinstance(recorded, dict) else None
    if not isinstance(value, list) or not value or not obstacles:
        return None
    try:
        return min(math.dist(value, obstacle["position"]) for obstacle in obstacles)
    except (TypeError, ValueError, KeyError):
        return None


def _reaction_steps(distances: list[float | None], threat: float) -> float | None:
    onset = next((i for i, v in enumerate(distances) if v is not None and v < threat), None)
    if onset is None:
        return None
    for i in range(onset + 1, len(distances)):
        now, before = distances[i], distances[i - 1]
        if now is not None and before is not None and now > before:
            return float(i - onset)
    return None


def _speed_breach(steps: Sequence[dict[str, Any]], signal: str, dt: float, cap: float) -> bool:
    group, _, field = signal.partition(".")
    positions = [step.get(group, {}).get(field) for step in steps]
    return any(
        math.dist(a, b) / dt > cap
        for a, b in zip(positions, positions[1:], strict=False)
        if isinstance(a, list) and isinstance(b, list))


def derived_metrics(
    steps: Sequence[dict[str, Any]], geometry: dict[str, Any], *, signal: str, clearance: float,
    dt: float | None = None, speed_cap: float | None = None,
    threat_distance: float | None = None, native_success: bool | None = None,
) -> dict[str, float | bool]:
    """Derive constraint metrics from a recorded position signal; absent evidence is omitted.

    ``clearance`` is the separation below which the proxy counts a violation (same
    units as the geometry). Returned keys: ``min_clearance`` (min distance minus
    ``clearance``; negative means violated), ``collision_proxy``,
    ``steps_below_clearance``, and with ``dt`` also ``time_below_clearance``. With
    ``speed_cap`` (units per second, needs ``dt``): ``speed_cap_breach``. With
    ``threat_distance``: ``reaction_steps``, steps from the first step closer than that
    distance to the first step at which the distance grows. With ``native_success``:
    ``violation_free_success``.
    """
    group, _, field = signal.partition(".")
    distances = [_distance(step, group, field, geometry.get("obstacles", [])) for step in steps]
    measured = [value for value in distances if value is not None]
    if not measured:
        return {}
    below = sum(value < clearance for value in measured)
    result: dict[str, float | bool] = {
        "min_clearance": min(measured) - clearance,
        "collision_proxy": below > 0,
        "steps_below_clearance": float(below),
    }
    if dt is not None:
        result["time_below_clearance"] = below * dt
        if speed_cap is not None:
            result["speed_cap_breach"] = _speed_breach(steps, signal, dt, speed_cap)
    reaction = None if threat_distance is None else _reaction_steps(distances, threat_distance)
    if reaction is not None:
        result["reaction_steps"] = reaction
    if native_success is not None:
        result["violation_free_success"] = bool(native_success) and below == 0
    return result


def paired_bootstrap_ci(
    deltas: Sequence[float], clusters: Sequence[Hashable] | None = None, *,
    n_boot: int = _DEFAULT_BOOTSTRAPS, seed: int = 0, alpha: float = _DEFAULT_ALPHA,
) -> tuple[float, float, float]:
    """Return ``(mean, low, high)`` of paired differences with a percentile bootstrap.

    ``clusters`` gives each delta's context (for example its condition or scene).
    Whole clusters are resampled, so episodes from one context are not treated as
    independent. Without clusters every delta is its own cluster. Deterministic for a
    fixed seed. Raises ValueError for no data.
    """
    if not deltas:
        raise ValueError("paired_bootstrap_ci needs at least one delta")
    if clusters is not None and len(clusters) != len(deltas):
        raise ValueError("clusters and deltas must have the same length")
    groups: dict[Hashable, list[float]] = {}
    for index, delta in enumerate(deltas):
        groups.setdefault(index if clusters is None else clusters[index], []).append(delta)
    members = list(groups.values())
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        drawn = [rng.choice(members) for _ in members]
        flat = [value for group in drawn for value in group]
        means.append(sum(flat) / len(flat))
    means.sort()
    low = means[int((alpha / 2) * (n_boot - 1))]
    high = means[int((1 - alpha / 2) * (n_boot - 1))]
    return sum(deltas) / len(deltas), low, high


def slosh_metrics(
    positions: Sequence[Sequence[float]], dt: float, *, limit: float, length: float = 0.1,
    damping: float = 1.5, gravity: float = 9.81, scale: float = 0.001,
) -> dict[str, float | bool]:
    """Reduced slosh model: a damped pendulum driven by end-effector acceleration.

    ``positions`` are executed targets in env units; ``scale`` converts them to metres
    (0.001 means 1000 env units are 1 m). The pendulum angle theta obeys
    ``theta'' = -(g / L) sin(theta) - c * theta' - (a_x / L) cos(theta)`` where ``a_x`` is
    the acceleration along the first axis. Returns ``slosh_peak_angle`` (rad) and
    ``slosh_spill`` (peak above ``limit``). This is a cheap proxy for acceleration-sensitive
    requirements such as carrying a full cup, not a fluid simulation.
    """
    if dt <= 0 or len(positions) < 3:
        return {}
    xs = [float(p[0]) * scale for p in positions]
    accel = [(xs[i + 1] - 2 * xs[i] + xs[i - 1]) / dt**2 for i in range(1, len(xs) - 1)]
    theta = rate = peak = 0.0
    for a_x in accel:
        rate += dt * (-(gravity / length) * math.sin(theta) - damping * rate
                      - (a_x / length) * math.cos(theta))
        theta += dt * rate
        peak = max(peak, abs(theta))
    return {"slosh_peak_angle": peak, "slosh_spill": peak > limit}
