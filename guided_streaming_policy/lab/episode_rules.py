"""Gate rules over per-episode metrics stored in ``outcome.native``.

Booleans count as 0/1. A rule scores the pairs whose candidate episode is in the
optional subset, so ambiguous or abstaining episodes can be scored on their own.
Missing metrics lower coverage; they are never imputed.
"""

from __future__ import annotations

import math
from typing import Any

from guided_streaming_policy.lab import schema

__all__ = ["evaluate"]

_Pairs = list[tuple[dict[str, Any], schema.Episode, schema.Episode]]


def _value(episode: schema.Episode, name: str) -> float | None:
    native = episode.manifest["outcome"].get("native")
    value = native.get(name) if isinstance(native, dict) else None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _in_subset(episode: schema.Episode, subset: str | None) -> bool:
    if subset is None:
        return True
    native = episode.manifest["outcome"].get("native")
    return isinstance(native, dict) and native.get(subset) is True


def _aggregate(values: list[float], how: str) -> float | None:
    if not values:
        return None
    return {"rate": sum(values) / len(values), "mean": sum(values) / len(values),
            "max": max(values), "min": min(values)}[how]


def _compare(baseline: list[float | None], candidate: list[float | None], direction: str,
             ) -> tuple[int, int]:
    wins = losses = 0
    for a, b in zip(baseline, candidate, strict=True):
        if a is None or b is None or a == b:
            continue
        better = b < a if direction == "max" else b > a
        wins, losses = wins + better, losses + (not better)
    return wins, losses


def _verdict(rule: schema.GateRule, value: float | None, coverage: float, scored: int,
             ) -> dict[str, Any]:
    if not scored:
        reason = (f"no candidate episodes in subset {rule.subset}" if rule.subset
                  else "zero completed pairs")
        return {"verdict": "unknown", "reason": reason}
    assert rule.min_coverage is not None
    if coverage < rule.min_coverage or value is None:
        return {"verdict": "unknown", "reason": (
            f"metric {rule.name} was reported by {coverage:.2f} of candidate episodes, "
            f"below minimum {rule.min_coverage}")}
    ok = value <= rule.threshold if rule.direction == "max" else value >= rule.threshold
    return {"verdict": "pass" if ok else "fail"}


def evaluate(rule: schema.GateRule, measurements: _Pairs, base: dict[str, Any]) -> dict[str, Any]:
    """Return rule evidence in the shared gate-rule shape; ``base`` is its empty skeleton."""
    assert rule.name and rule.aggregate and rule.direction
    scored = [(a, b) for _, a, b in measurements if _in_subset(b, rule.subset)]
    baseline = [_value(a, rule.name) for a, _ in scored]
    candidate = [_value(b, rule.name) for _, b in scored]
    present = [value for value in candidate if value is not None]
    coverage = len(present) / len(scored) if scored else 0.0
    first = _aggregate([value for value in baseline if value is not None], rule.aggregate)
    second = _aggregate(present, rule.aggregate)
    wins, losses = _compare(baseline, candidate, rule.direction)
    base.update(
        baseline_value=first, candidate_value=second,
        delta=second - first if first is not None and second is not None else None,
        samples=len(present), wins=wins, losses=losses, ties=len(present) - wins - losses,
        coverage=coverage, name=rule.name, aggregate=rule.aggregate, direction=rule.direction,
        **_verdict(rule, second, coverage, len(scored)),
    )
    if rule.subset:
        base["subset"] = rule.subset
    return base
