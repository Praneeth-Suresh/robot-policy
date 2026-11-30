"""Config and schema pieces of the ``episode_metric`` gate rule (see lab/episode_rules.py)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import ConfigError, closed_object_schema, config_string

__all__ = [
    "AGGREGATES", "DIRECTIONS", "EPISODE_DESCRIPTION", "EPISODE_KEYS", "EPISODE_OPTIONAL",
    "episode_result_properties", "episode_rule_fields", "episode_rule_json_schema",
]

AGGREGATES = ("rate", "mean", "max", "min")
DIRECTIONS = ("max", "min")
EPISODE_KEYS = ("name", "aggregate", "direction", "min_coverage")
EPISODE_OPTIONAL = ("subset",)
EPISODE_DESCRIPTION = (
    "Reads outcome.native[name] of every candidate episode (booleans count as 0/1), "
    "optionally only episodes where outcome.native[subset] is true, and aggregates them "
    "(rate, mean, max or min). direction max passes iff the value <= threshold; direction min "
    "passes iff value >= threshold. Fewer than min_coverage of the episodes reporting the "
    "metric means unknown. Baseline values are reported only."
)


def episode_rule_fields(
    rule: dict[str, Any], path: str, finite: Callable[..., float],
) -> dict[str, Any]:
    """Validate the episode-metric keys and return them as GateRule keyword arguments."""
    if rule["aggregate"] not in AGGREGATES:
        raise ConfigError(f"{path}.aggregate: expected one of {', '.join(AGGREGATES)}")
    if rule["direction"] not in DIRECTIONS:
        raise ConfigError(f"{path}.direction: expected one of {', '.join(DIRECTIONS)}")
    coverage = finite(rule["min_coverage"], f"{path}.min_coverage")
    if not 0 < coverage <= 1:
        raise ConfigError(f"{path}.min_coverage: expected (0, 1]")
    subset = rule.get("subset")
    return {
        "min_coverage": coverage, "name": config_string(rule["name"], f"{path}.name"),
        "aggregate": rule["aggregate"], "direction": rule["direction"],
        "subset": None if subset is None else config_string(subset, f"{path}.subset"),
    }


def episode_rule_json_schema(
    shared: dict[str, Any], text: dict[str, Any], rule_keys: tuple[str, ...],
) -> dict[str, Any]:
    """Closed JSON Schema of an episode-metric rule inside a gate config."""
    schema = closed_object_schema(
        {
            **shared,
            "metric": {"const": "episode_metric"},
            "name": text,
            "aggregate": {"enum": list(AGGREGATES)},
            "direction": {"enum": list(DIRECTIONS)},
            "subset": text,
            "threshold": {"type": "number"},
            "min_coverage": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        },
        rule_keys + EPISODE_KEYS,
    )
    schema["description"] = EPISODE_DESCRIPTION
    return schema


def episode_result_properties(text: dict[str, Any]) -> dict[str, Any]:
    """Optional evidence fields an episode-metric rule adds to a gate result."""
    return {
        "name": text,
        "aggregate": {"enum": list(AGGREGATES)},
        "direction": {"enum": list(DIRECTIONS)},
        "subset": text,
    }
