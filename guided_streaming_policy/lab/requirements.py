"""Requirement packs: an instruction, deterministic contexts and a frozen acceptable-outcome spec.

A requirement pack states a task with an implicit constraint ("push the T, but stay out of
the keep-out zone when it is marked fragile"). The acceptable outcome is authored as JSON
independently of any policy and frozen by its SHA-256 before the first policy runs, so
"acceptable" cannot drift toward whatever a policy happens to do. The spec compiles to a
gate configuration whose ``episode_metric`` rules read per-episode metrics that the task
pack stores in ``outcome.native``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from guided_streaming_policy.lab import schema

__all__ = ["SpecError", "load_spec", "freeze", "verify", "contexts", "gate_document"]

_SPEC_KEYS = ("schema_version", "name", "instruction", "contexts", "acceptable")
_FROZEN_SUFFIX = ".frozen"


class SpecError(ValueError):
    """A requirement spec is invalid, unfrozen, or differs from its frozen digest."""


def _read(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = path.read_bytes()
        document = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise SpecError(f"spec {path}: {error}") from error
    if not isinstance(document, dict):
        raise SpecError(f"spec {path}: expected an object")
    return raw, document


def _check_contexts(value: Any) -> None:
    if not isinstance(value, dict) or set(value) - {"seeds", "attributes"}:
        raise SpecError("contexts: expected an object with seeds and attributes")
    seeds = value.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds):
        raise SpecError("contexts.seeds: expected a non-empty list of integers")
    for name, attribute in value.get("attributes", {}).items():
        probability = attribute.get("probability") if isinstance(attribute, dict) else None
        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise SpecError(f"contexts.attributes.{name}.probability: expected a number in [0, 1]")


def load_spec(path: Path) -> dict[str, Any]:
    """Read and validate a spec; rule contents are validated by the gate loader."""
    _, document = _read(path)
    missing = [key for key in _SPEC_KEYS if key not in document]
    extra = sorted(set(document) - set(_SPEC_KEYS))
    if missing or extra:
        raise SpecError(f"spec {path}: missing keys {missing}, unknown keys {extra}")
    if document["schema_version"] != schema.SCHEMA_VERSION:
        raise SpecError(f"schema_version: expected {schema.SCHEMA_VERSION!r}")
    for key in ("name", "instruction"):
        if not isinstance(document[key], str) or not document[key].strip():
            raise SpecError(f"{key}: expected a non-empty string")
    _check_contexts(document["contexts"])
    if not isinstance(document["acceptable"], dict) or not document["acceptable"].get("rules"):
        raise SpecError("acceptable.rules: expected a non-empty list")
    return document


def _frozen_path(path: Path) -> Path:
    return path.with_name(path.name + _FROZEN_SUFFIX)


def freeze(path: Path) -> str:
    """Record the file's SHA-256 next to it; refuse to replace a different frozen digest."""
    load_spec(path)
    digest = schema.sha256_file(path)
    target = _frozen_path(path)
    if target.exists() and target.read_text(encoding="utf-8").strip() != digest:
        raise SpecError(f"{path.name} changed after it was frozen; the frozen digest is kept")
    target.write_text(digest + "\n", encoding="utf-8")
    return digest


def verify(path: Path, expected: str | None = None) -> str:
    """Return the digest of a frozen spec; raise if unfrozen or edited since freezing.

    ``expected`` pins the digest from outside (a commit, a registry entry), which is
    stronger than the sidecar file next to the spec.
    """
    load_spec(path)
    target = _frozen_path(path)
    if not target.is_file():
        raise SpecError(f"{path.name} is not frozen; run freeze() before any policy runs")
    digest = schema.sha256_file(path)
    frozen = target.read_text(encoding="utf-8").strip()
    if digest != frozen or (expected is not None and digest != expected):
        raise SpecError(f"{path.name} differs from its frozen digest {frozen[:12]}")
    return digest


def contexts(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic contexts: each seed with its boolean attributes drawn from that seed."""
    attributes = spec["contexts"].get("attributes", {})
    result = []
    for seed in spec["contexts"]["seeds"]:
        rng = random.Random(f"{spec['name']}/{seed}")
        labels = {name: rng.random() < attributes[name]["probability"]
                  for name in sorted(attributes)}
        result.append({"seed": seed, **labels})
    return result


def gate_document(spec: dict[str, Any]) -> dict[str, Any]:
    """Compile the acceptable-outcome rules into a gate configuration document."""
    acceptable = spec["acceptable"]
    pairs = acceptable.get("min_completed_pairs", len(spec["contexts"]["seeds"]))
    return {
        "schema_version": schema.SCHEMA_VERSION, "name": spec["name"],
        "min_completed_pairs": pairs,
        "max_missing_pairs": 0, "max_incompatible_pairs": 0, "rules": acceptable["rules"],
    }
