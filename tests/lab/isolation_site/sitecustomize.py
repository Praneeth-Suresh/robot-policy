"""Hide installed task packs from the registry, in this process or in a child interpreter.

The lab discovers packs through package metadata, so a pack installed in the same
environment (for example the `rail` pack of the README) changes what `tasks list`,
`tasks new` and `get_task` see. `hide_installed_packs` removes every distribution that
declares a `gsp_lab.tasks` entry point, except the lab's own and the names in `visible`,
and hides the importable modules those distributions own. Python imports this file by
itself at start-up when its directory is on PYTHONPATH.
"""

import importlib.metadata
import importlib.util
from collections.abc import Callable, Iterable, Iterator
from importlib.machinery import ModuleSpec
from typing import Any

__all__ = ["LAB_DISTRIBUTION", "hide_installed_packs"]

LAB_DISTRIBUTION = "guided-streaming-policy"
_GROUP = "gsp_lab.tasks"


def _name(dist: importlib.metadata.Distribution) -> str:
    return str(dist.metadata["Name"] or "").lower().replace("_", "-")


def _owned_modules(dist: importlib.metadata.Distribution) -> set[str]:
    listed = (dist.read_text("top_level.txt") or "").split()
    if listed:
        return set(listed)
    return {str(path).split("/", 1)[0].removesuffix(".py") for path in dist.files or ()
            if not str(path).split("/", 1)[0].endswith((".dist-info", ".egg-info"))}


def hide_installed_packs(visible: Callable[[], Iterable[str]] = lambda: ()) -> Callable[[], None]:
    """Patch the metadata and module lookups; return a function that undoes the patch.

    `visible` is called on every lookup and names the throwaway distributions that a test
    installs on purpose. Pack modules found at the time of the call are hidden.
    """
    original_distributions: Any = importlib.metadata.distributions
    original_find_spec: Any = importlib.util.find_spec
    hidden_modules: set[str] = set()
    for dist in original_distributions():
        if _name(dist) != LAB_DISTRIBUTION and any(
                point.group == _GROUP for point in dist.entry_points):
            hidden_modules |= _owned_modules(dist)

    def keep(dist: importlib.metadata.Distribution) -> bool:
        name = _name(dist)
        shown = {item.lower().replace("_", "-") for item in visible()}
        return name == LAB_DISTRIBUTION or name in shown or not any(
            point.group == _GROUP for point in dist.entry_points)

    def distributions(**kwargs: Any) -> Iterator[importlib.metadata.Distribution]:
        return (dist for dist in original_distributions(**kwargs) if keep(dist))

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name.split(".")[0] in hidden_modules:
            return None
        found: ModuleSpec | None = original_find_spec(name, package)
        return found

    importlib.metadata.distributions = distributions
    importlib.util.find_spec = find_spec

    def undo() -> None:
        importlib.metadata.distributions = original_distributions
        importlib.util.find_spec = original_find_spec

    return undo


if __name__ == "sitecustomize":
    hide_installed_packs()
