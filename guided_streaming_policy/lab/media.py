"""Validate offline video paths and copy report media into a portable directory."""

import html
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from guided_streaming_policy.lab import schema

__all__ = ["PortableMedia", "render_video_panels", "validate_video_uri"]


def validate_video_uri(uri: str) -> None:
    """Reject remote and ambiguous video paths."""
    parsed = urlsplit(uri)
    if parsed.scheme not in ("", "file") or parsed.netloc or "\\" in uri:
        raise ValueError("video URI must be an offline relative or absolute path")


class PortableMedia:
    """Collect source videos referenced by a report and copy them by content hash."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.copies: dict[Path, Path] = {}

    def uri(self, episode: Path, uri: str) -> str:
        """Return the report-relative URI for a source video."""
        validate_video_uri(uri)
        source = (episode / unquote(urlsplit(uri).path)).resolve()
        digest = schema.sha256_file(source)
        target = self.directory / "media" / (digest + source.suffix.lower())
        self.copies[target] = source
        return target.relative_to(self.directory).as_posix()

    def copy(self) -> None:
        """Copy collected videos without overwriting different content."""
        for target, source in self.copies.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("xb") as stream, source.open("rb") as original:
                    shutil.copyfileobj(original, stream)
            except FileExistsError:
                if schema.sha256_file(target) != schema.sha256_file(source):
                    raise FileExistsError(f"refusing to overwrite {target}") from None


def render_video_panels(pairs: list[dict[str, Any]], variants: tuple[str, ...]) -> str:
    """Render escaped, offline video controls for recorded pairs."""

    def panel(pair: dict[str, Any], side: str, item: dict[str, Any]) -> str:
        uri = item["uri"]
        validate_video_uri(uri)
        key = html.escape(str(pair["key"]), quote=True)
        source = html.escape(str(uri), quote=True)
        return (
            f'<div data-media-pair="{key}" hidden><p>{side.title()} video</p>'
            f'<video controls preload="none" src="{source}"></video></div>'
        )

    return "".join(
        panel(pair, side, item)
        for pair in pairs
        for side in variants
        for item in pair[side]["media"]
        if item["kind"] == "video"
    )
