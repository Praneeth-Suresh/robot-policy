"""Optional, bounded-memory recording and composition of silent episode videos."""

from __future__ import annotations

import importlib
import math
import shutil
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["FrameRecorder", "VideoOptions", "check_available", "compose_videos"]


@dataclass(frozen=True)
class VideoOptions:
    enabled: bool = True
    panels: int = 2

    def __post_init__(self) -> None:
        if self.panels not in (1, 2, 4, 8):
            raise ValueError("panels must be one of 1, 2, 4, or 8")


def _ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        return str(importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe())
    except ImportError as exc:
        raise RuntimeError("Video capture requires ffmpeg or imageio-ffmpeg") from exc


def _image_modules() -> tuple[Any, Any]:
    try:
        return importlib.import_module("PIL.Image"), importlib.import_module("PIL.ImageDraw")
    except ImportError as exc:
        raise RuntimeError("Video capture requires Pillow") from exc


def check_available() -> None:
    """Fail before a rollout if the optional video dependencies are unavailable."""
    _ffmpeg()
    _image_modules()


def _decorate(image: Any, success: bool | None, label: str, *, running: bool = False) -> Any:
    images, drawing = _image_modules()
    width, height = image.size
    color = (48, 52, 59) if success is None else ((38, 164, 92) if success else (207, 63, 63))
    canvas = images.new("RGB", (width + 8, height + 32), color)
    canvas.paste(image, (4, 28))
    draw = drawing.Draw(canvas)
    status = (
        "RUNNING"
        if running
        else ("UNKNOWN" if success is None else ("SUCCESS" if success else "FAILURE"))
    )
    draw.text((7, 7), f"{label}  {status}".strip(), fill=(255, 255, 255))
    return canvas


class FrameRecorder:
    """Stream RGB frames to disk, retaining only the final frame in memory."""

    def __init__(self, path: Path, fps: float) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        self.path = Path(path)
        self.fps = fps
        self._process: subprocess.Popen[bytes] | None = None
        self._last: Any = None
        self._size: tuple[int, int] | None = None
        self._closed = False

    def append(self, frame: Any) -> None:
        if self._closed:
            raise ValueError("recorder is closed")
        images, _ = _image_modules()
        image = (
            frame.convert("RGB")
            if hasattr(frame, "convert")
            else images.fromarray(frame).convert("RGB")
        )
        if self._size is not None and image.size != self._size:
            raise ValueError("all video frames must have the same dimensions")
        if self._process is None:
            self._start(image)
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(_decorate(image, None, "", running=True).tobytes())
        except Exception:
            self._abort()
            raise
        self._last = image.copy()

    def _start(self, image: Any) -> None:
        self._size = image.size
        width, height = _decorate(image, None, "").size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        executable = _ffmpeg()
        self.path.touch(exist_ok=False)
        try:
            self._process = subprocess.Popen(
                [
                    executable,
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(self.fps),
                    "-i",
                    "-",
                    "-an",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            self.path.unlink(missing_ok=True)
            raise

    def close(self, success: bool | None = None, label: str = "") -> Path | None:
        if self._closed:
            raise ValueError("recorder is closed")
        self._closed = True
        if self._process is None:
            return None
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(_decorate(self._last, success, label).tobytes())
            self._process.stdin.close()
            assert self._process.stderr is not None
            error = self._process.stderr.read().decode(errors="replace")
            result = self._process.wait()
            if result:
                raise RuntimeError(f"Video encoding failed: {error}")
        except Exception:
            self._abort()
            raise
        finally:
            if self._process.stderr is not None:
                self._process.stderr.close()
        return self.path

    def _abort(self) -> None:
        assert self._process is not None
        self._closed = True
        self._process.kill()
        self._process.wait()
        if self._process.stdin is not None:
            with suppress(OSError):
                self._process.stdin.close()
        if self._process.stderr is not None:
            self._process.stderr.close()
        self.path.unlink(missing_ok=True)


def compose_videos(clips: list[dict[str, Any]], output: Path, panels: int = 2) -> list[Path]:
    """Compose batches into synchronized grids, holding the final frame of shorter clips."""
    VideoOptions(panels=panels)
    paths = []
    for start in range(0, len(clips), panels):
        path = Path(output)
        if len(clips) > panels:
            path = path.with_name(f"{path.stem}-{start // panels + 1}{path.suffix}")
        _compose_batch(clips[start : start + panels], path, panels)
        paths.append(path)
    return paths


def _compose_batch(clips: list[dict[str, Any]], output: Path, panels: int) -> None:
    columns = {1: 1, 2: 2, 4: 2, 8: 4}[panels]
    rows = panels // columns
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    command = [_ffmpeg(), "-loglevel", "error", "-y"]
    filters = []
    with tempfile.TemporaryDirectory() as temp:
        images, drawing = _image_modules()
        for index, clip in enumerate(clips):
            command.extend(["-i", str(clip["uri"])])
            title = images.new("RGBA", (320, 24), (30, 33, 39, 255))
            drawing.Draw(title).text((6, 5), str(clip.get("label", "")), fill=(255, 255, 255, 255))
            title.save(Path(temp) / f"{index}.png")
        for index in range(len(clips)):
            command.extend(["-loop", "1", "-i", str(Path(temp) / f"{index}.png")])
            filters.append(
                f"[{index}:v]fps=30,scale=320:216:force_original_aspect_ratio=decrease,"
                f"pad=320:240:(ow-iw)/2:24+(216-ih)/2[v{index}];"
                f"[v{index}][{len(clips) + index}:v]overlay=0:0:shortest=1[p{index}]"
            )
        inputs = "".join(f"[p{i}]" for i in range(len(clips)))
        layout = "|".join(
            f"{(i % columns) * 320}_{(i // columns) * 240}" for i in range(len(clips))
        )
        if len(clips) == 1:
            filters.append(f"{inputs}pad={columns * 320}:{rows * 240}:0:0[out]")
        else:
            filters.append(
                f"{inputs}xstack=inputs={len(clips)}:layout={layout}:fill=black,"
                f"pad={columns * 320}:{rows * 240}:0:0[out]"
            )
        _encode_grid(command, filters, output)


def _encode_grid(command: list[str], filters: list[str], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
    )
    output.touch(exist_ok=False)
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        output.unlink(missing_ok=True)
        raise RuntimeError(
            f"Video composition failed: {exc.stderr.decode(errors='replace')}"
        ) from exc
    except BaseException:
        output.unlink(missing_ok=True)
        raise
